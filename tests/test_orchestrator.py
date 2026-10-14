import pytest

import agents.orchestrator as orchestrator_module
from agents.base_agent import AgentResult
from agents.orchestrator import OrchestratorAgent
from tests.conftest import FakeGenaiClient, function_call_response


def _result(name: str, output: str, tokens: int = 10) -> AgentResult:
    return AgentResult(agent_name=name, task="", output=output, tokens_used=tokens)


def _fake_agent_class(name: str, outputs: list[str], prompts: list[str]):
    class FakeAgent:
        def __init__(self, *args, **kwargs):
            pass

        async def run(self, task, context=None):
            prompts.append(task)
            return _result(name, outputs.pop(0))

    return FakeAgent


@pytest.fixture
def wired(monkeypatch):
    prompts = {"research": [], "writer": [], "reviewer": []}
    outputs = {
        "research": ["brief A", "brief B", "gap facts"],
        "writer": ["draft v1", "draft v2"],
        "reviewer": ["REVISION_NEEDED: add a source for the fact about rank.", "APPROVED"],
    }
    monkeypatch.setattr(orchestrator_module, "ResearchAgent",
                        _fake_agent_class("research_agent", outputs["research"], prompts["research"]))
    monkeypatch.setattr(orchestrator_module, "WriterAgent",
                        _fake_agent_class("writer_agent", outputs["writer"], prompts["writer"]))
    monkeypatch.setattr(orchestrator_module, "ReviewerAgent",
                        _fake_agent_class("reviewer_agent", outputs["reviewer"], prompts["reviewer"]))

    orch = OrchestratorAgent()
    orch._client = FakeGenaiClient([function_call_response("decompose_task", {
        "research_queries": ["What is LoRA?", "LoRA vs full fine-tuning"],
        "writing_task": "Write an overview of LoRA",
        "success_criteria": ["accurate", "cited"],
    })])
    return orch, prompts


@pytest.mark.parametrize("text,expected", [
    ("APPROVED", True),
    ("Verdict: approved, nice work", True),
    ("REVISION_NEEDED", False),
    ("REVISION_NEEDED - not yet APPROVED", False),
    ("Looks fine", False),
])
def test_is_approved(text, expected):
    assert OrchestratorAgent._is_approved(text) is expected


@pytest.mark.asyncio
async def test_pipeline_without_api_key_returns_error():
    result = await OrchestratorAgent().run_pipeline("task")

    assert result.final_output == ""
    assert "GEMINI_API_KEY" in result.error


@pytest.mark.asyncio
async def test_pipeline_runs_research_write_review_revise_loop(wired):
    orch, prompts = wired

    result = await orch.run_pipeline("Explain LoRA")

    assert result.error is None
    assert result.final_output == "draft v2"
    assert result.iterations == 2
    assert result.research_queries_run == 2
    # 2 research + draft + review + gap research + revision + review = 7 agent runs
    assert len(result.agent_trace) == 7
    assert result.total_tokens_used == 70
    assert prompts["research"][:2] == ["What is LoRA?", "LoRA vs full fine-tuning"]
    assert "Research brief 1:\nbrief A" in prompts["writer"][0]
    assert "Additional research:\ngap facts" in prompts["writer"][1]
    snapshot = await orch.context.snapshot()
    assert snapshot["draft:v2"] == "draft v2"
    assert snapshot["research:gap:1"] == "gap facts"


@pytest.mark.asyncio
async def test_pipeline_stops_after_max_review_iterations(monkeypatch, wired):
    orch, _ = wired
    monkeypatch.setattr(orchestrator_module, "MAX_REVIEW_ITERATIONS", 1)

    result = await orch.run_pipeline("Explain LoRA")

    assert result.iterations == 1
    assert result.final_output == "draft v2"
