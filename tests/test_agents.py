from types import SimpleNamespace

import pytest
from google.genai import errors

import agents.base_agent as base_agent
from agents.base_agent import Agent, _generate_with_retry
from agents.research_agent import ResearchAgent
from agents.reviewer_agent import ReviewerAgent
from agents.writer_agent import WriterAgent
from tests.conftest import FakeGenaiClient, function_call_response, text_response
from tools.calculator import calculator_tool


def _agent(client=None, **kwargs) -> Agent:
    agent = Agent(name="test_agent", role="tester", system_prompt="test", tools=[calculator_tool], **kwargs)
    agent._client = client
    return agent


class RecordingTracer:
    def __init__(self):
        self.events = []

    def log(self, event_type, agent, **detail):
        self.events.append((event_type, agent, detail))


@pytest.mark.asyncio
async def test_run_without_api_key_returns_error_instead_of_raising():
    result = await Agent(name="a", role="r", system_prompt="p").run("task")

    assert not result.success
    assert "GEMINI_API_KEY" in result.error


@pytest.mark.asyncio
async def test_execute_tool_dispatches_and_handles_unknown_tools():
    agent = _agent()

    assert await agent.execute_tool(SimpleNamespace(name="calculator", args={"expression": "2 + 2"})) == "4"
    assert (await agent.execute_tool(SimpleNamespace(name="nope", args={}))).startswith("Error: unknown tool")


@pytest.mark.asyncio
async def test_execute_tool_turns_tool_exceptions_into_error_strings():
    async def boom(**_):
        raise RuntimeError("kaput")

    agent = _agent()
    agent.tools = [base_agent.Tool(name="boom", description="", input_schema={}, func=boom)]

    result = await agent.execute_tool(SimpleNamespace(name="boom", args={}))

    assert result == "Error: tool 'boom' raised RuntimeError: kaput"


@pytest.mark.asyncio
async def test_run_executes_tool_calls_then_returns_final_text():
    client = FakeGenaiClient([
        function_call_response("calculator", {"expression": "6 * 7"}),
        text_response("The answer is 42."),
    ])
    tracer = RecordingTracer()
    agent = _agent(client, tracer=tracer)

    result = await agent.run("What is 6 * 7?")

    assert result.success
    assert result.output == "The answer is 42."
    assert result.turns == 2
    assert result.tokens_used == 8 + 15
    assert [(c.name, c.output) for c in result.tools_called] == [("calculator", "42")]
    second_call_contents = client.calls[1]["contents"]
    assert second_call_contents[-1].parts[0].function_response.response == {"result": "42"}
    assert [e[0] for e in tracer.events] == ["agent_started", "tool_called", "tool_returned", "agent_completed"]


@pytest.mark.asyncio
async def test_run_stops_after_max_turns():
    client = FakeGenaiClient([function_call_response("calculator", {"expression": "1 + 1"})] * 2)

    result = await _agent(client, max_turns=2).run("loop forever")

    assert not result.success
    assert "max_turns" in result.error
    assert result.turns == 2


@pytest.mark.asyncio
async def test_run_reports_api_errors_without_raising():
    client = FakeGenaiClient([RuntimeError("network down")])

    result = await _agent(client).run("task")

    assert not result.success
    assert result.error == "RuntimeError: network down"


@pytest.mark.asyncio
async def test_generate_with_retry_retries_on_429_only(monkeypatch):
    monkeypatch.setattr(base_agent, "RATE_LIMIT_BASE_DELAY_SECONDS", 0)
    rate_limited = errors.ClientError(429, {"error": {"message": "quota", "status": "RESOURCE_EXHAUSTED"}})
    client = FakeGenaiClient([rate_limited, text_response("ok")])

    response = await _generate_with_retry(client, model="m", contents="c")

    assert response.text == "ok"
    assert len(client.calls) == 2

    bad_request = errors.ClientError(400, {"error": {"message": "bad", "status": "INVALID_ARGUMENT"}})
    with pytest.raises(errors.ClientError):
        await _generate_with_retry(FakeGenaiClient([bad_request]), model="m", contents="c")


def test_specialised_agents_have_expected_tools():
    assert {t.name for t in ResearchAgent().tools} >= {"web_search"}
    assert WriterAgent().name == "writer_agent"
    assert ReviewerAgent().name == "reviewer_agent"
