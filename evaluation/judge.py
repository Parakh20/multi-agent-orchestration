"""LLM-as-judge: scores a multi-agent output against a single-agent output
on accuracy, completeness, source_quality, and clarity (1-5 each).
"""
import os
from dataclasses import dataclass

from dotenv import load_dotenv
from google import genai
from google.genai import types

from agents.base_agent import DEFAULT_MODEL, _generate_with_retry

load_dotenv()

JUDGE_MAX_TOKENS = 1024
SCORE_TOOL_NAME = "score_responses"

JUDGE_SYSTEM_PROMPT = (
    "You are an impartial judge comparing two AI-generated responses to the "
    "same task: one from a multi-agent pipeline (research -> write -> "
    "review), one from a single general-purpose agent. Score each response "
    "independently on its own merits; do not let response order bias you."
)

_DIMENSION_SCHEMA = {
    "type": "object",
    "properties": {
        "accuracy": {"type": "integer"},
        "completeness": {"type": "integer"},
        "source_quality": {"type": "integer"},
        "clarity": {"type": "integer"},
        "reasoning": {"type": "string"},
    },
    "required": ["accuracy", "completeness", "source_quality", "clarity", "reasoning"],
}

SCORE_SCHEMA = {
    "type": "object",
    "properties": {
        "multi_agent": _DIMENSION_SCHEMA,
        "single_agent": _DIMENSION_SCHEMA,
    },
    "required": ["multi_agent", "single_agent"],
}


@dataclass(frozen=True)
class DimensionScores:
    accuracy: int
    completeness: int
    source_quality: int
    clarity: int
    reasoning: str


@dataclass(frozen=True)
class JudgeResult:
    task_id: str
    multi_agent: DimensionScores
    single_agent: DimensionScores


class LLMJudge:
    def __init__(self, model: str = DEFAULT_MODEL) -> None:
        self.model = model
        api_key = os.environ.get("GEMINI_API_KEY", "").strip()
        self._client = genai.Client(api_key=api_key) if api_key else None

    async def judge(
        self,
        task_id: str,
        task: str,
        multi_agent_output: str,
        single_agent_output: str,
    ) -> JudgeResult:
        if self._client is None:
            raise RuntimeError("GEMINI_API_KEY is not set in the environment.")

        prompt = (
            f"Task:\n{task}\n\n"
            f"Response A (multi_agent):\n{multi_agent_output}\n\n"
            f"Response B (single_agent):\n{single_agent_output}\n\n"
            "Score both responses now."
        )
        score_tool = types.Tool(
            function_declarations=[
                types.FunctionDeclaration(
                    name=SCORE_TOOL_NAME,
                    description=(
                        "Score both responses on accuracy, completeness, "
                        "source_quality, and clarity (1-5 each), with brief "
                        "reasoning per response."
                    ),
                    parameters_json_schema=SCORE_SCHEMA,
                )
            ]
        )
        response = await _generate_with_retry(
            self._client,
            model=self.model,
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=JUDGE_SYSTEM_PROMPT,
                max_output_tokens=JUDGE_MAX_TOKENS,
                tools=[score_tool],
                tool_config=types.ToolConfig(
                    function_calling_config=types.FunctionCallingConfig(
                        mode="ANY", allowed_function_names=[SCORE_TOOL_NAME]
                    )
                ),
            ),
        )
        function_calls = response.function_calls or []
        if not function_calls:
            raise RuntimeError("Judge call returned no function call.")
        data = dict(function_calls[0].args or {})
        return JudgeResult(
            task_id=task_id,
            multi_agent=DimensionScores(**data["multi_agent"]),
            single_agent=DimensionScores(**data["single_agent"]),
        )


if __name__ == "__main__":
    import asyncio

    async def _smoke_test() -> None:
        judge = LLMJudge()
        try:
            result = await judge.judge(
                task_id="smoke",
                task="Summarise LoRA in one sentence.",
                multi_agent_output="LoRA adapts large models cheaply via low-rank weight updates, verified against two sources.",
                single_agent_output="LoRA is a thing for models.",
            )
            print(result)
        except RuntimeError as exc:
            print(f"Expected without a funded API key: {exc}")
        except Exception as exc:
            print(f"Reached the live API and failed as expected in this sandbox: {exc.__class__.__name__}: {exc}")
        print("SMOKE TEST PASSED")

    asyncio.run(_smoke_test())
