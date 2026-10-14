from collections import Counter

import pytest

from evaluation.baseline import SingleAgentBaseline
from evaluation.judge import LLMJudge
from evaluation.tasks import TASKS
from tests.conftest import FakeGenaiClient, function_call_response


def test_eval_set_has_20_unique_tasks_five_per_type():
    assert len(TASKS) == 20
    assert len({t.task_id for t in TASKS}) == 20
    assert set(Counter(t.task_type for t in TASKS).values()) == {5}


@pytest.mark.asyncio
async def test_baseline_without_api_key_reports_error():
    result = await SingleAgentBaseline().run("task")

    assert not result.success and "GEMINI_API_KEY" in result.error


@pytest.mark.asyncio
async def test_judge_parses_scores_from_function_call():
    scores = {"accuracy": 4, "completeness": 5, "source_quality": 3, "clarity": 4, "reasoning": "ok"}
    judge = LLMJudge()
    judge._client = FakeGenaiClient([function_call_response(
        "score_responses", {"multi_agent": scores, "single_agent": {**scores, "accuracy": 2}},
    )])

    result = await judge.judge("t1", "task", "multi output", "single output")

    assert result.multi_agent.accuracy == 4
    assert result.single_agent.accuracy == 2
    assert "Response A (multi_agent):\nmulti output" in judge._client.calls[0]["contents"]


@pytest.mark.asyncio
async def test_judge_without_api_key_raises():
    with pytest.raises(RuntimeError, match="GEMINI_API_KEY"):
        await LLMJudge().judge("t1", "task", "a", "b")
