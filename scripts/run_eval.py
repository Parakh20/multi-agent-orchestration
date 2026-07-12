"""Run the full multi-agent vs single-agent evaluation and save a CSV.

Spends real Gemini (and Brave Search) API credits: per task it runs the
orchestrator pipeline, the single-agent baseline, and an LLM judge call.
Usage:
    .venv/bin/python -m scripts.run_eval [--limit N] [--concurrency N]
"""
import argparse
import asyncio
import csv
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from agents.orchestrator import OrchestratorAgent  # noqa: E402
from evaluation.baseline import SingleAgentBaseline  # noqa: E402
from evaluation.judge import LLMJudge  # noqa: E402
from evaluation.tasks import EvalTask, TASKS  # noqa: E402
from observability.tracer import ExecutionTracer  # noqa: E402

RESULTS_CSV = Path(__file__).resolve().parent.parent / "results" / "eval_results.csv"
DEFAULT_CONCURRENCY = 3

CSV_FIELDS = [
    "task_id",
    "task_type",
    "multi_accuracy",
    "multi_completeness",
    "multi_source_quality",
    "multi_clarity",
    "multi_tokens",
    "multi_time_seconds",
    "multi_tool_calls",
    "multi_iterations",
    "single_accuracy",
    "single_completeness",
    "single_source_quality",
    "single_clarity",
    "single_tokens",
    "single_time_seconds",
    "single_tool_calls",
    "error",
]


async def _run_one(task: EvalTask, judge: LLMJudge, semaphore: asyncio.Semaphore) -> dict:
    async with semaphore:
        tracer = ExecutionTracer(task_id=task.task_id, verbose=False)
        orchestrator = OrchestratorAgent(tracer=tracer)
        baseline = SingleAgentBaseline()

        try:
            pipeline_result, baseline_result = await asyncio.gather(
                orchestrator.run_pipeline(task.prompt),
                baseline.run(task.prompt),
            )
            tracer.save()

            if pipeline_result.error or not baseline_result.success:
                row_error = pipeline_result.error or baseline_result.error or "unknown failure"
                return _error_row(task, row_error)

            scores = await judge.judge(
                task_id=task.task_id,
                task=task.prompt,
                multi_agent_output=pipeline_result.final_output,
                single_agent_output=baseline_result.output,
            )
        except Exception as exc:
            return _error_row(task, f"{exc.__class__.__name__}: {exc}")

        return {
            "task_id": task.task_id,
            "task_type": task.task_type,
            "multi_accuracy": scores.multi_agent.accuracy,
            "multi_completeness": scores.multi_agent.completeness,
            "multi_source_quality": scores.multi_agent.source_quality,
            "multi_clarity": scores.multi_agent.clarity,
            "multi_tokens": pipeline_result.total_tokens_used,
            "multi_time_seconds": round(pipeline_result.execution_time_seconds, 2),
            "multi_tool_calls": pipeline_result.total_tool_calls,
            "multi_iterations": pipeline_result.iterations,
            "single_accuracy": scores.single_agent.accuracy,
            "single_completeness": scores.single_agent.completeness,
            "single_source_quality": scores.single_agent.source_quality,
            "single_clarity": scores.single_agent.clarity,
            "single_tokens": baseline_result.tokens_used,
            "single_time_seconds": "",
            "single_tool_calls": len(baseline_result.tools_called),
            "error": "",
        }


def _error_row(task: EvalTask, error: str) -> dict:
    row = {field: "" for field in CSV_FIELDS}
    row["task_id"] = task.task_id
    row["task_type"] = task.task_type
    row["error"] = error
    return row


async def run_eval(limit: int | None, concurrency: int) -> list[dict]:
    tasks = TASKS[:limit] if limit else TASKS
    judge = LLMJudge()
    semaphore = asyncio.Semaphore(concurrency)
    rows = await asyncio.gather(*[_run_one(task, judge, semaphore) for task in tasks])
    return list(rows)


def save_csv(rows: list[dict]) -> Path:
    RESULTS_CSV.parent.mkdir(parents=True, exist_ok=True)
    with RESULTS_CSV.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=CSV_FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return RESULTS_CSV


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=None, help="Run only the first N tasks.")
    parser.add_argument("--concurrency", type=int, default=DEFAULT_CONCURRENCY, help="Max tasks running in parallel.")
    args = parser.parse_args()

    rows = asyncio.run(run_eval(args.limit, args.concurrency))
    path = save_csv(rows)
    succeeded = sum(1 for r in rows if not r["error"])
    print(f"Ran {len(rows)} tasks ({succeeded} succeeded). Saved results to {path}")


if __name__ == "__main__":
    main()
