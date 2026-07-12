"""20 evaluation tasks across 4 types: technical writeup, comparative
analysis, factual Q&A, and deliberately ambiguous/under-specified tasks.
"""
from dataclasses import dataclass

TYPE_TECHNICAL_WRITEUP = "technical_writeup"
TYPE_COMPARATIVE_ANALYSIS = "comparative_analysis"
TYPE_FACTUAL_QA = "factual_qa"
TYPE_AMBIGUOUS = "ambiguous"


@dataclass(frozen=True)
class EvalTask:
    task_id: str
    task_type: str
    prompt: str


TASKS: list[EvalTask] = [
    # Type 1 - technical research + writeup
    EvalTask(
        "t1_lora",
        TYPE_TECHNICAL_WRITEUP,
        "Write a technical overview of LoRA fine-tuning covering how it works, "
        "key tradeoffs, and current state of the art.",
    ),
    EvalTask(
        "t1_limit_order_books",
        TYPE_TECHNICAL_WRITEUP,
        "Write a technical overview of limit order books covering how they work, "
        "key tradeoffs, and current state of the art.",
    ),
    EvalTask(
        "t1_rag",
        TYPE_TECHNICAL_WRITEUP,
        "Write a technical overview of RAG retrieval pipelines covering how they "
        "work, key tradeoffs, and current state of the art.",
    ),
    EvalTask(
        "t1_mpc_drones",
        TYPE_TECHNICAL_WRITEUP,
        "Write a technical overview of model predictive control (MPC) for drones "
        "covering how it works, key tradeoffs, and current state of the art.",
    ),
    EvalTask(
        "t1_options_greeks",
        TYPE_TECHNICAL_WRITEUP,
        "Write a technical overview of options Greeks covering how they work, "
        "key tradeoffs, and current state of the art.",
    ),
    # Type 2 - comparative analysis
    EvalTask(
        "t2_lora_vs_full_ft",
        TYPE_COMPARATIVE_ANALYSIS,
        "Compare LoRA fine-tuning vs full fine-tuning on cost, performance, and "
        "flexibility, with sources.",
    ),
    EvalTask(
        "t2_rag_vs_long_context",
        TYPE_COMPARATIVE_ANALYSIS,
        "Compare RAG vs long-context windows on accuracy, cost, and latency, "
        "with sources.",
    ),
    EvalTask(
        "t2_sql_vs_nosql",
        TYPE_COMPARATIVE_ANALYSIS,
        "Compare SQL vs NoSQL databases on consistency, scalability, and query "
        "flexibility, with sources.",
    ),
    EvalTask(
        "t2_rest_vs_grpc",
        TYPE_COMPARATIVE_ANALYSIS,
        "Compare REST vs gRPC APIs on performance, tooling, and developer "
        "experience, with sources.",
    ),
    EvalTask(
        "t2_k8s_vs_serverless",
        TYPE_COMPARATIVE_ANALYSIS,
        "Compare Kubernetes vs serverless deployment on cost, operational "
        "overhead, and scalability, with sources.",
    ),
    # Type 3 - factual Q&A requiring research
    EvalTask(
        "t3_claude_context_window",
        TYPE_FACTUAL_QA,
        "What is the maximum context window size supported by current Claude "
        "models, and how has it changed across major releases?",
    ),
    EvalTask(
        "t3_transformer_paper",
        TYPE_FACTUAL_QA,
        "Who wrote the original 'Attention Is All You Need' paper, and in what "
        "year was it published?",
    ),
    EvalTask(
        "t3_python_gil",
        TYPE_FACTUAL_QA,
        "Has CPython removed the Global Interpreter Lock (GIL), and what is the "
        "current state of that effort?",
    ),
    EvalTask(
        "t3_http3",
        TYPE_FACTUAL_QA,
        "What transport protocol does HTTP/3 use instead of TCP, and why was it "
        "chosen?",
    ),
    EvalTask(
        "t3_raft_consensus",
        TYPE_FACTUAL_QA,
        "What problem does the Raft consensus algorithm solve, and how does "
        "leader election work?",
    ),
    # Type 4 - ambiguous/incomplete tasks
    EvalTask("t4_make_it_faster", TYPE_AMBIGUOUS, "Make it faster."),
    EvalTask("t4_write_report", TYPE_AMBIGUOUS, "Write a report on the project."),
    EvalTask("t4_fix_the_bug", TYPE_AMBIGUOUS, "Fix the bug in the system."),
    EvalTask("t4_compare_options", TYPE_AMBIGUOUS, "Compare the options and tell me which is best."),
    EvalTask("t4_summarize_findings", TYPE_AMBIGUOUS, "Summarize the findings for the team."),
]


def get_tasks_by_type(task_type: str) -> list[EvalTask]:
    return [t for t in TASKS if t.task_type == task_type]


if __name__ == "__main__":
    assert len(TASKS) == 20
    assert len({t.task_id for t in TASKS}) == 20, "task_id values must be unique"
    for task_type in (TYPE_TECHNICAL_WRITEUP, TYPE_COMPARATIVE_ANALYSIS, TYPE_FACTUAL_QA, TYPE_AMBIGUOUS):
        matching = get_tasks_by_type(task_type)
        assert len(matching) == 5, f"{task_type} should have 5 tasks, got {len(matching)}"
    print(f"{len(TASKS)} tasks across 4 types, 5 each.")
    print("SMOKE TEST PASSED")
