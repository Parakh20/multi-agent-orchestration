# Multi-Agent Orchestration

A multi-agent system where specialized agents (research, writing, review)
collaborate on complex tasks under an orchestrator, evaluated against a
single-agent baseline.

## Architecture

```
                         ┌──────────────────┐
                         │   Orchestrator    │
                         │ decompose -> run  │
                         │ -> review loop    │
                         └─────────┬─────────┘
                                   │ delegates via MessageBus
              ┌────────────────────┼────────────────────┐
              ▼                    ▼                    ▼
      ┌───────────────┐   ┌───────────────┐    ┌────────────────┐
      │ Research Agent │   │ Writer Agent  │    │ Reviewer Agent │
      │ (parallel x N) │   │               │    │                │
      └───────┬────────┘   └───────┬───────┘    └────────┬───────┘
              │                    │                      │
              ▼                    ▼                      ▼
      web_search, summarise   structure,           web_search, extract
                               write_output
              │                    │                      │
              └────────────────────┼──────────────────────┘
                                   ▼
                          ┌──────────────────┐
                          │  SharedContext    │  (append-only history of
                          │  research:N,      │   every research brief,
                          │  draft:vN,        │   draft, and review)
                          │  review:vN        │
                          └──────────────────┘
                                   │
                                   ▼
                          ┌──────────────────┐
                          │ ExecutionTracer   │ -> results/traces/{id}.json
                          │ + Visualiser      │ -> results/traces/{id}_graph.png
                          └──────────────────┘
```

**Pipeline phases** (`agents/orchestrator.py`):
1. **Decompose** — orchestrator asks Gemini (forced function-call) to split
   the task into research queries, a writing task, and success criteria.
2. **Research** — one `ResearchAgent` per query, run in parallel
   (`asyncio.gather`), each searching the web and summarizing findings.
3. **Write** — `WriterAgent` turns all research briefs into a draft.
4. **Review loop** (max 3 iterations) — `ReviewerAgent` fact-checks and
   returns `APPROVED` or `REVISION_NEEDED`. On revision, the orchestrator
   optionally spawns a targeted research pass for factual gaps, then asks
   the writer to revise.
5. **Finalize** — returns the final draft plus the full agent/tool/message
   trace.

## Project structure

```
agents/         base Agent class + research/writer/reviewer/orchestrator
tools/          web_search (Brave), calculator, text_tools, file_tools
memory/         SharedContext (append-only store) + MessageBus (typed async queues)
observability/  ExecutionTracer (JSON + live colored terminal) + graph visualiser
evaluation/     20 eval tasks, single-agent baseline, LLM-as-judge
ui/             Streamlit app: submit a task, watch agents work live
results/        traces/, outputs/, eval_results.csv (all gitignored)
scripts/        run_eval.py — full multi-agent vs single-agent comparison
```

## Install and run

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env .env.local 2>/dev/null  # or just edit .env directly
# Fill in GEMINI_API_KEY and BRAVE_SEARCH_API_KEY in .env
```

Run any module standalone to smoke-test it (every module has a `__main__`
guard that exercises its core behavior without crashing, even without API
keys):

```bash
.venv/bin/python -m tools.calculator
.venv/bin/python -m memory.shared_context
.venv/bin/python -m agents.orchestrator
```

Run the Streamlit UI:

```bash
.venv/bin/streamlit run ui/app.py
```

Run the full evaluation (spends real API credits — research + write +
review + judge per task, 20 tasks):

```bash
.venv/bin/python -m scripts.run_eval                 # all 20 tasks
.venv/bin/python -m scripts.run_eval --limit 3        # smoke run
.venv/bin/python -m scripts.run_eval --concurrency 5  # more parallel tasks
```

Results are written to `results/eval_results.csv`.

## Evaluation results

`scripts/run_eval.py` scores every task on **accuracy**, **completeness**,
**source_quality**, and **clarity** (1-5, via LLM-as-judge), and records
**tokens**, **tool calls**, **time**, and **review iterations**.

This repo ships without a funded API key, so `results/eval_results.csv` is
not pre-populated with real numbers — running it yourself with a funded
`GEMINI_API_KEY` and `BRAVE_SEARCH_API_KEY` will produce the actual
comparison. Expected columns:

| task_id | task_type | multi_accuracy | multi_completeness | multi_source_quality | multi_clarity | multi_tokens | single_accuracy | single_completeness | single_source_quality | single_clarity | single_tokens |
|---|---|---|---|---|---|---|---|---|---|---|---|
| t1_lora | technical_writeup | ... | ... | ... | ... | ... | ... | ... | ... | ... | ... |

To compare arms after a run, group by `task_type` and average each
`multi_*` vs `single_*` column. Aim to characterize:
- Which `task_type` shows the largest accuracy/source_quality gap (the
  hypothesis going in: `factual_qa` and `comparative_analysis` benefit most
  from parallel research + a dedicated fact-checking pass; `ambiguous`
  tasks test whether the writer agent's clarifying-question instruction
  actually fires, vs. a single agent guessing silently).
- Whether the token/time cost of orchestration is justified by the quality
  gain for each task type — multi-agent always uses more tokens (research
  + write + review, vs. one pass), so the interesting number is
  quality-per-token, not just quality.

## Example execution trace

A real run logs one line per event to the terminal (color-coded per agent)
and saves the full sequence to `results/traces/{task_id}.json`:

```
[orchestrator] agent_started :: task='Write a technical overview of LoRA...'
[research_agent] agent_started :: task='Research LoRA fine-tuning mechanics'
[research_agent] tool_called :: tool='web_search', input="{'query': 'LoRA...'}"
[research_agent] tool_returned :: tool='web_search', result_length=850
[research_agent] agent_completed :: tokens_used=1450, duration_seconds=3.2
[writer_agent] agent_started :: phase='drafting'
[writer_agent] agent_completed :: tokens_used=2100, duration_seconds=4.8
[reviewer_agent] agent_started :: phase='reviewing v1'
[reviewer_agent] agent_completed :: phase='reviewing v1', verdict='REVISION_NEEDED'
[writer_agent] agent_started :: phase='revising'
[writer_agent] agent_completed :: tokens_used=1800, duration_seconds=3.9
[reviewer_agent] agent_started :: phase='reviewing v2'
[reviewer_agent] agent_completed :: phase='reviewing v2', verdict='APPROVED'
[orchestrator] pipeline_completed :: total_tokens=9500, iterations=2
```

`observability/visualiser.py` renders the same trace as a graph
(`results/traces/{task_id}_graph.png`): nodes are agents, edges are
messages, node labels carry tokens/time.

## How to add a new agent

1. Create `agents/<name>_agent.py`, subclassing `agents.base_agent.Agent`:
   set `name`, `role`, `system_prompt`, and `tools` in `__init__`, calling
   `super().__init__(...)`. See `agents/research_agent.py` for the pattern.
2. Wire it into `agents/orchestrator.py`'s pipeline (or call it directly).
3. Add a `__main__` smoke test that constructs the agent and calls `.run()`,
   asserting `result.success or result.error` (never asserting the API
   call succeeds, since that depends on a funded key).

## How to add a new tool

1. Create or extend a module in `tools/`, implementing an `async def
   my_tool(...) -> str` function that validates its inputs and never raises
   (return an `"Error: ..."` string instead).
2. Wrap it in a `tools.Tool(name=..., description=..., input_schema=...,
   func=my_tool)` instance.
3. Pass it into the `tools=[...]` list of any agent that should use it.

## Security notes

- `calculator.py` evaluates expressions via an AST whitelist, not
  `eval()`/`exec()`.
- `file_tools.py` confines all reads/writes to `results/outputs/` and
  rejects paths that resolve outside it.
- Secrets live only in `.env` (gitignored); no hardcoded keys.
