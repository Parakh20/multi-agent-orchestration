# Multi-Agent Orchestration

[![CI](https://github.com/Parakh20/multi-agent-orchestration/actions/workflows/ci.yml/badge.svg)](https://github.com/Parakh20/multi-agent-orchestration/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

A multi-agent system built directly on the Gemini API (no agent framework).
An orchestrator decomposes a task, fans research out to parallel research
agents that use web search, has a writer agent draft the result, and runs a
bounded review/revise loop with a reviewer agent that fact-checks the draft.
Every agent, tool call and message is traced, and a Streamlit UI shows the
pipeline working live. An evaluation harness compares the pipeline with a
single-agent baseline, scored by an LLM judge.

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
tests/          pytest suite (offline; fake Gemini client, mocked Brave Search)
```

## Install and run

Requires Python 3.11+.

```bash
git clone https://github.com/Parakh20/multi-agent-orchestration.git
cd multi-agent-orchestration
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
cp .env.example .env   # then fill in GEMINI_API_KEY and BRAVE_SEARCH_API_KEY
```

### Configuration (`.env`)

| Variable | Required | Purpose |
|---|---|---|
| `GEMINI_API_KEY` | yes | all agents, the orchestrator's decomposition step and the LLM judge |
| `BRAVE_SEARCH_API_KEY` | for web search | the `web_search` tool used by research and reviewer agents |
| `GEMINI_MODEL` | no | model for every agent (default `gemini-2.5-pro`) |

See [`.env.example`](.env.example). Without keys, every agent returns a clear
error result instead of crashing.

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

## Running the tests

```bash
.venv/bin/pip install -r requirements-dev.txt
.venv/bin/python -m pytest -q
```

The suite runs offline and needs no API keys. A scripted fake of the
google-genai client (`tests/conftest.py`) drives the agent tool-calling loop,
the 429 retry/backoff, the orchestrator's decompose → research → write →
review → revise flow, and the LLM judge. Brave Search is mocked with
`httpx.MockTransport`. CI runs the suite on every push and pull request.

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

A run logs one line per event to the terminal (color-coded per agent) and
saves the full sequence to `results/traces/{task_id}.json`. The trace below
is illustrative; the numbers are not from a recorded run:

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
3. Add a test under `tests/` that sets `agent._client` to a
   `FakeGenaiClient` with scripted responses (see `tests/test_agents.py`),
   so it runs without a funded key.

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

## License

[MIT](LICENSE)
