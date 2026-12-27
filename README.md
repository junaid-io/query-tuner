<div align="center">
  <img src="docs/logo.png" alt="querytuner logo" width="96" />
  <h1>querytuner</h1>
  <p>
    <a href="https://github.com/junaid-io/query-tuner/actions/workflows/ci.yml"><img src="https://img.shields.io/github/actions/workflow/status/junaid-io/query-tuner/ci.yml?branch=main&label=ci&logo=github" alt="CI status" /></a>
    <img src="https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white" alt="Python 3.11+" />
    <img src="https://img.shields.io/badge/clickhouse-embedded%20or%20server-FFCC01?logo=clickhouse&logoColor=black" alt="ClickHouse, embedded or on a server" />
    <img src="https://img.shields.io/badge/langfuse-traces%20%2B%20experiments-222220" alt="Langfuse traces and experiments" />
    <a href="LICENSE"><img src="https://img.shields.io/github/license/junaid-io/query-tuner" alt="License" /></a>
    <a href="https://junaid-io.github.io/query-tuner/"><img src="https://img.shields.io/badge/demo-live-17691f" alt="Live demo" /></a>
  </p>
  <p>An AI agent that finds faster versions of slow ClickHouse queries, and benchmarks every fix before suggesting it.</p>
  <p><a href="https://junaid-io.github.io/query-tuner/"><strong>Open the demo →</strong></a></p>
</div>

![The dashboard: speedup by query, and the fix for one of them](docs/dashboard.png)

Claude, GPT, Gemini or another model reads the query plan and proposes a new sorting key, a projection,
a skip index or a rewrite. Code, not the model, decides whether it is any good: it builds the change on
a copy of the table, times it, and checks that the results are still the same. Langfuse records every
step, so you can compare models on speedup, correctness and cost.

## Features

- **Every fix is tested.** It has to be faster, return the same results, stay within a storage limit
  and leave the other queries alone.
- **Your table is only read.** All work happens on copies. You get SQL to review and run yourself.
- **Any model.** Anthropic, OpenAI and Google with known prices, or anything on OpenRouter, xAI,
  Mistral, DeepSeek, Groq, Ollama or a compatible server.
- **A baseline with no AI.** It tries textbook advice and faces the same tests. A model is worth paying
  for only if it beats that.
- **A dashboard** that compares models, explains each result, and starts and stops runs.
- **Nothing to install but Python.** ClickHouse runs inside the process through
  [chDB](https://github.com/chdb-io/chdb). Set `CLICKHOUSE_HOST` to use a server instead.

## Quick start

```bash
git clone https://github.com/junaid-io/query-tuner.git
cd query-tuner
python -m venv .venv
source .venv/bin/activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -e .
querytuner dashboard
```

Choose **New run** and keep **Rules only** ticked: it is free, needs no API key and takes a few minutes.
The first run creates a demo table of 5 million made-up web events. To add AI models, add their API
keys on the page. Keys stay in memory until you close it, and are never saved.

## How a change is judged

```mermaid
flowchart LR
    Q[Slow query] --> A[AI model]
    A -->|plan, statistics, test queries| DB[(Sandbox copy)]
    A -->|proposed change| G{Gate}
    G -->|verdict and measurements| A
    G -->|best accepted change| R[SQL to review]
    A -.-> L[Langfuse]
    G -.-> L
```

| Check | What it catches |
|---|---|
| Same results as the original query | Approximate or wrong rewrites |
| A rewrite is also right on a different set of rows | Answers hard-coded from the data |
| At least 1.2x faster, and faster than the original's best run | Timing noise |
| The table grows to at most 2.5x its size | Speed bought with too much storage |
| No other query reads over 2x the rows, or takes over 1.5x the time while reading over 1.2x | A new sorting key that breaks another query |

Three details keep the timings fair. The original is timed on a fresh copy too, because a live table has
more unmerged parts and would flatter every change. The query cache and query condition cache are off.
The two versions run in alternation, with a fixed thread count.

## Results

The demo workload has ten slow queries on 5 million rows. These are from embedded ClickHouse 26.12 with
4 threads, on Linux with 2 CPU cores.

| Query | Rules only | Written by hand |
|---|---|---|
| tenant_week | 4.4x (projection) | |
| user_timeline | 5.4x (projection) | |
| daily_revenue | 3.4x (projection) | |
| tenant_top_urls | 4.8x (projection) | |
| session_replay | 3.4x (skip index) | |
| url_latency | 14.7x (projection) | |
| monthly_country | no change | 6.4x |
| buyers_activity | no change | 6.3x |
| distinct_users | no change | 1.7x |
| hourly_traffic | no change | 13.0x |
| **Geometric mean** | **2.7x** | |

The rules improve six queries. For each of those they also tried a new sorting key, and the gate rejected
all six because another query got worse. The fixes written by hand show that the other four can be
improved too: they are in [tests/test_gate.py](tests/test_gate.py), and each number is the median of
three runs. That gap is what an AI model has to close. **No results from AI models are listed yet.**

Timings vary between runs and computers. The queries take tens of milliseconds, so a few milliseconds of
fixed overhead limit the speedups. The drop in rows read is often over 100x.

## Compare models

```bash
export ANTHROPIC_API_KEY=... OPENAI_API_KEY=... GEMINI_API_KEY=...
querytuner tune hourly_traffic                       # one query, to see the cost first
querytuner bench --models heuristic claude-opus-5-6 gpt-6.2-sol gemini-4-carbon
```

| Provider | Models with known prices | Key |
|---|---|---|
| Anthropic | `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-haiku-5-5` | `ANTHROPIC_API_KEY` |
| OpenAI | `gpt-6.3-astra`, `gpt-6.2-sol`, `gpt-6.1-terra`, `gpt-6-luna` | `OPENAI_API_KEY` |
| Google | `gemini-4-carbon`, `gemini-4-neon`, `gemini-3.8-flash` | `GEMINI_API_KEY` |

For any other model, write `provider/model`. The providers are `openrouter`, `xai`, `mistral`, `deepseek`,
`groq` and `ollama`, with keys like `OPENROUTER_API_KEY`. For another server that accepts OpenAI's Chat
Completions format, set `QUERYTUNER_BASE_URL` and `QUERYTUNER_API_KEY`, and use `custom/model`. In the
dashboard, **Add a model** does the same. The model has to support tools.

To see runs in Langfuse, set `LANGFUSE_PUBLIC_KEY`, `LANGFUSE_SECRET_KEY` and, for another region or your
own server, `LANGFUSE_BASE_URL`. Each query becomes a trace with every model call, tool call, token count
and cost. `bench` also stores the workload as a dataset and records one experiment per model.

## Use it on your own table

```bash
export CLICKHOUSE_HOST=... CLICKHOUSE_USER=... CLICKHOUSE_PASSWORD=...

# Save the queries that cost the most time over the last week
querytuner capture --database shop --table orders --out workload

# Tune them
querytuner dashboard --database shop --table orders --workload workload
```

You can also write the `.sql` files yourself, one query per file. For a server without TLS, set
`CLICKHOUSE_SECURE=false`, and use `CLICKHOUSE_PORT` for an unusual port. Before you do this:

- **Use a test server or a replica.** querytuner copies the table (up to 20 million rows by default,
  sampled above that) and runs queries that are slow by definition.
- **Use a limited database user.** It needs to read the source table and `system` tables, and to create
  and drop the databases `querytuner_base`, `querytuner_candidate` and `querytuner_holdout`. querytuner
  checks the model's SQL as well, but permissions are the stronger protection.
- **Know what leaves your network.** Queries, column statistics and any rows the model reads go to its
  provider, and to Langfuse if it is on. `dashboard --export` writes your queries into a file.

## Commands

| Command | What it does |
|---|---|
| `querytuner dashboard` | Opens the page. `--export FILE` writes the results to one HTML file instead |
| `querytuner tune QUERY` | Tunes one query. `--model` picks the model |
| `querytuner bench` | Compares `--models` over the workload |
| `querytuner capture` | Saves a table's costliest queries from `system.query_log` |

## Project layout

```
src/querytuner/
  agent.py                  the model's tools and the agent loop
  models.py                 providers, models, prices and API keys
  chats.py                  one conversation in each provider's format
  gate.py                   measuring a change and deciding
  sandbox.py                table copies and candidate schemas
  sqlsafety.py              checks on the SQL a model writes
  heuristic.py              the baseline with no AI
  bench.py  tracing.py      model comparison, Langfuse traces and experiments
  dashboard.py  .html       the local page and the runs it starts
  workload.py  db.py        demo data, captured queries, embedded and server connections
demo/results.json           the run shown in the demo
scripts/build_demo.py       builds the demo site
tests/                      against real ClickHouse, with stand-ins for model providers and Langfuse
```

## Limits

- One table per query. Joins to other tables are not supported yet.
- Only plain MergeTree tables. In ReplacingMergeTree and similar engines the sorting key affects
  results, not just speed.
- A rewrite that matches on two sets of rows is well tested, not proven equivalent. Read it first.
- The extra cost of inserts from projections and indexes is not measured.
- The model providers and Langfuse have only been tested through local stand-ins so far.

## Testing and CI

```bash
pip install -e ".[dev]"
pytest
ruff check . && ruff format --check . && mypy
```

The tests need no API keys. GitHub Actions runs them on Python 3.11 and 3.13 with embedded ClickHouse, and
again on a ClickHouse server. A second workflow publishes the demo.

## License

Copyright (C) 2026 Junaid Hussain ([junaid-io](https://github.com/junaid-io)).

querytuner is under the [MIT License](LICENSE). The two fonts in the dashboard are under the
[SIL Open Font License](src/querytuner/fonts/LICENSE.txt). querytuner is not affiliated with ClickHouse,
Langfuse or any model provider.
