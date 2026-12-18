---
title: SQL Query Environment
emoji: 🗄️
colorFrom: blue
colorTo: green
sdk: docker
pinned: false
tags:
  - openenv
---

# SQL Query Environment

An [OpenEnv](https://github.com/meta-pytorch/OpenEnv)-compatible reinforcement-learning environment for training and evaluating **text-to-SQL agents**: the agent gets a business question and a schema, writes SQLite, and receives graded, shaped rewards over multiple attempts.

[Read the case study and watch the demo](https://yugandhard007.github.io/projects/sql-query-env.html)

**Built from this project**

I adapted the query feedback loop for [Sales Report Auditor for CSV and SQL](https://www.agensi.io/skills/sales-report-auditor-for-csv-and-sql), a separate commercial skill. This repository contains the OpenEnv training and evaluation environment for SQLite. The reporting skill is distributed through Agensi. [Explore the sales example](https://yugandhard007.github.io/#product) · [Download a sample report (PDF)](https://yugandhard007.github.io/assets/sales-audit-report.pdf)

**Earlier OpenEnv demo** (recorded before the grading changes, about 63 s): [full video with captions](assets/demo.mp4)

![Demo](assets/demo.gif)

## Why this environment

- Most text-to-SQL benchmarks score a single shot. Here the agent sees the query result and grader feedback and can **iterate**, which is how analysts actually work.
- Rewards are **shaped** (partial credit, penalties for syntax errors and destructive statements), so they are usable for RL fine-tuning, not only evaluation.
- Safety is built in: DROP / DELETE / UPDATE are rejected and penalised.

The included exercises use a small in-memory fixture. They measure result correctness on this database. They cannot establish generalisation to unseen schemas.

## Environment Description

This environment simulates the daily task of a data analyst: given a business question and a database schema, write the correct SQL query to answer it. The agent receives feedback on each attempt and can refine its queries iteratively.

## Action Space

| Field | Type | Description |
|-------|------|-------------|
| `sql_query` | string | A valid SQLite SELECT query |

## Observation Space

| Field | Type | Description |
|-------|------|-------------|
| `task_id` | string | Current task identifier |
| `question` | string | Business question to answer |
| `schema` | string | Database schema description |
| `query_result` | string | Result of last executed query |
| `feedback` | string | Grader feedback on last attempt |
| `attempt` | integer | Current attempt number |
| `max_attempts` | integer | Maximum allowed attempts |

## Tasks

| Task | Difficulty | Description |
|------|------------|-------------|
| `task_easy` | 🟢 Easy | Find all customers from London (simple WHERE filter) |
| `task_medium` | 🟡 Medium | Top 5 customers by total order value (JOIN + GROUP BY + ORDER BY) |
| `task_hard` | 🔴 Hard | Best performing month by revenue (strftime + aggregation + subquery) |

## What earns full credit?

[Engineering note · The month was right. Revenue was zero. Why did the grader give full credit?](docs/grader-audit.md)

An earlier grader accepted the right customer IDs with empty emails, the right top five names with zero spending, and April 2024 with zero revenue. All three received 1.0. [Regression tests](tests/test_grader.py) now require complete answers.

| Case | Old | Current |
|---|---:|---:|
| Blank London emails | 1.0 | 0.1 |
| Top five with all totals zero | 1.0 | 0.1 |
| Correct month, zero revenue instead of 2,090 | 1.0 | 0.1 |
| Correct answers to the three exercises | 1.0 | 1.0 |

The reference aggregates base rows in Python using decimal arithmetic. Column names are case-insensitive. Column order is flexible. Extra, duplicate or missing columns fail. Every row, including duplicates, counts. Money must be numeric and agree to the cent, allowing at most 0.0000001 of floating-point noise. The built-in data uses unique customer names and two-decimal prices.

* London customers can appear in any order.
* Rank customers by descending total. Prefer lower customer IDs at the fifth-place cutoff. Returned rows with equal totals can be in either order.
* Return one month as YYYY-MM and its revenue. In a tie, return the earliest month.

A complete answer earns 1.0. A partial result earns 0.1 to 0.8. Empty results earn zero, SQL errors −0.1 and forbidden operations −0.2. Five attempts end the episode even when unsolved. Reset before trying again. The demo server shares one episode per task and is intended for one learner at a time.

## Regression tests

Run `python -m unittest discover -s tests -v` after installing dependencies. No model calls or API keys are required. The suite includes 300 correct and 300 deliberately corrupted answers across 100 seeded variations of the fixture, tie cases, HTTP retries and provider failure handling. These measure grader behaviour, not model accuracy.

## Setup & Usage

```bash
# Install dependencies
pip install -r requirements.txt

# Run server locally
uvicorn server:app --host 0.0.0.0 --port 7860

# Run inference
export OPENAI_API_KEY=your_key
python inference.py
```

## API Endpoints

- `POST /reset` — Start a new episode
- `POST /step` — Execute a SQL action
- `GET /state` — Get current environment state
- `GET /tasks` — List all tasks
- `GET /health` — Health check

## Benchmark reporting

The previous baseline lacked a reproducible run record and has been withdrawn. Inference now stops on provider errors instead of submitting an answer key. A task counts as solved only at 1.0. Report the model, task set, attempt budget, failed runs and aggregation with any future model scores.

## Docker

```bash
docker build -t sql-query-env .
docker run -p 7860:7860 sql-query-env
```
