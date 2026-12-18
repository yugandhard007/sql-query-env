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

**OpenEnv demo** (a real episode against the running environment server, about 63 s): [full video with captions](assets/demo.mp4)

![Demo](assets/demo.gif)

## Why this environment

- Most text-to-SQL benchmarks score a single shot. Here the agent sees the query result and grader feedback and can **iterate**, which is how analysts actually work.
- Rewards are **shaped** (partial credit, penalties for syntax errors and destructive statements), so they are usable for RL fine-tuning, not only evaluation.
- Safety is built in: DROP / DELETE / UPDATE are rejected and penalised.

A real-world OpenEnv environment where an AI agent answers business questions by writing correct SQL queries against a live SQLite database.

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

## Reward Function

- Correct answer: `1.0`
- Partial match: `0.3 – 0.9` (proportional to correctness)
- SQL syntax error: `-0.1`
- Forbidden operation (DROP/DELETE/etc): `-0.2`
- No results: `0.0`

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

## Baseline Scores

| Task | Score |
|------|-------|
| task_easy | 1.0 |
| task_medium | 0.8 |
| task_hard | 0.7 |
| **Average** | **0.83** |

## Docker

```bash
docker build -t sql-query-env .
docker run -p 7860:7860 sql-query-env
```
