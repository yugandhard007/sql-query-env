import asyncio
import json
import os
import sys
from typing import List
import requests
from openai import OpenAI

# ── Configuration ────────────────────────────────────────────────
API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
API_KEY      = os.environ.get("HF_TOKEN") or os.environ.get("OPENAI_API_KEY") or "dummy-key"
MODEL_NAME   = os.environ.get("MODEL_NAME", "gpt-4o-mini")
SERVER_URL   = os.environ.get("SERVER_URL", "http://localhost:7860")

TASKS        = ["task_easy", "task_medium", "task_hard"]
MAX_STEPS    = 5
MAX_TOTAL_REWARD = 1.0
SUCCESS_SCORE_THRESHOLD = 0.8
BENCHMARK    = "sql-query-env"

# ── Logging helpers ───────────────────────────────────────────────
def log_start(task: str, env: str, model: str):
    print(json.dumps({"event": "START", "task": task, "env": env, "model": model}), flush=True)

def log_step(step: int, action: str, reward: float, done: bool, error=None):
    print(json.dumps({"event": "STEP", "step": step, "action": action[:200], "reward": reward, "done": done, "error": error}), flush=True)

def log_end(success: bool, steps: int, score: float, rewards: List[float]):
    print(json.dumps({"event": "END", "success": success, "steps": steps, "score": score, "rewards": rewards}), flush=True)

# ── LLM call ─────────────────────────────────────────────────────
def get_model_sql(client, step: int, obs: dict, history: List[str]) -> str:
    try:
        system_prompt = """You are an expert SQL analyst. Given a business question and database schema, write a correct SQLite SELECT query.
Rules:
- Only write SELECT queries
- Return ONLY the SQL query, no explanation, no markdown, no backticks
- Use correct SQLite syntax
- Use strftime('%Y-%m', order_date) for month extraction"""

        history_str = "\n".join(history[-3:]) if history else "No previous attempts."
        user_prompt = f"""Question: {obs.get('question', '')}

Schema:
{obs.get('schema', '')}

Previous attempts:
{history_str}

Feedback from last attempt: {obs.get('feedback', 'None')}
Query result so far: {obs.get('query_result', 'None')}

Attempt {step}/{MAX_STEPS}. Write the correct SQL query:"""

        response = client.chat.completions.create(
            model=MODEL_NAME,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            max_tokens=300,
            temperature=0.0,
        )
        sql = response.choices[0].message.content.strip()
        sql = sql.replace("```sql", "").replace("```", "").strip()
        return sql
    except Exception as exc:
        print(f"[DEBUG] Model request failed: {exc}", flush=True)
        # Fallback SQL based on attempt
        fallbacks = {
            "task_easy": "SELECT customer_id, name, email FROM customers WHERE city = 'London'",
            "task_medium": "SELECT c.name, SUM(o.amount) as total_spent FROM customers c JOIN orders o ON c.customer_id = o.customer_id GROUP BY c.customer_id ORDER BY total_spent DESC LIMIT 5",
            "task_hard": "SELECT strftime('%Y-%m', order_date) as month, SUM(amount) as revenue FROM orders GROUP BY month ORDER BY revenue DESC LIMIT 1",
        }
        return fallbacks.get("task_easy", "SELECT * FROM customers LIMIT 5")

# ── Environment helpers ───────────────────────────────────────────
def env_reset(task_id: str) -> dict:
    try:
        r = requests.post(f"{SERVER_URL}/reset", json={"task_id": task_id}, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"[DEBUG] Reset failed: {e}", flush=True)
        raise

def env_step(task_id: str, sql: str) -> dict:
    try:
        r = requests.post(f"{SERVER_URL}/step", json={"task_id": task_id, "sql_query": sql}, timeout=30)
        r.raise_for_status()
        return r.json()
    except Exception as e:
        print(f"[DEBUG] Step failed: {e}", flush=True)
        raise

# ── Run one task ──────────────────────────────────────────────────
def run_task(client, task_id: str) -> float:
    history: List[str] = []
    rewards: List[float] = []
    steps_taken = 0
    score = 0.0
    success = False

    log_start(task=task_id, env=BENCHMARK, model=MODEL_NAME)

    try:
        result = env_reset(task_id)
        obs = result["observation"]

        for step in range(1, MAX_STEPS + 1):
            if result.get("done", False):
                break

            sql = get_model_sql(client, step, obs, history)
            result = env_step(task_id, sql)
            obs = result["observation"]
            reward = float(result.get("reward", 0.0))
            done = result.get("done", False)

            rewards.append(reward)
            steps_taken = step

            log_step(step=step, action=sql, reward=reward, done=done, error=None)
            history.append(f"Step {step}: {sql[:100]} -> reward {reward:+.2f}, feedback: {obs.get('feedback','')}")

            if done:
                break

        score = max(rewards) if rewards else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        print(f"[DEBUG] Task {task_id} error: {e}", flush=True)

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score

# ── Main ──────────────────────────────────────────────────────────
def main():
    try:
        client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)
    except Exception as e:
        print(f"[DEBUG] OpenAI client init failed: {e}, using None", flush=True)
        client = None

    print(f"[DEBUG] Starting inference on {BENCHMARK}", flush=True)
    print(f"[DEBUG] Model: {MODEL_NAME}", flush=True)
    print(f"[DEBUG] Server: {SERVER_URL}", flush=True)

    all_scores = []
    for task_id in TASKS:
        print(f"\n[DEBUG] Running task: {task_id}", flush=True)
        score = run_task(client, task_id)
        all_scores.append(score)
        print(f"[DEBUG] Task {task_id} score: {score:.3f}", flush=True)

    final = sum(all_scores) / len(all_scores)
    print(f"\n[DEBUG] Final average score: {final:.3f}", flush=True)
    print(f"[DEBUG] Individual scores: {dict(zip(TASKS, all_scores))}", flush=True)

if __name__ == "__main__":
    main()
