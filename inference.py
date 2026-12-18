import json
import os
from typing import List
import requests
from openai import OpenAI

API_BASE_URL = os.environ.get("API_BASE_URL", "https://api.openai.com/v1")
API_KEY      = os.environ.get("OPENAI_API_KEY")
MODEL_NAME   = os.environ.get("MODEL_NAME", "gpt-4o-mini")
SERVER_URL   = os.environ.get("SERVER_URL", "http://localhost:7860")

TASKS        = ["task_easy", "task_medium", "task_hard"]
MAX_STEPS    = 5
SUCCESS_SCORE_THRESHOLD = 1.0
BENCHMARK    = "sql-query-env"

def log_start(task, env, model):
    print(f"[START] task={task} env={env} model={model}", flush=True)

def log_step(step, action, reward, done, error=None):
    print(f"[STEP] step={step} reward={reward} done={done} action={str(action)[:100]}", flush=True)

def log_end(success, steps, score, rewards):
    print(f"[END] success={success} steps={steps} score={score} rewards={rewards}", flush=True)

def get_model_sql(client, task_id: str, step: int, obs: dict, history: List[str]) -> str:
    try:
        system_prompt = """You are an expert SQL analyst. Write correct SQLite SELECT queries.
Rules:
- Only SELECT queries
- Return ONLY the SQL, no markdown, no backticks
- Use strftime('%Y-%m', order_date) for month extraction"""

        history_str = "\n".join(history[-3:]) if history else "No previous attempts."
        user_prompt = f"""Question: {obs.get('question', '')}
Schema: {obs.get('schema', '')}
Previous attempts: {history_str}
Feedback: {obs.get('feedback', 'None')}
Attempt {step}/{MAX_STEPS}. Write the SQL:"""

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
        raise RuntimeError("Model request failed. No result was graded.") from exc

def env_reset(task_id: str) -> dict:
    r = requests.post(f"{SERVER_URL}/reset", json={"task_id": task_id}, timeout=30)
    r.raise_for_status()
    return r.json()

def env_step(task_id: str, sql: str) -> dict:
    r = requests.post(f"{SERVER_URL}/step", json={"task_id": task_id, "sql_query": sql}, timeout=30)
    r.raise_for_status()
    return r.json()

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

            sql = get_model_sql(client, task_id, step, obs, history)
            result = env_step(task_id, sql)
            obs = result["observation"]
            reward = float(result.get("reward", 0.0))
            done = result.get("done", False)

            rewards.append(reward)
            steps_taken = step
            log_step(step=step, action=sql, reward=reward, done=done, error=None)
            history.append(f"Step {step}: {sql[:100]} -> reward {reward:+.2f}")

            if done:
                break

        score = max(rewards) if rewards else 0.0
        score = min(max(score, 0.0), 1.0)
        success = score >= SUCCESS_SCORE_THRESHOLD

    except Exception as e:
        raise RuntimeError(f"Benchmark incomplete at {task_id}") from e

    finally:
        log_end(success=success, steps=steps_taken, score=score, rewards=rewards)

    return score

def main():
    if not API_KEY:
        raise SystemExit("Set OPENAI_API_KEY for the configured model provider.")
    client = OpenAI(base_url=API_BASE_URL, api_key=API_KEY)

    print(f"[DEBUG] Starting inference on {BENCHMARK}", flush=True)
    print(f"[DEBUG] Model: {MODEL_NAME}", flush=True)
    print(f"[DEBUG] Server: {SERVER_URL}", flush=True)

    all_scores = []
    for task_id in TASKS:
        print(f"[DEBUG] Running task: {task_id}", flush=True)
        score = run_task(client, task_id)
        all_scores.append(score)
        print(f"[DEBUG] Task {task_id} score: {score:.3f}", flush=True)

    final = sum(all_scores) / len(all_scores)
    print(f"[DEBUG] Final average score: {final:.3f}", flush=True)

if __name__ == "__main__":
    main()
