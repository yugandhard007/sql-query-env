import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from environment import SQLQueryEnv, Action, Observation, TASKS

app = FastAPI(
    title="SQL Query Environment",
    description="OpenEnv-compatible SQL query environment for agent training",
    version="1.0.0",
)

# One env instance per task, keyed by task_id
envs: dict[str, SQLQueryEnv] = {}


def get_env(task_id: str) -> SQLQueryEnv:
    if task_id not in TASKS:
        raise HTTPException(status_code=404, detail=f"Unknown task_id: {task_id}. Valid: {list(TASKS.keys())}")
    if task_id not in envs:
        envs[task_id] = SQLQueryEnv(task_id=task_id)
    return envs[task_id]


class StepRequest(BaseModel):
    task_id: str = "task_easy"
    sql_query: str


class ResetRequest(BaseModel):
    task_id: str = "task_easy"


@app.get("/")
def root():
    return {
        "name": "sql-query-env",
        "version": "1.0.0",
        "status": "running",
        "tasks": list(TASKS.keys()),
        "endpoints": ["/reset", "/step", "/state", "/tasks", "/health"],
    }


@app.get("/health")
def health():
    return {"status": "ok"}


@app.get("/tasks")
def list_tasks():
    return {
        "tasks": [
            {
                "id": tid,
                "name": t["difficulty"].upper() + " - " + t["question"][:60],
                "difficulty": t["difficulty"],
            }
            for tid, t in TASKS.items()
        ]
    }


@app.post("/reset")
def reset(req: ResetRequest):
    env = get_env(req.task_id)
    obs = env.reset()
    return {
        "observation": obs.model_dump(),
        "reward": 0.0,
        "done": False,
        "info": {"task_id": req.task_id},
    }


@app.post("/step")
def step(req: StepRequest):
    env = get_env(req.task_id)
    action = Action(sql_query=req.sql_query)
    obs, reward, done, info = env.step(action)
    return {
        "observation": obs.model_dump(),
        "reward": reward,
        "done": done,
        "info": info,
    }


@app.get("/state")
def state(task_id: str = "task_easy"):
    env = get_env(task_id)
    return env.state()


if __name__ == "__main__":
    import uvicorn
    port = int(os.environ.get("PORT", 7860))
    uvicorn.run(app, host="0.0.0.0", port=port)
