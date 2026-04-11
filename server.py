import os
from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel
from typing import Optional
from environment import SQLQueryEnv, Action, Observation, TASKS

app = FastAPI(
    title="SQL Query Environment",
    description="OpenEnv-compatible SQL query environment for agent training",
    version="1.0.0",
)

envs: dict[str, SQLQueryEnv] = {}


def get_env(task_id: str) -> SQLQueryEnv:
    if task_id not in TASKS:
        raise HTTPException(status_code=404, detail=f"Unknown task_id: {task_id}. Valid: {list(TASKS.keys())}")
    if task_id not in envs:
        envs[task_id] = SQLQueryEnv(task_id=task_id)
    return envs[task_id]


class StepRequest(BaseModel):
    task_id: Optional[str] = "task_easy"
    sql_query: str


class ResetRequest(BaseModel):
    task_id: Optional[str] = "task_easy"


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
async def reset(req: Optional[ResetRequest] = None):
    task_id = req.task_id if req and req.task_id else "task_easy"
    env = get_env(task_id)
    obs = env.reset()
    return {
        "observation": obs.model_dump(),
        "reward": 0.0,
        "done": False,
        "info": {"task_id": task_id},
    }


@app.post("/step")
def step(req: StepRequest):
    task_id = req.task_id or "task_easy"
    env = get_env(task_id)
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
