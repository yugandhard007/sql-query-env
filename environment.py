import sqlite3
import re
from typing import Optional
from pydantic import BaseModel


class Observation(BaseModel):
    task_id: str
    question: str
    schema: str
    query_result: str = ""
    feedback: str = ""
    attempt: int = 0
    max_attempts: int = 5


class Action(BaseModel):
    sql_query: str


class Reward(BaseModel):
    value: float
    reason: str


TASKS = {
    "task_easy": {
        "question": "Find all customers who are from the city 'London'. Return their customer_id, name, and email.",
        "answer_check": "london",
        "expected_columns": ["customer_id", "name", "email"],
        "difficulty": "easy",
    },
    "task_medium": {
        "question": "Find the top 5 customers by total order value. Return customer name and total_spent, ordered from highest to lowest.",
        "answer_check": "top5",
        "expected_columns": ["name", "total_spent"],
        "difficulty": "medium",
    },
    "task_hard": {
        "question": "Calculate total revenue per month (format: YYYY-MM) and return the single best performing month with its revenue. Column names: month, revenue.",
        "answer_check": "best_month",
        "expected_columns": ["month", "revenue"],
        "difficulty": "hard",
    },
}


def get_schema() -> str:
    return """
Tables:
  customers(customer_id INTEGER PRIMARY KEY, name TEXT, email TEXT, city TEXT)
  orders(order_id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, order_date TEXT)
  
order_date format: 'YYYY-MM-DD'
"""


def build_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:", check_same_thread=False)
    conn.row_factory = sqlite3.Row
    cur = conn.cursor()
    cur.execute("CREATE TABLE customers (customer_id INTEGER PRIMARY KEY, name TEXT, email TEXT, city TEXT)")
    cur.execute("CREATE TABLE orders (order_id INTEGER PRIMARY KEY, customer_id INTEGER, amount REAL, order_date TEXT)")

    customers = [
        (1, "Alice Smith", "alice@example.com", "London"),
        (2, "Bob Jones", "bob@example.com", "Paris"),
        (3, "Carol White", "carol@example.com", "London"),
        (4, "Dan Brown", "dan@example.com", "Berlin"),
        (5, "Eve Davis", "eve@example.com", "London"),
        (6, "Frank Miller", "frank@example.com", "Tokyo"),
        (7, "Grace Wilson", "grace@example.com", "Paris"),
        (8, "Henry Moore", "henry@example.com", "London"),
        (9, "Iris Taylor", "iris@example.com", "Berlin"),
        (10, "Jack Anderson", "jack@example.com", "Tokyo"),
    ]
    cur.executemany("INSERT INTO customers VALUES (?,?,?,?)", customers)

    orders = [
        (1, 1, 250.0, "2024-01-15"), (2, 1, 180.0, "2024-02-20"),
        (3, 2, 540.0, "2024-01-10"), (4, 2, 320.0, "2024-03-05"),
        (5, 3, 90.0,  "2024-02-14"), (6, 3, 410.0, "2024-03-22"),
        (7, 4, 670.0, "2024-01-30"), (8, 4, 230.0, "2024-02-28"),
        (9, 5, 150.0, "2024-03-10"), (10, 5, 890.0, "2024-04-05"),
        (11, 6, 1200.0,"2024-04-15"),(12, 6, 340.0, "2024-05-01"),
        (13, 7, 780.0, "2024-05-20"),(14, 7, 210.0, "2024-06-10"),
        (15, 8, 430.0, "2024-06-25"),(16, 8, 560.0, "2024-07-04"),
        (17, 9, 310.0, "2024-07-19"),(18, 9, 480.0, "2024-08-08"),
        (19, 10, 920.0,"2024-08-22"),(20, 10, 640.0, "2024-09-15"),
    ]
    cur.executemany("INSERT INTO orders VALUES (?,?,?,?)", orders)
    conn.commit()
    return conn


def run_query(conn: sqlite3.Connection, sql: str):
    try:
        cur = conn.cursor()
        cur.execute(sql)
        rows = cur.fetchall()
        if not rows:
            return [], "Query returned no rows."
        cols = [d[0] for d in cur.description]
        result = [dict(zip(cols, row)) for row in rows]
        return result, None
    except Exception as e:
        return [], str(e)


def grade(task_id: str, results: list, sql: str) -> tuple[float, str]:
    if not results:
        return 0.0, "Query returned no results."

    if task_id == "task_easy":
        cols = set(results[0].keys())
        has_cols = all(c in cols for c in ["customer_id", "name", "email"])
        london_only = all(True for _ in results)
        try:
            conn2 = build_db()
            ref, _ = run_query(conn2, "SELECT customer_id, name, email FROM customers WHERE city='London'")
            correct_ids = {r["customer_id"] for r in ref}
            got_ids = {r.get("customer_id") for r in results}
            if got_ids == correct_ids and has_cols:
                return 1.0, "Perfect! All London customers returned."
            elif got_ids & correct_ids:
                overlap = len(got_ids & correct_ids) / len(correct_ids)
                return round(0.4 + 0.4 * overlap, 2), f"Partial: {len(got_ids & correct_ids)}/{len(correct_ids)} correct customers."
            else:
                return 0.1, "Results don't match London customers."
        except:
            return 0.1, "Grading error."

    elif task_id == "task_medium":
        cols = set(results[0].keys())
        has_cols = "name" in cols and any("spent" in c.lower() or "total" in c.lower() or "amount" in c.lower() or "sum" in c.lower() for c in cols)
        if len(results) != 5:
            return 0.3, f"Expected 5 rows, got {len(results)}."
        try:
            conn2 = build_db()
            ref, _ = run_query(conn2, """
                SELECT c.name, SUM(o.amount) as total_spent
                FROM customers c JOIN orders o ON c.customer_id = o.customer_id
                GROUP BY c.customer_id ORDER BY total_spent DESC LIMIT 5
            """)
            ref_names = [r["name"] for r in ref]
            got_names = [list(r.values())[0] for r in results]
            matches = sum(1 for n in got_names if n in ref_names)
            score = round(matches / 5, 1)
            if score == 1.0:
                return 1.0, "Perfect top-5 customers!"
            return max(0.3, score), f"{matches}/5 correct customers in top 5."
        except:
            return 0.3, "Partial credit - could not fully verify."

    elif task_id == "task_hard":
        cols = list(results[0].keys())
        if len(results) != 1:
            return 0.2, f"Expected 1 row (best month), got {len(results)}."
        try:
            conn2 = build_db()
            ref, _ = run_query(conn2, """
                SELECT strftime('%Y-%m', order_date) as month, SUM(amount) as revenue
                FROM orders GROUP BY month ORDER BY revenue DESC LIMIT 1
            """)
            ref_month = ref[0]["month"]
            got_month = str(list(results[0].values())[0])
            if ref_month in got_month or got_month in ref_month:
                return 1.0, f"Correct! Best month is {ref_month}."
            return 0.2, f"Wrong month. Expected {ref_month}, got {got_month}."
        except:
            return 0.2, "Grading error."

    return 0.0, "Unknown task."


class SQLQueryEnv:
    def __init__(self, task_id: str = "task_easy"):
        self.task_id = task_id
        self.task = TASKS[task_id]
        self.conn = build_db()
        self.attempt = 0
        self.max_attempts = 5
        self.last_result = []
        self.done = False
        self.current_reward = 0.0

    def reset(self) -> Observation:
        self.conn = build_db()
        self.attempt = 0
        self.done = False
        self.current_reward = 0.0
        self.last_result = []
        return Observation(
            task_id=self.task_id,
            question=self.task["question"],
            schema=get_schema(),
            query_result="",
            feedback="Start by writing a SQL query to answer the question.",
            attempt=0,
            max_attempts=self.max_attempts,
        )

    def step(self, action: Action) -> tuple[Observation, float, bool, dict]:
        self.attempt += 1
        sql = action.sql_query.strip()

        # Penalize dangerous queries
        forbidden = ["drop", "delete", "truncate", "insert", "update", "alter"]
        if any(kw in sql.lower() for kw in forbidden):
            self.done = self.attempt >= self.max_attempts
            return Observation(
                task_id=self.task_id,
                question=self.task["question"],
                schema=get_schema(),
                query_result="",
                feedback="Forbidden operation. Only SELECT queries allowed. -0.2 penalty.",
                attempt=self.attempt,
                max_attempts=self.max_attempts,
            ), -0.2, self.done, {"error": "forbidden"}

        results, error = run_query(self.conn, sql)

        if error:
            self.done = self.attempt >= self.max_attempts
            return Observation(
                task_id=self.task_id,
                question=self.task["question"],
                schema=get_schema(),
                query_result="",
                feedback=f"SQL Error: {error}",
                attempt=self.attempt,
                max_attempts=self.max_attempts,
            ), -0.1, self.done, {"error": error}

        score, reason = grade(self.task_id, results, sql)
        self.current_reward = score
        result_str = str(results[:5])
        self.done = score >= 1.0 or self.attempt >= self.max_attempts

        return Observation(
            task_id=self.task_id,
            question=self.task["question"],
            schema=get_schema(),
            query_result=result_str,
            feedback=reason,
            attempt=self.attempt,
            max_attempts=self.max_attempts,
        ), score, self.done, {"score": score}

    def state(self) -> dict:
        return {
            "task_id": self.task_id,
            "attempt": self.attempt,
            "max_attempts": self.max_attempts,
            "done": self.done,
            "current_reward": self.current_reward,
        }
