import sqlite3
import math
from collections import Counter, defaultdict
from contextlib import closing
from decimal import Decimal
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
        "question": "Find the top 5 customers by total order value. Return customer name and total_spent, ordered from highest to lowest. At the cutoff, prefer lower customer_id.",
        "answer_check": "top5",
        "expected_columns": ["name", "total_spent"],
        "difficulty": "medium",
    },
    "task_hard": {
        "question": "Calculate total revenue per month (format: YYYY-MM) and return the single best performing month with its revenue. Break ties by earliest month. Column names: month, revenue.",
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


def _read_only(action, arg, name, database, trigger):
    if action in (sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, getattr(sqlite3, "SQLITE_RECURSIVE", 33)):
        return sqlite3.SQLITE_OK
    if action == sqlite3.SQLITE_FUNCTION and name.lower() != "load_extension":
        return sqlite3.SQLITE_OK
    return sqlite3.SQLITE_DENY


def run_query(conn: sqlite3.Connection, sql: str):
    # The episode stays read-only through reference grading. Python 3.10
    # cannot clear the authorizer with None. Only reset the query budget.
    remaining = 1000
    def interrupt():
        nonlocal remaining
        remaining -= 1
        return remaining <= 0

    conn.set_authorizer(_read_only)
    conn.set_progress_handler(interrupt, 1000)
    try:
        cur = conn.execute(sql)
        if not cur.description:
            return [], "Only a query returning rows is allowed."
        cols = [d[0].casefold() for d in cur.description]
        if len(set(cols)) != len(cols):
            return [], "Duplicate column names. Use distinct aliases."
        rows = cur.fetchmany(101)
        if len(rows) > 100:
            return [], "Result exceeds 100 rows. Check your filter."
        return [dict(zip(cols, row)) for row in rows], None
    except sqlite3.Error as exc:
        return [], str(exc)
    finally:
        conn.set_progress_handler(None, 0)


def _reference(conn, task_id):
    """Compute the answer independently from base rows, without candidate SQL."""
    if task_id == "task_easy":
        return [(cid, name, email) for cid, name, email, city in conn.execute(
            "SELECT customer_id, name, email, city FROM customers") if city == "London"]
    totals = defaultdict(Decimal)
    for customer, amount, date in conn.execute("SELECT customer_id, amount, order_date FROM orders"):
        key = customer if task_id == "task_medium" else date[:7]
        totals[key] += Decimal(str(amount))
    ranked = sorted(totals, key=lambda k: (-totals[k], k))
    if task_id == "task_medium":
        names = dict(conn.execute("SELECT customer_id, name FROM customers"))
        return [(names[k], totals[k]) for k in ranked[:5]]
    return [(k, totals[k]) for k in ranked[:1]]


def grade(task_id: str, results: list, sql: str, *, conn=None) -> tuple[float, str]:
    """Grade complete rows. Standalone calls use the original exercise fixture."""
    if task_id not in TASKS:
        return 0.0, "Unknown task."
    if not results:
        return 0.0, "Query returned no results."
    if conn is None:
        with closing(build_db()) as db:
            return grade(task_id, results, sql, conn=db)
    columns = TASKS[task_id]["expected_columns"]
    if any(set(row) != set(columns) for row in results):
        return 0.1, "Return exactly these columns: " + ", ".join(columns)
    expected = _reference(conn, task_id)
    actual = []
    for row in results:
        values = tuple(row[key] for key in columns)
        if task_id != "task_easy":
            amount = values[1]
            if type(amount) not in (float, int) or not math.isfinite(amount):
                return 0.1, f"Return a finite number for {columns[1]}."
            # Tolerate floating point summation noise, never a cent or a fractional cent.
            money = Decimal(str(amount))
            if abs(money) > Decimal("1e15") or abs(money - round(money, 2)) > Decimal("0.0000001"):
                return 0.1, "Check the total and precision in cents."
            values = (values[0], round(money, 2))
        actual.append(values)
    hits = sum((Counter(actual) & Counter(expected)).values())
    total = len(expected)
    if hits == total == len(actual):
        if task_id == "task_medium" and any(a[1] < b[1] for a,b in zip(actual,actual[1:])):
            return 0.8, "All rows match. Sort total_spent from highest to lowest."
        return 1.0, "Correct. All required rows and values match."
    score = round(0.1 + 0.7 * hits / max(total, len(actual)), 3)
    return score, (f"{hits}/{total} complete rows match. Got {len(actual)} rows. "
                   "Check values, filters, aggregates and duplicate rows.")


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
        self.conn.close()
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
        if self.done:
            raise ValueError("Episode ended. Reset before the next query.")
        self.attempt += 1
        sql = action.sql_query.strip()

        results, error = run_query(self.conn, sql)
        self.last_result = results
        if error:
            forbidden = "not authorized" in error.lower() or "prohibited" in error.lower()
            score = -0.2 if forbidden else -0.1
            reason = "Only read-only queries are allowed." if forbidden else "SQL error: " + error
            info = {"error": "forbidden" if forbidden else error}
        else:
            score, reason = grade(self.task_id, results, sql, conn=self.conn)
            info = {"score": score}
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
        ), score, self.done, info

    def state(self) -> dict:
        return {
            "task_id": self.task_id,
            "attempt": self.attempt,
            "max_attempts": self.max_attempts,
            "done": self.done,
            "current_reward": self.current_reward,
        }
