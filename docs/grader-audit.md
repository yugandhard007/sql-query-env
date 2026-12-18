# The month was right. Revenue was zero. Why did my SQL grader give full credit?

In a reinforcement learning environment, a reward of 1.0 tells the agent it can stop. In my first grader, a query could earn that reward even when it gave an analyst a completely wrong sales total.

## A test that exposed the problem

The task asks for the highest-revenue month and its revenue. Try this query against the exercise database.

```sql
SELECT strftime('%Y-%m', order_date) AS month, 0 AS revenue
FROM orders
GROUP BY month
ORDER BY SUM(amount) DESC
LIMIT 1;
```

It finds April 2024. It also reports zero revenue. The two April orders total 2,090. The [original comparison](https://github.com/yugandhard007/sql-query-env/blob/94583c75716b28f92a747bd2d67c591237ba580c/environment.py#L155-L170) inspected only the first returned value and accepted a substring of the month. The amount never entered the decision.

The same pattern appeared in the other two tasks. Keeping the right identifiers while blanking the emails or replacing all five spending totals with zero still earned full credit.

## Moving from column checks to result checks

I wanted to allow equivalent SQL written in different ways. Comparing SQL strings would reject valid solutions. Instead, the reference calculation reads the base rows independently and computes sums using decimal arithmetic. The grader compares the answer against that reference.

- Every requested column must appear exactly once. The order of named columns is flexible.
- Every row counts. A set would hide duplicates, so the grader compares row multiplicities.
- Task-specific ordering matters. The fixture contains two customers who both spent 990. They can appear in either order. A tie at the fifth position needs a deterministic cutoff.
- A query that gets the correct month but reports zero now earns 0.1. It can use its next attempt to fix the amount.

I also found a separate measurement problem. When the provider failed, the benchmark runner could substitute a correct query from the answer key. The runner now stops with an error and the old baseline has been withdrawn.

## What the tests establish

[Three controls and their broken variants](../tests/test_grader.py) cover the original failures. [A second suite](../tests/test_validation.py) changes emails and order values across 100 seeded databases. It checks that 300 valid results earn full credit and 300 deliberately corrupted results do not. The suite also exercises the HTTP retry path, terminal state, ties and a simulated provider outage.

The [first CI run](https://github.com/yugandhard007/sql-query-env/actions/runs/50301312670) caught a compatibility issue. Clearing SQLite’s authorizer with None worked in Python 3.12 but left the reference query blocked in 3.10. The episode now stays read-only through grading. [Both Python versions passed after the fix](https://github.com/yugandhard007/sql-query-env/actions/runs/50301996027).

## What remains open

This is still a small database with known questions. A hard-coded answer could match a fixed exercise. The next useful experiment is to evaluate candidate queries on fresh fixtures unseen by the agent, and record first-attempt accuracy, final accuracy, failures and the cost of retries separately.

The reporting skill on Agensi is a separate product. The tests described here are for this public SQLite environment.
