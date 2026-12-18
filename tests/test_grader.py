"""Each negative example executes real SQL against the same fixture as its control."""
import unittest

from environment import SQLQueryEnv, Action

LONDON = "SELECT customer_id, name, email FROM customers WHERE city='London'"
TOP = """SELECT c.name, SUM(o.amount) AS total_spent FROM customers c
         JOIN orders o USING(customer_id) GROUP BY c.customer_id
         ORDER BY total_spent DESC, name LIMIT 5"""
MONTH = """SELECT strftime('%Y-%m', order_date) AS month, SUM(amount) AS revenue
           FROM orders GROUP BY month ORDER BY revenue DESC LIMIT 1"""


class Grading(unittest.TestCase):
    def check(self, level, query, correct=False):
        env = SQLQueryEnv('task_' + level)
        self.addCleanup(env.conn.close)
        obs, reward, done, info = env.step(Action(sql_query=query))
        self.assertEqual((reward == 1, done), (correct, correct), (query, obs.feedback))
        self.assertEqual(env.state()['current_reward'], reward)
        return reward, obs

    def test_controls(self):
        for level, sql in [('easy', LONDON), ('medium', TOP), ('hard', MONTH)]:
            with self.subTest(level=level):
                self.check(level, sql, True)

    def test_empty_email(self):
        self.check('easy', LONDON.replace(', email', ", '' AS email"))

    def test_wrong_totals(self):
        self.check('medium', TOP.replace('SUM(o.amount)', '0').replace('total_spent DESC', 'SUM(o.amount) DESC'))

    def test_wrong_revenue(self):
        self.check('hard', MONTH.replace('SUM(amount)', '0').replace('revenue DESC', 'SUM(amount) DESC'))

    def test_other_bad_results(self):
        for level, queries in {
            'easy': [LONDON + ' UNION ALL ' + LONDON, LONDON + ' LIMIT 3', LONDON.split(' WHERE')[0],
                     LONDON.replace('name,', "'Wrong' AS name,"), LONDON.replace('email', 'email, city')],
            'medium': [TOP.replace('DESC', 'ASC'), TOP.replace('LIMIT 5','LIMIT 4'),
                       'SELECT * FROM ('+TOP+') ORDER BY total_spent ASC',
                       TOP.replace('SUM(o.amount)', 'SUM(o.amount)+0.01'),
                       TOP.replace('c.name', "'Jack Anderson' AS name"),
                       TOP.replace(' AS total_spent',' AS bad').replace('total_spent DESC','bad DESC')],
            'hard': [MONTH.replace('SUM(amount)', 'SUM(amount)-0.01'), MONTH.replace('%Y-%m','%Y'),
                     MONTH.replace('LIMIT 1','LIMIT 2'), "SELECT '2024-04' AS month",
                     "SELECT '2024-04' AS month, NULL AS revenue", "SELECT '2024-04' AS month, '2090' AS revenue",
                     "SELECT '2024-04' AS month, 2090 AS revenue, 0 AS revenue"]
        }.items():
            for query in queries:
                with self.subTest(query=query):
                    self.check(level, query)

    def test_valid_variants(self):
        self.check('easy', LONDON + ' ORDER BY name DESC', True)
        self.check('easy', LONDON.replace('name, email', 'EMAIL, NAME'), True)
        self.check('medium', TOP.replace(', name', ', name DESC'), True)
        self.check('hard', 'WITH x AS (' + MONTH + ') SELECT revenue, month FROM x', True)

    def test_feedback_and_retry(self):
        env = SQLQueryEnv('task_medium')
        self.addCleanup(env.conn.close)
        o, score, done, _ = env.step(Action(sql_query=TOP.replace('LIMIT 5','LIMIT 4')))
        self.assertTrue(0 < score < 1 and not done)
        self.assertIn('5', o.feedback)
        self.assertEqual(env.step(Action(sql_query=TOP))[1:3], (1, True))
        with self.assertRaises(ValueError):
            env.step(Action(sql_query=TOP))
        self.assertEqual(env.reset().attempt, 0)
        self.addCleanup(env.conn.close)

    def test_errors(self):
        for sql, penalty in [('UPDATE customers SET name=1', -0.2), ('CREATE TABLE extra(x)', -0.2),
                             ('SELECT bad FROM customers', -0.1), ('SELECT * FROM orders WHERE 0', 0)]:
            with self.subTest(sql=sql):
                self.assertEqual(self.check('easy', sql)[0], penalty)

    def test_attempt_limit(self):
        env = SQLQueryEnv('task_easy')
        self.addCleanup(env.conn.close)
        for n in range(1, 6):
            obs, _, done, _ = env.step(Action(sql_query='SELECT 1'))
            self.assertEqual((obs.attempt,done),(n,n==5))
