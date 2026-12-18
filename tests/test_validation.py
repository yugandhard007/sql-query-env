import random
import unittest
from unittest.mock import patch, Mock

from fastapi.testclient import TestClient
from environment import build_db, grade, run_query
from server import app
from inference import run_task
from test_grader import LONDON, TOP, MONTH


class Validation(unittest.TestCase):
    def test_100_varied_databases(self):
        for seed in range(100):
            db = build_db()
            try:
                rng = random.Random(seed)
                db.executemany("UPDATE orders SET amount=? WHERE order_id=?",
                               [(rng.randrange(1,100000)/100, i) for i in range(1,21)])
                db.execute("UPDATE customers SET email = email || ?", (str(seed),))
                for task,sql,key,wrong in [
                    ('task_easy',LONDON,'email',''),
                    ('task_medium', TOP.replace('DESC, name', 'DESC, c.customer_id'), 'total_spent',0),
                    ('task_hard', MONTH.replace('DESC LIMIT','DESC, month LIMIT'),'revenue',0)
                ]:
                    with self.subTest(seed=seed, task=task):
                        rows,err = run_query(db,sql)
                        self.assertIsNone(err)
                        self.assertEqual(grade(task,rows,sql,conn=db)[0],1)
                        rows[0][key] = wrong
                        self.assertLess(grade(task,rows,sql,conn=db)[0],1)
            finally:
                db.close()

    def test_tie_at_cutoff(self):
        db=build_db()
        self.addCleanup(db.close)
        db.execute("UPDATE orders SET amount=760 WHERE order_id=7")
        for order,valid in [('ASC',True),('DESC',False)]:
            query=TOP.replace('DESC, name','DESC, c.customer_id '+order)
            rows,_=run_query(db,query)
            self.assertEqual(grade('task_medium',rows,query,conn=db)[0]==1, valid)

    def test_earliest_tied_month(self):
        db=build_db()
        self.addCleanup(db.close)
        db.execute("UPDATE orders SET amount=880 WHERE order_id=1")
        for order,valid in [('ASC',True),('DESC',False)]:
            query=MONTH.replace('DESC LIMIT','DESC, month '+order+' LIMIT')
            rows,_=run_query(db,query)
            self.assertEqual(grade('task_hard',rows,query,conn=db)[0]==1, valid)

    def test_http_retry_and_reset(self):
        client=TestClient(app)
        req={'task_id':'task_hard'}
        self.assertEqual(client.post('/reset',json=req).status_code,200)
        bad=client.post('/step',json=dict(req,sql_query="SELECT '2024-04' AS month, 0 AS revenue")).json()
        self.assertFalse(bad['done'])
        good=client.post('/step',json=dict(req,sql_query=MONTH)).json()
        self.assertEqual((good['reward'],good['done']),(1,True))
        self.assertEqual(client.post('/step',json=dict(req,sql_query=MONTH)).status_code,409)
        self.assertEqual(client.post('/reset',json=req).json()['observation']['attempt'],0)

    def test_no_answer_key_on_provider_failure(self):
        model=Mock()
        model.chat.completions.create.side_effect=RuntimeError('offline')
        with patch('inference.env_reset', return_value={'observation':{}}), patch('inference.env_step') as submit:
            with self.assertRaises(RuntimeError):
                run_task(model, 'task_easy')
            submit.assert_not_called()
