import json,tempfile,unittest
from pathlib import Path
from termination_status import classify
class TestEnding(unittest.TestCase):
 def fixture(self,p,error='Development transport call/wall cap reached',calls=2,limit=True):
  (p/'trace').mkdir();events=[]
  if limit:events.append({'kind':'agent.limit','data':{'turn':2,'limit':'turn limit (2 turns)'}})
  events.extend([{'kind':'agent.llm.error','data':{'turn':3,'error':error}},{'kind':'agent.run.end','data':{'end_reason':'api_error'}}])
  (p/'trace/agent.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
  for i in range(calls):
   f=p/'transport'/str(i)/'events.jsonl';f.parent.mkdir(parents=True);f.write_text('')
  return [{'returncode':0,'transport_valid':True} for _ in range(calls)]
 def test_post_budget_report_is_normal_limit(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);r=self.fixture(p);out=classify(p,r,2);self.assertTrue(out['model_transport_ok']);self.assertTrue(out['budget_exhausted'])
 def test_real_error_short_trial_and_missing_limit_are_not_budget(self):
  for kwargs in [{'error':'Invalid structured tool envelope'},{'calls':1},{'limit':False}]:
   with self.subTest(kwargs=kwargs),tempfile.TemporaryDirectory() as d:
    p=Path(d);r=self.fixture(p,**kwargs);out=classify(p,r,2);self.assertFalse(out['model_transport_ok']);self.assertFalse(out['budget_exhausted'])
if __name__=='__main__':unittest.main()
