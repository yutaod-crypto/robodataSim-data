import json,tempfile,time,unittest
from pathlib import Path
from transport_recovery import RecoveryMixin,transient_failure
from amp.agents.llm.base import LLMError

class Fake(RecoveryMixin):
 retry_delays=(0,0)
 def __init__(self,root,failures=1,kind='429'):
  self.log_dir=Path(root);self.calls=0;self.session='original';self.end_time=time.monotonic()+60;self.deadline=None;self.should_abort=None
  self.failures=failures;self.kind=kind;self.seen=[];self.motion_count=17
 def _create_once(self,**kwargs):
  self.calls+=1;self.seen.append(kwargs)
  f=self.log_dir/str(len(self.seen));f.mkdir();self.request_folder=f
  if len(self.seen)<=self.failures:
   events=[{'type':'turn.failed','error':{'message':self.kind}}]
   if self.kind=='partial 429':events.insert(0,{'type':'item.completed','item':{'type':'agent_message','text':'{}'}})
   (f/'events.jsonl').write_text('\n'.join(json.dumps(e) for e in events))
   (f/'record.json').write_text(json.dumps({'transport_valid':False,'raw_cumulative_usage':{}}))
   raise LLMError('fake provider failure')
  (f/'record.json').write_text(json.dumps({'transport_valid':True}))
  return 'one decision'

class Tests(unittest.TestCase):
 def test_recovery_preserves_history_motion_and_call_budget(self):
  with tempfile.TemporaryDirectory() as d:
   c=Fake(d,2);messages=[{'role':'user','content':'same observation'}]
   self.assertEqual(c.create(messages=messages),'one decision')
   self.assertEqual(c.calls,1);self.assertEqual(c.motion_count,17)
   self.assertTrue(all(v['messages'] is messages for v in c.seen))
   self.assertEqual(c.session,None)
   self.assertEqual(len(list(Path(d).glob('retry_attempts/*/record.json'))),2)
   self.assertEqual(len(list(Path(d).glob('*/record.json'))),1)
 def test_auth_and_partial_output_never_retry(self):
  for kind in ['401 unauthorized','partial 429','invalid schema']:
   with self.subTest(kind=kind),tempfile.TemporaryDirectory() as d:
    c=Fake(d,1,kind)
    with self.assertRaises(LLMError):c.create(messages=[])
    self.assertEqual(len(c.seen),1)
 def test_retry_limit(self):
  with tempfile.TemporaryDirectory() as d:
   c=Fake(d,100)
   with self.assertRaises(LLMError):c.create(messages=[])
   self.assertEqual(len(c.seen),3)
 def test_wall_budget_not_extended(self):
  with tempfile.TemporaryDirectory() as d:
   c=Fake(d);c.end_time=time.monotonic()-1
   with self.assertRaises(LLMError):c.create(messages=[])
   self.assertEqual(len(c.seen),1)
 def test_completed_usage_never_retry(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'record.json').write_text(json.dumps({'raw_cumulative_usage':{'input_tokens':10}}))
   (p/'events.jsonl').write_text(json.dumps({'type':'error','message':'429'}))
   self.assertFalse(transient_failure(p))
 def test_mirror_moves_stale_failed_records(self):
  # Exercise the actual runner's mirror function without importing its launch side effects.
  import ast,shutil
  src=(Path(__file__).resolve().parents[1]/'runner/run_one.py').read_text()
  node=next(n for n in ast.parse(src).body if isinstance(n,ast.FunctionDef) and n.name=='mirror')
  with tempfile.TemporaryDirectory() as d:
   ep=Path(d)/'local';dest=Path(d)/'dest'
   for p in [ep/'transport/retry_attempts/request',dest/'episode/transport/request']:
    p.mkdir(parents=True);(p/'record.json').write_text('{"transport_valid":false}')
   ns={'ep':ep,'out':dest,'shutil':shutil};exec(compile(ast.Module(body=[node],type_ignores=[]),'mirror','exec'),ns);ns['mirror']()
   self.assertFalse((dest/'episode/transport/request').exists())
   self.assertTrue((dest/'episode/transport/retry_attempts/request/record.json').exists())
 def test_actual_transport_429_then_single_decision(self):
  import io
  from unittest.mock import patch
  import astra_session
  counts=[]
  class Process:
   def __init__(self,cmd,**kwargs):
    counts.append(cmd);self.stdin=io.StringIO();self.returncode=1 if len(counts)==1 else 0
    if self.returncode:
     events=[{'type':'thread.started','thread_id':'failed'}, {'type':'error','message':'exceeded retry limit, last status: 429 Too Many Requests'}, {'type':'turn.failed','error':{'message':'429 Too Many Requests'}}]
    else:
     events=[{'type':'thread.started','thread_id':'healthy'}, {'type':'item.completed','item':{'type':'agent_message','text':json.dumps({'tool_name':'check','arguments_json':'{}','message':''})}}, {'type':'turn.completed','usage':{'input_tokens':10,'cached_input_tokens':0,'output_tokens':2}}]
    for e in events:kwargs['stdout'].write(json.dumps(e)+'\n')
   def poll(self):return self.returncode
  with tempfile.TemporaryDirectory() as d:
   c=astra_session.AstraClient(Path(d),max_calls=1,wall_s=60);c.retry_delays=(0,)
   with patch.object(astra_session,'isolated_command',side_effect=lambda *a:['bwrap','--dir',str(Path.home()/'.codex'),'--ephemeral','-']),patch.object(astra_session.subprocess,'Popen',Process):
    t=c.create(system=[{'type':'text','text':'test'}],messages=[{'role':'user','content':[{'type':'text','text':'same scene'}]}],tools=[{'name':'check','input_schema':{'type':'object'}}])
   self.assertEqual(c.calls,1);self.assertEqual(c.session,'healthy')
   self.assertEqual(len(t.content),1);self.assertEqual(t.content[0]['name'],'check')
   self.assertEqual(len(list(Path(d).glob('*/record.json'))),1)
   self.assertEqual(len(list(Path(d).glob('retry_attempts/*/record.json'))),1)
 def test_capacity_warning_respects_provider_wait(self):
  from transport_recovery import capacity_backoff
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'record.json').write_text(json.dumps({'transport_valid':False,'raw_cumulative_usage':{},'interrupted':'capacity wait','retryable_abort':True}))
   (p/'events.jsonl').write_text(json.dumps({'type':'thread.started','thread_id':'x'}))
   (p/'stderr.log').write_text('retrying sampling request (1/5 in 361.98s): Selected model is at capacity. Please try a different model.')
   self.assertGreaterEqual(capacity_backoff(p),361.98)
   self.assertTrue(transient_failure(p))
 def test_episode_abort_is_not_a_retry(self):
  with tempfile.TemporaryDirectory() as d:
   p=Path(d);(p/'record.json').write_text(json.dumps({'transport_valid':False,'raw_cumulative_usage':{},'interrupted':'Episode wall deadline','retryable_abort':False}))
   (p/'events.jsonl').write_text(json.dumps({'type':'error','message':'429'}))
   self.assertFalse(transient_failure(p))
 def test_actual_capacity_timeout_and_abort_always_write_record(self):
  import io,itertools
  from unittest.mock import patch
  import astra_session
  for mode in ('capacity','timeout','caller_abort'):
   with self.subTest(mode=mode),tempfile.TemporaryDirectory() as d:
    class Process:
     def __init__(self,cmd,**kwargs):
      self.stdin=io.StringIO();self.returncode=None
      kwargs['stdout'].write(json.dumps({'type':'thread.started','thread_id':'pending'})+'\n');kwargs['stdout'].flush()
      if mode=='capacity':
       kwargs['stderr'].write('retrying sampling request (1/5 in 361.98s): Selected model is at capacity.');kwargs['stderr'].flush()
     def poll(self):return self.returncode
     def terminate(self):self.returncode=-15
     def wait(self,timeout=None):return self.returncode
    c=astra_session.AstraClient(Path(d),max_calls=1,wall_s=1000);c.retry_delays=();c.end_time=float('inf')
    if mode=='caller_abort':c.should_abort=lambda:'episode stopped'
    ticks=itertools.count(0,151 if mode=='timeout' else .001)
    with patch.object(astra_session,'isolated_command',side_effect=lambda *a:['bwrap','--dir',str(Path.home()/'.codex'),'--ephemeral','-']),patch.object(astra_session.subprocess,'Popen',Process),patch.object(astra_session.time,'monotonic',side_effect=lambda:next(ticks)):
     with self.assertRaises(LLMError):c.create(system=[{'type':'text','text':'test'}],messages=[{'role':'user','content':[{'type':'text','text':'same observation'}]}],tools=[{'name':'check','input_schema':{'type':'object'}}])
    records=list(Path(d).glob('*/record.json'));self.assertEqual(len(records),1)
    record=json.loads(records[0].read_text());self.assertFalse(record['transport_valid'])
    self.assertEqual(record['retryable_abort'],mode!='caller_abort')
    self.assertEqual(transient_failure(records[0].parent),mode!='caller_abort')
if __name__=='__main__':unittest.main()
