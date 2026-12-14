import json,unittest
from types import SimpleNamespace
from envelope_recovery import decode,install,MARKER
class Tests(unittest.TestCase):
 def test_malformed_args_are_tool_error_and_never_executed(self):
  import amp.agents.loop as loop
  original=loop.Agent.dispatch
  install(loop)
  try:
   for raw in ['{"code":"ep.observe()"} le ragged? }??','[]','not json']:
    text=json.dumps({'tool_name':'python','arguments_json':raw,'message':''})
    _,name,args,_,error=decode(text,[{'name':'python'}])
    self.assertIsNotNone(error)
    # Actual AMP dispatcher, no kernel/robot created; executing would fail this test.
    blocks,is_error,record=loop.Agent.dispatch(SimpleNamespace(),{'name':name,'input':args})
    self.assertTrue(is_error);self.assertIn('No tool or robot action',record['error'])
  finally:loop.Agent.dispatch=original
 def test_valid_code_is_unchanged(self):
  text=json.dumps({'tool_name':'python','arguments_json':json.dumps({'code':'obs=ep.observe()'}),'message':''})
  _,name,args,_,error=decode(text,[{'name':'python'}]);self.assertIsNone(error);self.assertEqual(args,{'code':'obs=ep.observe()'});self.assertEqual(name,'python')
 def test_actual_transport_counts_malformed_response(self):
  import io,tempfile
  from pathlib import Path
  from unittest.mock import patch
  import astra_session
  class Process:
   def __init__(self,cmd,**kw):
    self.stdin=io.StringIO();self.returncode=0
    response=json.dumps({'tool_name':'python','arguments_json':'{bad','message':''})
    for e in [{'type':'thread.started','thread_id':'test'},{'type':'item.completed','item':{'type':'agent_message','text':response}},{'type':'turn.completed','usage':{'input_tokens':10,'output_tokens':3,'cached_input_tokens':0}}]:kw['stdout'].write(json.dumps(e)+'\n')
   def poll(self):return self.returncode
  with tempfile.TemporaryDirectory() as d:
   c=astra_session.AstraClient(Path(d),max_calls=1,wall_s=60)
   with patch.object(astra_session,'isolated_command',side_effect=lambda *a:['bwrap','--dir',str(Path.home()/'.codex'),'--ephemeral','-']),patch.object(astra_session.subprocess,'Popen',Process):
    result=c.create(system=[{'type':'text','text':'test'}],messages=[{'role':'user','content':[{'type':'text','text':'test'}]}],tools=[{'name':'python'}])
   self.assertEqual(c.calls,1);self.assertIn(MARKER,result.content[0]['input'])
   r=json.loads(next(Path(d).glob('*/record.json')).read_text());self.assertTrue(r['transport_valid']);self.assertFalse(r['envelope_valid']);self.assertEqual(r['usage']['output_tokens'],3)
if __name__=='__main__':unittest.main()
