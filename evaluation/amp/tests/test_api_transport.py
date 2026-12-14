"""Offline HTTP/SSE test: images, tools, key header, cached usage and follow-up history."""
import base64,io,json,threading,unittest
from http.server import BaseHTTPRequestHandler,HTTPServer
from PIL import Image
from api_agent import OpenAIAPIClient
class TestAPI(unittest.TestCase):
    def test_images_tool_calls_usage_and_prefix(self):
        requests=[]
        class Handler(BaseHTTPRequestHandler):
            def log_message(self,*args):pass
            def do_POST(self):
                body=json.loads(self.rfile.read(int(self.headers['Content-Length'])));requests.append(body)
                assert self.headers['Authorization']=='Bearer local-test-placeholder'
                self.send_response(200);self.send_header('Content-Type','text/event-stream');self.end_headers()
                chunks=[{'id':'local','choices':[{'index':0,'delta':{'role':'assistant','tool_calls':[{'index':0,'id':'call_local','type':'function','function':{'name':'ready','arguments':'{"ok":true}'}}]},'finish_reason':None}]}, {'id':'local','choices':[{'index':0,'delta':{},'finish_reason':'tool_calls'}]}, {'id':'local','choices':[],'usage':{'prompt_tokens':1200,'completion_tokens':20,'prompt_tokens_details':{'cached_tokens':1024},'completion_tokens_details':{'reasoning_tokens':5}}}]
                for chunk in chunks:self.wfile.write(('data: '+json.dumps(chunk)+'\n\n').encode())
                self.wfile.write(b'data: [DONE]\n\n')
        server=HTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
        try:
            client=OpenAIAPIClient('test-model',base_url=f'http://127.0.0.1:{server.server_port}/v1',thinking='medium',efforts={'medium':'medium'},api_key='local-test-placeholder',native_history=True,context_tokens=200000,max_tokens=100)
            buf=io.BytesIO();Image.new('RGB',(64,64),'red').save(buf,format='PNG')
            messages=[{'role':'user','content':[{'type':'text','text':'Check image'},{'type':'image','source':{'type':'base64','media_type':'image/png','data':base64.b64encode(buf.getvalue()).decode()}}]}]
            tools=[{'name':'ready','description':'ready','input_schema':{'type':'object','properties':{'ok':{'type':'boolean'}},'required':['ok']}}]
            turn=client.create(system=[{'type':'text','text':'Static instruction'}],messages=messages,tools=tools)
            self.assertTrue(any(x.get('name')=='ready' and x.get('input')=={'ok':True} for x in turn.content))
            self.assertEqual(turn.usage['cache_read_input_tokens'],1024)
            self.assertEqual(turn.usage['output_tokens_details']['thinking_tokens'],5)
            messages += [{'role':'assistant','content':turn.content},{'role':'user','content':[{'type':'tool_result','tool_use_id':'call_local','content':'ok'}]}]
            client.create(system=[{'type':'text','text':'Static instruction'}],messages=messages,tools=tools)
            self.assertEqual(requests[1]['messages'][:len(requests[0]['messages'])],requests[0]['messages'])
            self.assertTrue(any(x.get('type')=='image_url' for m in requests[0]['messages'] for x in (m.get('content') if isinstance(m.get('content'),list) else [])))
            self.assertIn('tool_calls',requests[1]['messages'][-2])
            self.assertIn('max_completion_tokens',requests[0]);self.assertNotIn('chat_template_kwargs',requests[0])
        finally:server.shutdown();server.server_close();thread.join()
if __name__=='__main__':unittest.main()
