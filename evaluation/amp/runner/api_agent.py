"""Direct API option: upstream AMP tools/history, same declared context headroom.

No Codex credentials, local response cache or cross-episode policy history.
"""
import argparse,os,json,time,uuid
from pathlib import Path
from run_policy import CONFIG,MODEL,EFFORT,MAX_CALLS,WALL_SECONDS
from amp.agents.llm.openai_chat import OpenAIChatClient

class OpenAIAPIClient(OpenAIChatClient):
    """Native OpenAI Chat Completions parameters; upstream SSE/tool/usage parser."""
    def __init__(self,*args,**kwargs):
        super().__init__(*args,**kwargs)
        self.calls=0;self.end_time=time.monotonic()+WALL_SECONDS;self.log_dir=None
    def create(self,**kwargs):
        from amp.agents.llm.base import Aborted
        if self.calls>=MAX_CALLS or time.monotonic()>=self.end_time:raise Aborted('Total model-call/wall budget reached, including report calls')
        self.calls+=1;started=time.monotonic()
        turn=super().create(**kwargs)
        if self.log_dir:
            folder=self.log_dir/uuid.uuid4().hex;folder.mkdir(parents=True)
            u=turn.usage;usage=dict(input_tokens=u.get('input_tokens',0),cached_input_tokens=u.get('cache_read_input_tokens',0),cache_write_input_tokens=u.get('cache_creation_input_tokens',0),output_tokens=u.get('output_tokens',0),reasoning_output_tokens=u.get('output_tokens_details',{}).get('thinking_tokens',0))
            (folder/'record.json').write_text(json.dumps(dict(model=self.model,reasoning=self.thinking,transport_valid=True,usage=usage,elapsed_s=time.monotonic()-started,request_attempts=turn.attempts,model_decision_counted=True),indent=2)+'\n')
        return turn
    def parse(self,rec,hdrs,rid,body):
        # Upstream parser expects max_tokens; the HTTP request uses the modern field.
        turn=super().parse(rec,hdrs,rid,{**body,'max_tokens':body['max_completion_tokens']})
        raw=turn.usage.get('raw',{})
        turn.usage['output_tokens_details']['thinking_tokens']=raw.get('completion_tokens_details',{}).get('reasoning_tokens',0)
        return turn
    def build(self,**kw):
        body=super().build(**kw)
        body['max_completion_tokens']=body.pop('max_tokens')
        body.pop('chat_template_kwargs',None)
        body['parallel_tool_calls']=False
        messages=[]
        for msg in body['messages']:
            msg.pop('reasoning_content',None)
            if msg.get('role')=='tool' and isinstance(msg.get('content'),list):
                parts=msg['content'];images=[x for x in parts if x.get('type')=='image_url']
                msg['content']='\n'.join(x.get('text','') for x in parts if x.get('type')=='text') or '(image result)'
                messages.append(msg)
                if images:messages.append({'role':'user','content':[{'type':'text','text':'Images returned by tool '+str(msg.get('tool_call_id'))}]+images})
            else:messages.append(msg)
        body['messages']=messages
        if EFFORT in ('off','none',None):body.pop('reasoning_effort',None)
        return body

def build_llm(profile,runtime=None,*,environ=None):
    env=os.environ if environ is None else environ
    if profile.model.provider!='openai-chat':
        raise ValueError('This release validates openai-chat only; other native providers need their own budget/transport tests')
    key=env.get('OPENAI_API_KEY')
    if not key:raise RuntimeError('Set OPENAI_API_KEY locally; do not put keys in config JSON')
    from amp.agents.credentials import register_secret
    register_secret(key)
    client=OpenAIAPIClient(profile.model.model_id,base_url=profile.resolved_endpoint,
        thinking=profile.reasoning or 'off',efforts={x:x for x in ('off','none','low','medium','high','xhigh')},
        api_key=key,native_history=True,context_tokens=profile.model.context_tokens,
        max_tokens=CONFIG.get('max_output_tokens',8192),read_timeout_s=150,max_attempts=8,
        transient_attempts=8,backoff_s=15,backoff_cap_s=300)
    client.model_config={'transport':'direct_api','model':profile.model.model_id,'reasoning':profile.reasoning,'cache':'provider-managed exact-prefix cache; no guaranteed hit','context_policy':'amp_headroom_v2'}
    client.log_dir=globals().get("LOG_DIR")
    return client

def main():
    p=argparse.ArgumentParser();p.add_argument('episode',type=Path);a=p.parse_args()
    global LOG_DIR
    LOG_DIR=a.episode/'transport'
    import amp.agents.run as runner
    import amp.agents.loop as loop
    from context_headroom import HeadroomContext
    loop.ContextWindow=HeadroomContext;runner.build_llm=build_llm
    return runner.main([str(a.episode)])
if __name__=='__main__':raise SystemExit(main())
