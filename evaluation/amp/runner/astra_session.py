"""Development-only AMP transport: isolated account session, append or rebuild.
No frozen evaluation files are modified. AMP remains the owner of retained history.
"""
from pathlib import Path
import base64, copy, hashlib, json, os, subprocess, sys, time, uuid
from codex_provider import isolated_command
from amp.agents.llm.base import Turn, Observer, LLMError, Aborted
from usage_accounting import prompt_tokens
from run_policy import MODEL, EFFORT, MAX_CALLS, WALL_SECONDS
from image_transport import ImageEncoder, tool_names
from transport_recovery import RecoveryMixin, capacity_backoff

def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',', ':'))

def history_matches(previous, current):
    return len(current) >= len(previous) and current[:len(previous)] == previous

def delta_usage(raw, previous):
    keys=('input_tokens','cached_input_tokens','cache_write_input_tokens','output_tokens','reasoning_output_tokens')
    result={k:raw.get(k,0)-previous.get(k,0) for k in keys}
    if any(not isinstance(v,int) or v<0 for v in result.values()):
        raise LLMError('Session usage counters decreased; refusing inaccurate accounting')
    if result['cached_input_tokens']+result['cache_write_input_tokens']>result['input_tokens']:
        raise LLMError('Invalid input usage breakdown')
    return result

class AstraClient(RecoveryMixin):
    provider='codex-login';model=MODEL;thinking=EFFORT
    context_tokens=200000;context_window=200000;max_tokens=None
    prompt_tokens=staticmethod(prompt_tokens)
    def __init__(self, log_dir, max_calls=MAX_CALLS, wall_s=WALL_SECONDS):
        self.log_dir=Path(log_dir);self.log_dir.mkdir(parents=True,exist_ok=True)
        self.observer=Observer();self.deadline=None;self.should_abort=None
        self.calls=0;self.max_calls=max_calls;self.end_time=time.monotonic()+wall_s
        self.known_images={}
        self.segment=0;self.session=None;self.previous=[];self.previous_usage={};self.fixed=None
        self.model_config={'transport':'isolated codex exec resume; rebuild on AMP trim','model':self.model,'reasoning':self.thinking,'context_trim_target':self.context_tokens,'image_keep_target':12,'image_dedup':'exact_bytes_session_local','pricing':'not an API invoice','schema_tool_bridge':True}
    def _create_once(self, *, system, messages, tools):
        if self.calls>=self.max_calls or time.monotonic()>=self.end_time:raise Aborted('Development transport call/wall cap reached')
        self.calls+=1;started=time.monotonic();rid=uuid.uuid4().hex
        folder=self.log_dir/rid;folder.mkdir();inputs=folder/'input';inputs.mkdir()
        self.request_folder=folder
        fixed=canonical({'system':system,'tools':tools})
        reason=('initial' if self.session is None else 'instructions_or_tools_changed' if fixed!=self.fixed else 'history_changed_or_trimmed' if not history_matches(self.previous,messages) else None)
        if reason:
            self.segment+=1;self.session=None;self.previous_usage={};self.known_images={}
            self.store=self.log_dir/'private_sessions'/f'segment_{self.segment:03d}'
            self.store.mkdir(parents=True,mode=0o700,exist_ok=False)
            selected=messages
        else:selected=messages[len(self.previous):]
        if not selected:raise LLMError('No new AMP messages to send')
        self.observer.request({'system':system,'messages':messages,'tools':tools},json.dumps({'system':system,'messages':messages,'tools':tools}).encode(),1)
        encoder=ImageEncoder(inputs,self.known_images,rid,tool_names(messages))
        encoded=encoder.encode(selected)
        images=encoder.images;image_hashes=encoder.hashes
        instructions='\n\n'.join(x.get('text','') for x in system)
        instructions+='\nTransport: You are the model inside AMP1. Select one next AMP tool using the JSON schema. The host executes it; Python state persists. Never simulate tool results. message is optional brief visible text. arguments_json is a JSON object encoded as a string. Tool results identify your earlier tool call using a host-assigned ID. Images are numbered within each new user message. same_image_reference means byte-identical to the named earlier attachment in this session; it is not a changed observation. view_image can explicitly reattach saved images.\n'+canonical(tools)
        (inputs/'instructions.txt').write_text(instructions)
        schema={'type':'object','properties':{'tool_name':{'type':'string','enum':[t['name'] for t in tools]},'arguments_json':{'type':'string'},'message':{'type':'string'}},'required':['tool_name','arguments_json','message'],'additionalProperties':False}
        (inputs/'schema.json').write_text(json.dumps(schema))
        prompt=('Current retained AMP conversation; this is a fresh transport session.\n' if reason else 'New AMP tool results/messages only; continue the same episode.\n')+canonical(encoded)
        (folder/'request_metadata.json').write_text(json.dumps({'segment':self.segment,'reset_reason':reason,'retained_message_count':len(messages),'submitted_message_count':len(selected),'image_sha256':image_hashes,'image_references':encoder.references,'expected_prefix_sha256':hashlib.sha256(canonical(self.previous).encode()).hexdigest(),'retained_history_sha256':hashlib.sha256(canonical(messages).encode()).hexdigest()},indent=2))
        cmd=isolated_command(inputs,[],self.thinking);i=cmd.index('--dir');assert cmd[i+1]==str(Path.home()/'.codex')
        cmd[i:i+2]=['--bind',str(self.store),str(Path.home()/'.codex')];cmd.remove('--ephemeral');cmd.pop()
        if self.session:cmd+=['resume',self.session]
        cmd+=['--output-schema','/input/schema.json']
        for name in images:cmd+=['--image','/input/'+name]
        cmd+=['-']
        env={k:v for k,v in os.environ.items() if k not in ('OPENAI_API_KEY','CODEX_API_KEY')}
        interrupted=None
        retryable_abort=False
        with (folder/'events.jsonl').open('w') as out,(folder/'stderr.log').open('w') as err:
            proc=subprocess.Popen(cmd,stdin=subprocess.PIPE,stdout=out,stderr=err,text=True,env=env)
            try:
                proc.stdin.write(prompt);proc.stdin.close()
                while proc.poll() is None:
                    why=self.should_abort() if self.should_abort else None
                    if why or time.monotonic()>min(self.end_time,self.deadline or float('inf')):
                        raise Aborted(str(why or 'Episode wall deadline'))
                    if capacity_backoff(folder):
                        retryable_abort=True
                        raise LLMError('Provider capacity wait; defer request without executing a tool')
                    if time.monotonic()>started+150:
                        retryable_abort=True
                        raise LLMError('Transport request timeout before a completed response',timeout=True)
                    time.sleep(.25)
            except LLMError as exc:
                interrupted=exc
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    try:proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:proc.kill();proc.wait()
        events=[]
        for line in (folder/'events.jsonl').read_text().splitlines():
            try:events.append(json.loads(line))
            except ValueError:pass
        raw=next((e['usage'] for e in reversed(events) if e.get('type')=='turn.completed'),{})
        thread=next((e.get('thread_id') for e in events if e.get('type')=='thread.started'),None)
        texts=[e['item']['text'] for e in events if e.get('type')=='item.completed' and e.get('item',{}).get('type')=='agent_message']
        allowed_notice='Code Mode is unavailable because code-mode host is disabled. Code mode will fail closed; enable `features.code_mode_host` and install `codex-code-mode-host`.'
        unexpected=[e.get('item',{}).get('type') for e in events if e.get('type')=='item.completed' and e.get('item',{}).get('type') not in ('agent_message','reasoning') and not(e.get('item',{}).get('type')=='error' and e['item'].get('message')==allowed_notice)]
        valid=not proc.returncode and bool(raw) and bool(texts) and not unexpected and bool(thread) and (self.session is None or self.session==thread)
        usage=delta_usage(raw,self.previous_usage) if raw else {}
        record=dict(model=self.model,reasoning=self.thinking,elapsed_s=time.monotonic()-started,returncode=proc.returncode,usage=usage,raw_cumulative_usage=raw,images=len(images),image_references=len(encoder.references),segment=self.segment,reset_reason=reason,transport_valid=valid,unexpected_tool_items=unexpected,submitted_bytes=len(prompt.encode()),interrupted=str(interrupted) if interrupted else None,retryable_abort=retryable_abort)
        (folder/'record.json').write_text(json.dumps(record,indent=2)+'\n')
        if interrupted:raise interrupted
        if not valid:raise LLMError('Account session transport failure: '+str(folder))
        from envelope_recovery import decode
        choice,tool_name,args,message,envelope_error=decode(texts[-1],tools)
        record.update(envelope_valid=envelope_error is None,envelope_error=envelope_error,model_decision_counted=True)
        (folder/'record.json').write_text(json.dumps(record,indent=2)+'\n')
        content=[]
        if message:content.append({'type':'text','text':message})
        content.append({'type':'tool_use','id':'call_'+rid[:16],'name':tool_name,'input':args})
        self.previous=copy.deepcopy(messages)+[{'role':'assistant','content':copy.deepcopy(content)}]
        self.session=thread;self.previous_usage=raw;self.fixed=fixed
        u={'input_tokens':usage['input_tokens']-usage['cached_input_tokens']-usage['cache_write_input_tokens'],'cache_read_input_tokens':usage['cached_input_tokens'],'cache_creation_input_tokens':usage['cache_write_input_tokens'],'output_tokens':usage['output_tokens'],'output_tokens_details':{'thinking_tokens':usage['reasoning_output_tokens']}}
        return Turn(content=content,stop_reason='tool_use',usage=u,cost_usd=None,request_id=rid,latency_s=time.monotonic()-started,attempts=1,ratelimit={},cost_source='unavailable_codex_login',raw=json.dumps(choice).encode())

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('episode',type=Path);a=p.parse_args()
    import amp.agents.run as runner
    import amp.agents.loop as loop
    from envelope_recovery import install
    install(loop)
    from context_headroom import HeadroomContext
    loop.ContextWindow=HeadroomContext
    original=loop.converter
    loop.converter=lambda provider:original('anthropic' if provider=='codex-login' else provider)
    def build_llm(profile, runtime=None, environ=None):
        if profile.reasoning != EFFORT or profile.model.model_id != MODEL:
            raise ValueError('Run profile disagrees with current model/medium policy')
        return AstraClient(a.episode/'transport')
    runner.build_llm=build_llm
    raise SystemExit(runner.main([str(a.episode)]))
if __name__=='__main__':main()
