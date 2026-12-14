"""One fresh episode. Evaluator services stay outside the isolated policy kernel."""
import argparse,json,os,secrets,signal,socket,subprocess,sys,tempfile,time,shutil,urllib.request
from pathlib import Path
from run_policy import CONFIG,MODEL,EFFORT,MAX_CALLS,WALL_SECONDS,MAX_STEPS,TASK,EPISODE,PACKAGE
from amp.contracts.server import ServerConfig
from amp.contracts.gateway import GatewayConfig
from amp.contracts.model import ModelSpec,AgentProfile
from amp.contracts.eval import AgentRunConfig,EvalProtocol
from amp.eval.gateway_client import GatewayClient
from amp.trace import EpisodeTrace,env_for_child
p=argparse.ArgumentParser();p.add_argument('output',type=Path);a=p.parse_args();out=a.output.resolve();out.mkdir(parents=True,exist_ok=False)
scratch=Path(tempfile.mkdtemp(prefix='horizon-amp-',dir=os.environ.get('HORIZON_SCRATCH')));scratch.chmod(0o700)
ep=scratch/'episode';ep.mkdir();children=[];logs=[];claim=None;client=None;began=time.monotonic();state={};failure=None
signal.signal(signal.SIGTERM,lambda *_:(_ for _ in ()).throw(KeyboardInterrupt()))
def status(stage,**kw):
    state.update(stage=stage,updated=time.time(),**kw);tmp=out/'status.tmp';tmp.write_text(json.dumps(state,indent=2)+'\n');tmp.replace(out/'status.json')
def port():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]
def spawn(name,cmd,extra=None):
    f=(out/(name+'.log')).open('w');logs.append(f)
    env={**os.environ,**(extra or {})}
    if name in ('server','gateway','sim'):
        for k in ('OPENAI_API_KEY','GEMINI_API_KEY','ANTHROPIC_API_KEY','CODEX_API_KEY'):env.pop(k,None)
    proc=subprocess.Popen(cmd,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,env=env,start_new_session=True);children.append((name,proc));return proc
def mirror():
 # Move any previously mirrored failed request into the same retry archive.
 # copytree alone retains stale root records and would invalidate recovered trials.
 for retry in (ep/'transport/retry_attempts').glob('*'):
  stale=out/'episode/transport'/retry.name
  archived=out/'episode/transport/retry_attempts'/retry.name
  if stale.exists():
   archived.parent.mkdir(parents=True,exist_ok=True)
   if not archived.exists():stale.rename(archived)
   else:shutil.rmtree(stale)
 shutil.copytree(ep,out/'episode',dirs_exist_ok=True,ignore=shutil.ignore_patterns('*.sock','*.tmp','episode.json','sandbox_episode.json','private_sessions'))
def alive():
    for name,proc in children:
        if name!='agent' and proc.poll() is not None:raise RuntimeError(name+' exited '+str(proc.returncode))
try:
    sp,gp=port(),port();su=f'http://127.0.0.1:{sp}';gu=f'http://127.0.0.1:{gp}';key=secrets.token_urlsafe(32)
    k=scratch/'operator-key';k.write_text(key);k.chmod(0o600)
    sc=ServerConfig(port=sp,state_dir=str(scratch/'server'),harness='amp1_basic',results_dir=str(out/'results'),embodiments=('horizonlogic_panda',),depth_stride=2,episode_timeout_s=WALL_SECONDS)
    gc=GatewayConfig(port=gp,state_dir=str(scratch/'gateway'),key_file=str(k),slots={'panda':su})
    (scratch/'server.json').write_text(sc.to_json());(scratch/'gateway.json').write_text(gc.to_json())
    spawn('server',[sys.executable,'-m','amp.robot_server','--config',str(scratch/'server.json')])
    spawn('gateway',[sys.executable,'-m','amp.gateway','--config',str(scratch/'gateway.json'),'--episode-timeout-s',str(WALL_SECONDS)])
    time.sleep(2);alive()
    spawn('sim',[os.environ['HORIZON_SIM_PYTHON'],str(PACKAGE/'runner/task_adapter.py'),'--server',su,'--output',str(out/'sim-results')],{'AMP_VALIDATION_OUTPUT':str(out)})
    status('loading');client=GatewayClient(gu,lambda:key,timeout_s=30)
    deadline=time.monotonic()+180
    while time.monotonic()<deadline:
        alive()
        try:
            tasks=json.load(urllib.request.urlopen(su+'/api/tasks',timeout=3))
            if TASK in json.dumps(tasks):break
        except OSError:pass
        time.sleep(1)
    else:raise RuntimeError('Simulator catalog unavailable')
    code,claim=client.claim(agent=MODEL+'/'+str(EFFORT),harness='amp1_basic',task=TASK,episode=EPISODE,slot='panda',run_id=out.name,task_set='horizonlogic_20261203')
    assert code==200,(code,claim)
    info={k:claim[k] for k in ('token','base','episode_id')};info.update(gateway=gu,instruction=claim['instruction'])
    (ep/'episode.json').write_text(json.dumps(info));(ep/'episode.json').chmod(0o600)
    spec=ModelSpec(key=MODEL,provider=CONFIG.get('provider','openai-chat'),model_id=MODEL,endpoint=CONFIG.get('endpoint',''),reasoning_kind='none' if EFFORT is None else 'effort',reasoning_levels=() if EFFORT is None else (EFFORT,),default_reasoning=EFFORT,context_tokens=CONFIG.get('context_tokens',200000))
    profile=AgentProfile(model=spec,reasoning=EFFORT,max_turns=MAX_CALLS,wall_s=WALL_SECONDS,max_tokens=CONFIG.get('max_output_tokens',8192),max_cost_usd=CONFIG.get('max_cost_usd',200))
    AgentRunConfig(agent=profile,harness='amp1_basic',kernel_python=sys.executable,protocol=EvalProtocol(zero_shot=True,sandbox='bwrap',episode_timeout_s=WALL_SECONDS)).write(ep)
    protocol=dict(config=CONFIG,task=TASK,episode=EPISODE,max_calls=MAX_CALLS,max_steps=MAX_STEPS,wall_seconds=WALL_SECONDS,instruction=claim['instruction'],fresh_agent=True,demonstration_access=False,source_manifest=(PACKAGE/'SHA256SUMS').read_text(),context_policy='amp_headroom_v2',transport=CONFIG['transport'])
    (out/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    trace=EpisodeTrace.open(ep,claim['episode_id'])
    script='astra_session.py' if CONFIG['transport']=='codex-login' else 'api_agent.py'
    agent=spawn('agent',[sys.executable,str(PACKAGE/'runner'/script),str(ep)],env_for_child(trace));deadline=time.monotonic()+WALL_SECONDS
    while agent.poll() is None:
        alive();status('agent_running',episode=EPISODE,elapsed_seconds=time.monotonic()-began)
        mirror()
        if time.monotonic()>=deadline:os.killpg(agent.pid,signal.SIGTERM);break
        time.sleep(5)
    try:agent.wait(timeout=10)
    except subprocess.TimeoutExpired:os.killpg(agent.pid,signal.SIGKILL);agent.wait()
    state['agent_returncode']=agent.returncode
    if agent.returncode:raise RuntimeError('Agent exited abnormally; inspect agent.log, preserve this attempt')
    status('agent_finished')
except BaseException as exc:
    failure=type(exc).__name__+': '+str(exc);status('infrastructure_error',error=failure)
finally:
    if client and claim and claim.get('token'):
        try:client.release(claim['token'])
        except Exception:pass
    for name,proc in reversed(children):
        if proc.poll() is None:
            os.killpg(proc.pid,signal.SIGTERM)
            try:proc.wait(timeout=30)
            except subprocess.TimeoutExpired:os.killpg(proc.pid,signal.SIGKILL);proc.wait()
    for f in logs:f.close()
    mirror()
    if (scratch/'server/episodes').exists():shutil.copytree(scratch/'server/episodes',out/'server_trace')
    state['elapsed_seconds']=time.monotonic()-began
    # Scratch is private and excluded from publication; preserve for local debugging only.
    status(state.get('stage','infrastructure_error'))
if failure:raise SystemExit(1)
