"""Run a selected test case or sequential batch; never overwrite an existing attempt."""
import argparse,fcntl,json,os,subprocess,sys,time,hashlib
from pathlib import Path
P=Path(__file__).resolve().parent;R=P.parents[1]
def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--config',type=Path,default=P/'configs/label-memory-login.json');p.add_argument('--task');p.add_argument('--episodes',default='all');p.add_argument('--max-calls',type=int);p.add_argument('--output',type=Path,required=True);p.add_argument('--allow-unvalidated-task',action='store_true');a=p.parse_args()
    cfg=json.loads(a.config.read_text())
    allowed={'task','model','effort','max_calls','wall_seconds','max_steps','context_tokens','max_output_tokens','transport','provider','endpoint','context_policy','allow_unvalidated_task','max_cost_usd','description_file'}
    if set(cfg)-allowed:raise ValueError('Unknown config fields (never store credentials in config): '+str(set(cfg)-allowed))
    if a.task:cfg['task']=a.task
    if a.max_calls is not None:cfg['max_calls']=a.max_calls
    if cfg['max_calls']<1:raise ValueError('max_calls must be positive')
    if cfg['transport'] not in ('api','codex-login'):raise ValueError('Unknown transport')
    if cfg['transport']=='api' and cfg.get('provider','openai-chat')!='openai-chat':raise ValueError('Only openai-chat API transport is validated by this release')
    if cfg.get('description_file'):
        source=Path(cfg['description_file']).resolve()
        cfg['description_file']=str(source)
        cfg['description_sha256']=hashlib.sha256(source.read_bytes()).hexdigest()
    if cfg['task']!='label_memory' and not a.allow_unvalidated_task:raise ValueError('Only label_memory has campaign-parity validation. Review rules/preflight, then explicitly use --allow-unvalidated-task for other tasks.')
    manifest=json.loads((R/'splits/horizonlogic_20261203/single_arm_initial_states/manifest.json').read_text());selected=sorted(r['episode_index'] for r in manifest['episodes'] if r['task']==cfg['task'])
    if not selected:raise ValueError('Task has no published single-arm test states')
    episodes=selected if a.episodes=='all' else [int(x) for x in a.episodes.split(',')]
    if len(set(episodes))!=len(episodes) or any(ep not in selected for ep in episodes):raise ValueError('Episode selection must be unique published test indices')
    for line in (P/'SHA256SUMS').read_text().splitlines():
        digest,name=line.split('  ',1)
        if hashlib.sha256((P/name).read_bytes()).hexdigest()!=digest:raise ValueError('Package source changed: '+name)
    sim=os.environ.get('HORIZON_SIM_PYTHON');assert sim,'Set HORIZON_SIM_PYTHON to the Python 3.14 simulator environment'
    out=a.output.resolve();out.mkdir(parents=True,exist_ok=True)
    with (out/'campaign.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        frozen=out/'config.json'
        if frozen.exists() and json.loads(frozen.read_text())!=cfg:raise ValueError('Use a new output directory for a changed config')
        if cfg.get('description_file'):
            (out/'public_description.json').write_bytes(Path(cfg['description_file']).read_bytes())
        frozen.write_text(json.dumps(cfg,indent=2)+'\n')
        results=[]
        env={**os.environ,'HORIZON_RUN_CONFIG':str(frozen),'HORIZON_REPOSITORY':str(R),'AMP_TASK':cfg['task'],'MUJOCO_GL':os.environ.get('MUJOCO_GL','egl'),'PYNPUT_BACKEND':'dummy','OPENBLAS_NUM_THREADS':'1','PYTHONDONTWRITEBYTECODE':'1'}
        for ep in episodes:
            run=out/f"{cfg['task']}_episode_{ep:03d}";env['AMP_EVAL_EPISODE']=str(ep)
            if (run/'validated_result.json').exists():results.append(json.loads((run/'validated_result.json').read_text()));continue
            if run.exists():raise RuntimeError('Incomplete attempt preserved: '+str(run)+'. Investigate; use a new explicitly labelled output for any authorized infrastructure retry.')
            (out/'status.json').write_text(json.dumps(dict(stage='running',episode=ep,completed=len(results),total=len(episodes),updated=time.time()))+'\n')
            subprocess.run([sys.executable,str(P/'runner/run_one.py'),str(run)],env=env,check=True)
            subprocess.run([sim,str(P/'runner/verify_run.py'),str(run)],env=env,check=True)
            results.append(json.loads((run/'validated_result.json').read_text()));(out/'results.json').write_text(json.dumps(results,indent=2)+'\n')
        (out/'status.json').write_text(json.dumps(dict(stage='finished',completed=len(results),successes=sum(r['task_success'] for r in results),updated=time.time()))+'\n')
if __name__=='__main__':main()
