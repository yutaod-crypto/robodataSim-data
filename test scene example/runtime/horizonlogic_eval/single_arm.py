"""List, validate, and run the twenty single-arm tasks with a user-supplied policy."""
import argparse
import gzip
import hashlib
import importlib
import json
from pathlib import Path
import time
import traceback
import signal
from contextlib import contextmanager
import numpy as np
from .heldout import HeldoutScene, REPOSITORY, api_modules, json_value
from .scene import CAMERAS


def save(path,data):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(json_value(data),indent=2)+'\n');tmp.replace(path)


def semantic(env):
    if callable(getattr(env,'context',None)):return json_value(env.context())
    if hasattr(env,'export_episode_context'):return json_value(env.export_episode_context())
    if hasattr(env,'export_context'):return json_value(env.export_context())
    if hasattr(env,'history') and hasattr(env.history,'export'):return json_value(env.history.export())
    return None


def diagnostics(env):
    for name in ['evaluator_status','status','packing_status','installation_status']:
        method=getattr(env,name,None)
        if callable(method):return json_value(method())
    return {'success':bool(env._check_success())}


def records(root,task=None,episode=None,limit=None):
    all_records=api_modules(root).manifest(root)['episodes'];selected=[];counts={}
    for r in all_records:
        if task and r['task']!=task:continue
        if episode is not None and r['episode_index']!=episode:continue
        counts[r['task']]=counts.get(r['task'],0)+1
        if limit is None or counts[r['task']]<=limit:selected.append(r)
    if not selected:raise ValueError('No matching published test start')
    return selected


def validate(args):
    rows=[];rendered=set()
    for r in records(args.root,args.task,args.episode,args.limit_per_task):
        row=dict(task=r['task'],episode_index=r['episode_index']);e=None
        try:
            render=bool(args.render_dir and r['task'] not in rendered)
            e=HeldoutScene(r['task'],r['episode_index'],root=args.root,render=render,max_steps=3)
            obs=e.observation();initial=e.env.sim.get_state().flatten().copy();context=semantic(e.env)
            assert not e.info('reset')['success'],'Initial state already successful'
            assert obs['observation.state'].shape==(9,) and np.isfinite(obs['observation.state']).all()
            assert set(obs)=={'task','observation.state','observation.velocity'}|({'observation.images.'+c for c in CAMERAS} if render else set())
            if render:
                from PIL import Image
                folder=Path(args.render_dir)/r['task'];folder.mkdir(parents=True,exist_ok=True)
                for c in CAMERAS:
                    rgb=obs['observation.images.'+c];assert rgb.shape==(3,360,480) and np.isfinite(rgb).all() and rgb.std()>0
                    Image.fromarray(np.rint(rgb.transpose(1,2,0)*255).astype(np.uint8)).save(folder/(c+'.png'))
                rendered.add(r['task'])
            action=np.r_[np.zeros(6),-1.] if e.config['action_dimension']==7 else np.r_[obs['observation.state'][:7].astype(float),-1.]
            try:e.step(np.full(len(action),np.nan))
            except ValueError:pass
            else:raise AssertionError('Invalid action accepted')
            np.testing.assert_array_equal(initial,e.env.sim.get_state().flatten())
            for _ in range(3):_,_,term,trunc,info=e.step(action)
            assert not term and trunc and info['termination_reason']=='step_budget'
            final=e.env.sim.get_state().flatten().copy();final_context=semantic(e.env);score=diagnostics(e.env)
            try:e.step(action)
            except RuntimeError:pass
            else:raise AssertionError('Step limit not enforced')
            e.reset();np.testing.assert_array_equal(e.env.sim.get_state().flatten(),initial)
            assert semantic(e.env)==context,'Semantic reset mismatch'
            for _ in range(3):e.step(action)
            np.testing.assert_array_equal(e.env.sim.get_state().flatten(),final)
            assert semantic(e.env)==final_context and diagnostics(e.env)==score,'Semantic replay mismatch'
            row.update(passed=True,physics_reset_exact=True,semantic_reset_exact=True,native_actions=3,
                       action_replay_exact=True,scoring_replay_exact=True,step_budget_enforced=True,
                       invalid_action_rejected=True,cameras_rendered=render,action_dimension=len(action),
                       scoring_profile=e.profile,visual_profile=e.visual_profile)
        except Exception:row.update(passed=False,error=traceback.format_exc())
        finally:
            if e:e.close()
        rows.append(row);save(args.output,dict(scope='Runtime/reset/controller/context/scorer integration only; not policy performance or task solvability',passed=all(x['passed'] for x in rows),checks=len(rows),rows=rows))
        print(r['task'],r['episode_index'],'PASS' if row['passed'] else row['error'],flush=True)
    return all(r['passed'] for r in rows)


class PolicyFailure(Exception):pass
class PolicyTimeout(Exception):pass

@contextmanager
def inference_deadline(seconds):
    def expired(signum,frame):raise PolicyTimeout('Policy inference exceeded episode wall budget')
    previous=signal.signal(signal.SIGALRM,expired)
    signal.setitimer(signal.ITIMER_REAL,max(.000001,seconds))
    try:yield
    finally:
        signal.setitimer(signal.ITIMER_REAL,0);signal.signal(signal.SIGALRM,previous)


def evaluate(args):
    destination=Path(args.output);destination.mkdir(parents=True,exist_ok=False)
    module,function=args.policy.split(':');factory=getattr(importlib.import_module(module),function)
    summary=[]
    for r in records(args.root,args.task,args.episode):
        folder=destination/r['task']/f"episode_{r['episode_index']:03d}";folder.mkdir(parents=True)
        env=None;policy=None;writers={};started=time.monotonic();result={'task':r['task'],'episode_index':r['episode_index'],'outcome':'incomplete'}
        try:
            policy=factory()  # Fresh state per start. This factory never receives the task metadata.
            env=HeldoutScene(r['task'],r['episode_index'],root=args.root,visual_profile=args.visual_profile)
            observation=env.observation();setup_s=time.monotonic()-started
            save(folder/'protocol.json',dict(record=r,config=env.config,scoring_profile=env.profile,scoring_protocol=env.defaults['protocol'],instruction=env.instruction,runtime_manifest_sha256=hashlib.sha256((Path(__file__).resolve().parents[2]/'manifest.json').read_bytes()).hexdigest(),visual_profile=env.visual_profile,policy=args.policy,setup_seconds=setup_s))
            import cv2
            for camera in CAMERAS:
                writer=cv2.VideoWriter(str(folder/(camera+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),20,(480,360))
                if not writer.isOpened():raise RuntimeError('Video encoder unavailable')
                writers[camera]=writer
            with gzip.open(folder/'trajectory.jsonl.gz','wt') as journal:
                def boundary(action=None):
                    journal.write(json.dumps(json_value(dict(step=env.steps,action=action,state=env.env.sim.get_state().flatten(),context=semantic(env.env))))+'\n');journal.flush()
                    for c,w in writers.items():
                        rgb=np.rint(observation['observation.images.'+c].transpose(1,2,0)*255).astype(np.uint8)
                        w.write(cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR))
                boundary();env.start()
                while True:
                    try:
                        with inference_deadline(env.max_wall_seconds-(time.monotonic()-env.started)):
                            action=np.asarray(policy(observation),dtype=float)
                        if action.shape!=(env.config['action_dimension'],) or not np.isfinite(action).all():raise ValueError('Invalid native action')
                    except PolicyTimeout:raise
                    except Exception as exc:raise PolicyFailure(str(exc)) from exc
                    before=env.steps
                    observation,reward,terminated,truncated,info=env.step(action)
                    if env.steps>before:boundary(action.tolist())
                    if terminated or truncated:break
                result.update(outcome='success' if info['success'] else 'failure',**info,conditions=diagnostics(env.env),execution_seconds=time.monotonic()-env.started)
        except (PolicyTimeout,PolicyFailure) as exc:
            result.update(outcome='failure',success=False,termination_reason='wall_timeout' if isinstance(exc,PolicyTimeout) else 'policy_error',error=str(exc),steps=env.steps,conditions=diagnostics(env.env))
        except Exception:result.update(outcome='infrastructure_error',error=traceback.format_exc())
        finally:
            cleanup_errors=[]
            for close in [w.release for w in writers.values()]+([env.close] if env else [])+([policy.close] if policy and callable(getattr(policy,'close',None)) else []):
                try:close()
                except Exception as exc:cleanup_errors.append(str(exc))
            if cleanup_errors:result.update(outcome='infrastructure_error',cleanup_errors=cleanup_errors)
        save(folder/'result.json',result);summary.append(result);save(destination/'results.json',summary)
        print(r['task'],r['episode_index'],result['outcome'],flush=True)
        if result['outcome']=='infrastructure_error':break  # Preserve evidence; no automatic trial retry.
    return all(r['outcome']!='infrastructure_error' for r in summary)


def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('command',choices=['list','validate','evaluate'])
    p.add_argument('--root',type=Path,default=REPOSITORY);p.add_argument('--task');p.add_argument('--episode',type=int)
    p.add_argument('--limit-per-task',type=int);p.add_argument('--output',type=Path);p.add_argument('--render-dir',type=Path)
    p.add_argument('--policy',help='importable module:factory, returning policy(observation) -> one native action')
    p.add_argument('--visual-profile',choices=['original','enhanced-light-material-v1'],default='enhanced-light-material-v1');a=p.parse_args()
    if a.command=='list':
        for r in records(a.root,a.task,a.episode):print(r['task'],r['episode_index'])
        return 0
    if not a.output:p.error('--output is required')
    if a.command=='validate':return 0 if validate(a) else 1
    if not a.policy:p.error('--policy is required')
    return 0 if evaluate(a) else 1

if __name__=='__main__':raise SystemExit(main())
