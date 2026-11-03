"""Portable vacuum playback and independent action replay from an HDF5 package."""
import argparse
import json
from pathlib import Path
import h5py
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parent

def state(d):return np.r_[d.time,d.qpos,d.qvel,d.act]

def put(m,d,s):
    d.time=s[0];d.qpos[:]=s[1:1+m.nq];d.qvel[:]=s[1+m.nq:1+m.nq+m.nv]
    if m.na:d.act[:]=s[1+m.nq+m.nv:]
    mujoco.mj_forward(m,d)

def check(root,entry,action=False,render=False):
    m=mujoco.MjModel.from_xml_path(str(root/entry['scene']));d=mujoco.MjData(m)
    with h5py.File(root/entry['dataset'],'r') as h:
        g=h['data'][entry['demo_id']];states=g['states'][:];actions=g['actions'][:]
        if action:mujoco.mj_setState(m,d,g['physics_initial'][:],int(g.attrs['physics_state_spec']))
    maximum=np.zeros(3)
    for k,s in enumerate(states):
        if action:
            err=abs(state(d)-s);maximum=np.maximum(maximum,[err[0],err[1:1+m.nq].max(),err[1+m.nq:].max(initial=0)])
            if k<len(actions):d.ctrl[:]=actions[k];mujoco.mj_step(m,d,nstep=50)
        else:
            put(m,d,s)
            if not np.isfinite(d.xpos).all():raise RuntimeError('Nonfinite saved-state playback')
    render_info=None
    if render:
        put(m,d,states[len(states)//2]);renderer=mujoco.Renderer(m,height=360,width=480);option=mujoco.MjvOption();option.geomgroup[0]=0
        renderer.update_scene(d,camera='overview_five',scene_option=option);frame=renderer.render();renderer.close()
        render_info=dict(shape=list(frame.shape),pixel_std=float(frame.std()),pass_all=bool(frame.std()>2))
    passed=bool(maximum[0]<1e-8 and maximum[1]<1e-6 and maximum[2]<1e-4) and (render_info is None or render_info['pass_all'])
    return dict(demo_id=entry['demo_id'],pass_all=passed,action_replay=action,maximum_error_time_qpos_qvel_act=maximum.tolist(),frames=len(actions),render=render_info)

def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=ROOT);p.add_argument('--list',action='store_true');p.add_argument('--demo')
    p.add_argument('--check',action='store_true');p.add_argument('--action-replay',action='store_true');p.add_argument('--render-check',action='store_true');a=p.parse_args()
    manifest=json.loads((a.root/'manifest.json').read_text());entries=manifest['episodes']
    if a.list:
        for e in entries:print(e['demo_id'],e['duration_s'],e['video'])
        return
    if a.demo:entries=[entries[int(a.demo)-1]] if a.demo.isdigit() else [e for e in entries if e['demo_id']==a.demo]
    if not entries:raise ValueError('Unknown demo')
    if a.check or a.action_replay or a.render_check:
        results=[check(a.root,e,a.action_replay,a.render_check) for e in entries];print(json.dumps(results,indent=2))
        if not all(r['pass_all'] for r in results):raise SystemExit(2)
        return
    import time
    import mujoco.viewer
    e=entries[0];m=mujoco.MjModel.from_xml_path(str(a.root/e['scene']));d=mujoco.MjData(m)
    with h5py.File(a.root/e['dataset'],'r') as h:states=h['data'][e['demo_id']]['states'][:]
    with mujoco.viewer.launch_passive(m,d) as viewer:
        viewer.opt.geomgroup[0]=0
        for s in states:
            if not viewer.is_running():break
            t=time.monotonic();put(m,d,s);viewer.sync();time.sleep(max(0,.05-(time.monotonic()-t)))

if __name__=='__main__':main()
