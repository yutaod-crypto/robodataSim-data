"""Standalone saved-state playback and direct-actuator replay where applicable."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import time
import h5py
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT))

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def load(entry):
    m=mujoco.MjModel.from_xml_path(str(ROOT/entry['scene']))
    with h5py.File(ROOT/'data/successes.hdf5','r') as f:
        g=f['data'][entry['demo_id']]
        z={k:g[k][:] for k in ('states','actions','eq_active','eq_data','scale_display') if k in g}
    return m,mujoco.MjData(m),z

def restore(m,d,z,k,kinematic=False):
    s=z['states'][k];d.time=s[0];d.qpos[:]=s[1:1+m.nq];d.qvel[:]=s[1+m.nq:1+m.nq+m.nv]
    if m.na:d.act[:]=s[-m.na:]
    if 'eq_active' in z:
        j=min(k,len(z['eq_active'])-1);d.eq_active[:]=z['eq_active'][j];m.eq_data[:]=z['eq_data'][j]
    if kinematic:mujoco.mj_kinematics(m,d);mujoco.mj_camlight(m,d)
    else:mujoco.mj_forward(m,d)
    if 'scale_display' in z:
        from portion_scale_visual import apply
        apply(m,*z['scale_display'][min(k,len(z['scale_display'])-1)])

def check(entries,checksums=True):
    if checksums:
        inventory=json.loads((ROOT/'checksums.json').read_text())['files']
        for path,digest in inventory.items():assert sha(ROOT/path)==digest,path
    results=[]
    for e in entries:
        m,d,z=load(e);s,a=z['states'],z['actions']
        assert len(s)==len(a)+1 and np.isfinite(s).all() and np.isfinite(a).all()
        assert hashlib.sha256(a.tobytes()).hexdigest()==e['action_sha256']
        assert np.allclose(np.diff(s[:,0]),.05,atol=1e-8)
        for k in range(len(s)):restore(m,d,z,k,True);assert np.isfinite(d.xpos).all()
        option=mujoco.MjvOption();option.geomgroup[0]=0;option.sitegroup[:]=0
        r=mujoco.Renderer(m,height=120,width=160)
        for k in (0,len(a)//2,len(a)-1):
            restore(m,d,z,k)
            for camera in e['camera_streams']:
                r.update_scene(d,camera=camera,scene_option=option);im=r.render();assert im.std()>2 and im.mean()>2
        r.close();results.append(dict(demo_id=e['demo_id'],pass_=True,states_restored=len(s),five_camera_scene_render=True))
        print('CHECK',e['demo_id'],'PASS',flush=True)
    return dict(pass_=True,checksums=checksums,episodes=results)

def action_replay(entry):
    manifest=json.loads((ROOT/'manifest.json').read_text())
    if manifest['task_number']==5:raise ValueError('Task 5 records OSC policy actions; use saved-state playback. Full controller replay QA is in provenance.')
    m,d,z=load(entry);restore(m,d,z,0);a=z['actions'];d.ctrl[:]=a[0];mujoco.mj_forward(m,d)
    nstep=round(.05/m.opt.timestep);maximum=0.
    waters=None
    if manifest['task_number']==7:
        from water_model import CupWater
        waters=[CupWater(.0001) for _ in range(2)];water=np.load(ROOT/entry['water_physics'])['states'];water_error=0.
        bodies=[m.body(f'cup{i}').id for i in range(2)];addresses=[m.joint(f'cup{i}_joint').dofadr[0] for i in range(2)]
    for k,action in enumerate(a):
        d.ctrl[:]=action
        for _ in range(nstep):
            mujoco.mj_step(m,d)
            if waters:
                values=[w.step(d.time,m.opt.timestep,d.xpos[b],d.xmat[b].reshape(3,3),d.qvel[v:v+3]) for w,b,v in zip(waters,bodies,addresses)]
        maximum=max(maximum,float(np.max(abs(np.r_[d.time,d.qpos,d.qvel]-z['states'][k+1]))))
        assert maximum<1e-6,(k,maximum)
        if waters:water_error=max(water_error,float(np.max(abs(np.asarray(values)-water[k]))));assert water_error<1e-9
        if k%1000==0:print('REPLAY',entry['demo_id'],k,len(a),maximum,flush=True)
    assert not d.warning.number.any()
    return dict(pass_=True,demo_id=entry['demo_id'],actions=len(a),maximum_state_error=maximum,water_error=water_error if waters else None)

def main():
    p=argparse.ArgumentParser();p.add_argument('--list',action='store_true');p.add_argument('--check',action='store_true')
    p.add_argument('--skip-checksums',action='store_true');p.add_argument('--action-replay',action='store_true');p.add_argument('--demo',type=int)
    p.add_argument('--report',type=Path);a=p.parse_args();manifest=json.loads((ROOT/'manifest.json').read_text());entries=manifest['episodes']
    if a.list:
        for i,e in enumerate(entries,1):print(i,e['demo_id'],e['duration_s'],e['video'])
        return
    selected=entries if a.demo is None else [entries[a.demo-1]]
    if a.check or a.action_replay:
        result=check(selected,not a.skip_checksums) if a.check else dict(pass_=True,episodes=[action_replay(e) for e in selected])
        if a.report:a.report.write_text(json.dumps(result,indent=2))
        print(json.dumps(result));return
    e=selected[0];m,d,z=load(e);control=dict(frame=0,playing=True)
    def key(k):
        if k==32:control['playing']=not control['playing']
        elif k in (82,114):control['frame']=0
        elif k in (262,263):control.update(frame=int(np.clip(control['frame']+(1 if k==262 else -1),0,len(z['states'])-1)),playing=False)
    water=None
    if e.get('water_visual'):
        from water_visual import WaterVisual
        water=WaterVisual((ROOT/e['water_visual']).parent)
    from mujoco import viewer
    with viewer.launch_passive(m,d,key_callback=key) as v:
        v.cam.type=mujoco.mjtCamera.mjCAMERA_FIXED;v.cam.fixedcamid=m.camera('overview_five').id;v.opt.geomgroup[0]=0;v.opt.sitegroup[:]=0
        deadline=time.monotonic()
        while v.is_running():
            k=control['frame'];restore(m,d,z,k)
            if water:
                from types import SimpleNamespace
                with v.lock():v.user_scn.ngeom=0;water.add(SimpleNamespace(scene=v.user_scn),d,min(k,len(z['actions'])-1))
            v.sync();now=time.monotonic()
            if control['playing'] and now>=deadline:control['frame']=min(k+1,len(z['states'])-1);deadline=now+.05
            time.sleep(.005)

if __name__=='__main__':main()
