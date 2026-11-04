"""Standalone portable memory dataset reader and simulator playback."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import h5py
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parent
SEGMENTS={'0':'abcdef','1':'bc','2':'abged','3':'abgcd','4':'fgbc','5':'afgcd','6':'afgecd','7':'abc','8':'abcdefg','9':'abfgcd'}

def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()

def load(entry):
    m=mujoco.MjModel.from_xml_path(str(ROOT/entry['scene']))
    with h5py.File(ROOT/'data/successes.hdf5','r') as f:
        g=f['data'][entry['demo_id']];p=g['privileged']
        z={k:p[k][:] for k in ('states','final_state','lamp_states','display_weight_g','scale_load_g') if k in p}
        z['actions']=g['actions'][:];z['notes']=json.loads(p['notes'].asstr()[()])
    return m,mujoco.MjData(m),z

def restore(m,d,state,kinematic=False):
    d.time=state[0];d.qpos[:]=state[1:1+m.nq];d.qvel[:]=state[1+m.nq:1+m.nq+m.nv]
    if m.na:d.act[:]=state[-m.na:]
    if kinematic:mujoco.mj_kinematics(m,d);mujoco.mj_camlight(m,d)
    else:mujoco.mj_forward(m,d)

def visual(m,d,z,index):
    if 'lamp_states' in z:
        k=min(index,len(z['lamp_states'])-1);light=z['lamp_states'][k];weight=z['display_weight_g'][k]
        for name,on,color in [('pass',light==1,[.05,.95,.15,1]),('fail',light==-1,[1.,.08,.03,1])]:
            mid=m.material('lamp_'+name).id;m.mat_rgba[mid]=color if on else [.035,.045,.045,1];m.mat_emission[mid]=int(on)
        visible=bool(light and np.isfinite(weight));digits=f'{min(99.9,max(0,weight)):04.1f}'.replace('.','') if visible else '000'
        for digit,char in enumerate(digits):
            for segment in 'abcdefg':m.geom_rgba[m.geom(f'weight_digit{digit}_{segment}').id]=[.30,1.,.80,1. if visible and segment in SEGMENTS[char] else 0.]
        m.geom_rgba[m.geom('weight_decimal').id]=[.30,1.,.80,1. if visible else 0.]
    notice=z['notes'].get('notification')
    if notice:
        step=round(d.time*20);first=round(notice['start_s']*20);last=first+round(notice['duration_s']*20)
        material=notice.get('before_material','waiting') if step<first else notice['destination_privileged'] if step<last else notice.get('after_material','reminder')
        m.geom_matid[m.geom('screen_pixels').id]=m.mat('mat_'+material).id

def observation(demo,index):
    """Return only the original policy image and original 18D proprioception."""
    import cv2
    manifest=json.loads((ROOT/'manifest.json').read_text());e=manifest['episodes'][demo-1]
    with h5py.File(ROOT/manifest['dataset'],'r') as f:
        g=f['data'][e['demo_id']]
        if not 0<=index<len(g['actions']):raise IndexError(index)
        result={'proprio':g['obs/proprio'][index][manifest['policy_proprio_indices']]}
    key=manifest['policy_image_key'];cap=cv2.VideoCapture(str(ROOT/e['image_streams'][key]));cap.set(cv2.CAP_PROP_POS_FRAMES,index)
    ok,frame=cap.read();cap.release()
    if not ok:raise RuntimeError('Cannot decode policy image')
    result[key]=cv2.cvtColor(frame,cv2.COLOR_BGR2RGB)
    return result

def check(entries,checksums=True,render=False):
    if checksums:
        for path,digest in json.loads((ROOT/'checksums.json').read_text())['files'].items():assert sha(ROOT/path)==digest,path
    results=[]
    for e in entries:
        m,d,z=load(e);s=z['states'];a=z['actions'];assert len(s)==len(a)==e['action_count']
        assert np.isfinite(s).all() and np.isfinite(a).all() and np.isfinite(z['final_state']).all()
        assert hashlib.sha256(a.tobytes()).hexdigest()==e['trajectory_hash']
        assert np.allclose(np.diff(np.vstack([s,z['final_state']])[:,0]),.05,atol=1e-8)
        for row in np.vstack([s,z['final_state']]):restore(m,d,row,True);assert np.isfinite(d.xpos).all()
        if render:
            r=mujoco.Renderer(m,height=120,width=160);opt=mujoco.MjvOption();opt.geomgroup[0]=0;opt.sitegroup[:]=0
            for k in (0,len(s)//2,len(s)-1):
                restore(m,d,s[k]);visual(m,d,z,k)
                for key in e['image_streams']:
                    r.update_scene(d,camera='memory_view' if key=='front_rgb' else key,scene_option=opt);image=r.render();assert image.std()>1
            r.close()
        results.append(dict(demo_id=e['demo_id'],pass_=True,states_restored=len(s)+1,render_checked=render))
        print('CHECK',e['demo_id'],'PASS',flush=True)
    return dict(pass_=True,checksums=checksums,episodes=results)

def action_replay(entry):
    manifest=json.loads((ROOT/'manifest.json').read_text())
    if manifest['task_number']==13:raise ValueError('Task 13 uses a stateful OSC controller. Its full reset-to-terminal controller replay is verified in provenance; this standalone player restores recorded states.')
    m,d,z=load(entry);restore(m,d,z['states'][0]);maximum=0.;substeps=round(.05/m.opt.timestep)
    for k,action in enumerate(z['actions']):
        d.ctrl[:]=action;mujoco.mj_step(m,d,nstep=substeps)
        expected=z['states'][k+1] if k+1<len(z['states']) else z['final_state']
        maximum=max(maximum,float(np.max(abs(np.r_[d.time,d.qpos,d.qvel,d.act]-expected))))
        assert maximum<1e-6,(k,maximum)
    assert not d.warning.number.any()
    return dict(pass_=True,demo_id=entry['demo_id'],continuous_action_replay=True,max_state_error=maximum)

def main():
    p=argparse.ArgumentParser();p.add_argument('--list',action='store_true');p.add_argument('--check',action='store_true');p.add_argument('--render-check',action='store_true')
    p.add_argument('--skip-checksums',action='store_true');p.add_argument('--action-replay',action='store_true');p.add_argument('--demo',type=int);p.add_argument('--report',type=Path)
    a=p.parse_args();entries=json.loads((ROOT/'manifest.json').read_text())['episodes'];selected=entries if a.demo is None else [entries[a.demo-1]]
    if a.list:
        for e in entries:print(e['index'],e['demo_id'],e['duration_s'],e['video'])
        return
    if a.check or a.render_check or a.action_replay:
        result=dict(pass_=True,episodes=[action_replay(e) for e in selected]) if a.action_replay else check(selected,not a.skip_checksums,a.render_check)
        if a.report:a.report.write_text(json.dumps(result,indent=2))
        print(json.dumps(result));return
    e=selected[0];m,d,z=load(e);states=np.vstack([z['states'],z['final_state']]);control=dict(frame=0,playing=True)
    def key(k):
        if k==32:control['playing']=not control['playing']
        elif k in (82,114):control['frame']=0
        elif k in (262,263):control.update(frame=int(np.clip(control['frame']+(1 if k==262 else -1),0,len(states)-1)),playing=False)
    from mujoco import viewer
    with viewer.launch_passive(m,d,key_callback=key) as v:
        v.cam.type=mujoco.mjtCamera.mjCAMERA_FIXED;v.cam.fixedcamid=m.camera('overview_five').id;v.opt.geomgroup[0]=0;v.opt.sitegroup[:]=0
        while v.is_running():
            start=time.monotonic();k=control['frame']
            with v.lock():restore(m,d,states[k]);visual(m,d,z,k)
            v.sync()
            if control['playing']:control['frame']=min(k+1,len(states)-1)
            time.sleep(max(.001,.05-(time.monotonic()-start)))

if __name__=='__main__':main()
