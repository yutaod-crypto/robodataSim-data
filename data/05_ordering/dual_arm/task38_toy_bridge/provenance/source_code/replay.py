"""Standalone viewer, observation reader and continuous action/camera replay."""
import argparse,hashlib,json,time
from pathlib import Path
import cv2,h5py,mujoco,numpy as np
from validation import validate,restore

ROOT=Path(__file__).resolve().parent


def sha(path):
    d=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(1024*1024),b''):d.update(b)
    return d.hexdigest()


def entries():return json.loads((ROOT/'manifest.json').read_text())['episodes']


def load(entry):
    with h5py.File(ROOT/'data/successes.hdf5') as h:
        g=h['data'][entry['demo_id']];z={}
        for k,v in g['privileged'].items():
            if k=='notes':continue
            z[k]=v.asstr()[()] if v.dtype.kind in 'OSU' else v[()]
        z['actions']=g['actions'][:]
        z['proprio']=g['obs/proprio'][:];notes=json.loads(g['privileged/notes'].asstr()[()])
    return z,notes


def observation(demo,index,cameras=None):
    entry=entries()[demo-1];names=list(entry['image_streams']) if cameras is None else cameras
    with h5py.File(ROOT/'data/successes.hdf5') as h:
        result={'proprio':h['data'][entry['demo_id']]['obs/proprio'][index]}
    for c in names:
        if c not in entry['image_streams']:raise KeyError(c)
        cap=cv2.VideoCapture(str(ROOT/entry['image_streams'][c]));cap.set(cv2.CAP_PROP_POS_FRAMES,index)
        ok,img=cap.read();cap.release()
        if not ok:raise RuntimeError('Cannot decode '+c)
        result[c]=cv2.cvtColor(img,cv2.COLOR_BGR2RGB)
    return result


def check(entry,action_replay=False,render_check=False):
    z,notes=load(entry);m=mujoco.MjModel.from_xml_path(str(ROOT/entry['scene']));d=mujoco.MjData(m)
    report=validate(m,z,notes)[0] if action_replay else {'pass_all':True}
    if not action_replay:
        for s in np.vstack([z['states'],z['final_state']]):restore(m,d,s)
    samples=[]
    if render_check:
        large=mujoco.Renderer(m,width=960,height=720);small=mujoco.Renderer(m,width=480,height=360)
        opt=mujoco.MjvOption();opt.geomgroup[0]=0;opt.sitegroup[:]=0
        for i in sorted({0,len(z['states'])//2,len(z['states'])-1}):
            restore(m,d,z['states'][i]);obs=observation(entry['index'],i)
            for c in entry['image_streams']:
                r=large if c=='overview_five' else small;r.update_scene(d,camera=c,scene_option=opt);raw=r.render().copy()
                if c=='overview_five':raw=cv2.resize(raw,(480,360),interpolation=cv2.INTER_AREA)
                error=float(np.mean(np.abs(raw.astype(float)-obs[c].astype(float))))
                samples.append({'frame':i,'camera':c,'mean_pixel_error':error,'pass_all':error<12})
        small.close();large.close();report['pass_all']&=all(x['pass_all'] for x in samples)
    report.update(demo_id=entry['demo_id'],camera_samples=samples);return report


def view(entry,speed):
    z,_=load(entry);m=mujoco.MjModel.from_xml_path(str(ROOT/entry['scene']));d=mujoco.MjData(m)
    state={'frame':0,'play':True}
    def key(k):
        if k==32:state['play']=not state['play']
        if k in (82,114):state['frame']=0
        if k in (262,263):state['frame']=int(np.clip(state['frame']+(1 if k==262 else -1),0,len(z['states'])-1));state['play']=False
    from mujoco import viewer
    restore(m,d,z['states'][0])
    with viewer.launch_passive(m,d,key_callback=key) as v:
        v.cam.type=mujoco.mjtCamera.mjCAMERA_FIXED;v.cam.fixedcamid=m.camera('overview_five').id
        v.opt.geomgroup[0]=0;v.opt.sitegroup[:]=0
        while v.is_running():
            start=time.monotonic()
            with v.lock():restore(m,d,z['states'][state['frame']])
            v.sync()
            if state['play']:state['frame']=min(state['frame']+1,len(z['states'])-1)
            time.sleep(max(.001,.05/speed-(time.monotonic()-start)))


def main():
    p=argparse.ArgumentParser();p.add_argument('--list',action='store_true');p.add_argument('--check',action='store_true')
    p.add_argument('--action-replay',action='store_true');p.add_argument('--render-check',action='store_true')
    p.add_argument('--demo',type=int);p.add_argument('--report',type=Path);p.add_argument('--speed',type=float,default=1.);a=p.parse_args()
    values=entries()
    if a.demo is not None and not 1<=a.demo<=len(values):p.error('Invalid demo')
    if a.speed<=0:p.error('Speed must be positive')
    selected=values if a.demo is None else [values[a.demo-1]]
    if a.list:
        for e in values:print(e['index'],e['duration_s'],'seconds',e['video'])
    elif a.check or a.action_replay or a.render_check:
        if a.check:
            for name,digest in json.loads((ROOT/'checksums.json').read_text())['files'].items():assert sha(ROOT/name)==digest,name
        reports=[]
        for entry in selected:
            r=check(entry,a.action_replay,a.render_check);reports.append(r);print(entry['demo_id'],r['pass_all'],flush=True)
        result={'pass_all':all(r['pass_all'] for r in reports),'episodes':reports}
        if a.report:a.report.write_text(json.dumps(result,indent=2))
        if not result['pass_all']:raise SystemExit(1)
    else:view(selected[0],a.speed)

if __name__=='__main__':main()
