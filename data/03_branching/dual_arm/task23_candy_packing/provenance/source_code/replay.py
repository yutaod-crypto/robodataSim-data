"""Standalone recovery package inspection and continuous physical replay."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from xml.etree import ElementTree as ET
import h5py
import mujoco
import numpy as np


def sha(path):
    digest=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):digest.update(block)
    return digest.hexdigest()


def load(root,index):
    manifest=json.loads((root/'manifest.json').read_text())
    entry=next(e for e in manifest['episodes'] if e['index']==index)
    with h5py.File(root/manifest['dataset'],'r') as h:
        group=h['data'][entry['demo_id']]
        z={k:v[()] for k,v in group['privileged'].items() if k!='notes'}
        raw=group['privileged/notes'][()]
        notes=json.loads(raw.decode() if isinstance(raw,bytes) else raw)
        z['actions']=z.pop('actuator_targets')
        z['proprio']=group['obs/proprio'][()]
        z['phases']=z['phases'].astype(str)
    return manifest,entry,z,notes,root/entry['scene']


def replay_jam(scene,z,notes):
    from jam_portable_runtime import JamRuntime
    from jam_validation import validate
    e=JamRuntime(scene,z['states'][0],omitted_objects=('base_mat','grip_pad'))
    e.m.eq_data[:]=z['initial_eq_data']
    mujoco.mj_setState(e.m,e.d,z['initial_integration'],mujoco.mjtState.mjSTATE_INTEGRATION)
    warm=e.d.qacc_warmstart.copy();mujoco.mj_forward(e.m,e.d);e.d.qacc_warmstart[:]=warm
    peak=material_peak=parcel_peak=0.;threads=True
    for i,action in enumerate(z['actions']):
        e.select(int(z['phases'][i][3]))
        peak=max(peak,float(np.max(abs(e.snapshot()-z['states'][i]))))
        material_peak=max(material_peak,float(np.max(abs(np.c_[e.flow.stock,e.flow.pending,e.flow.emitted]-z['material'][i]))))
        if len(e.flow.p):parcel_peak=max(parcel_peak,float(np.max(abs(e.flow.p-z['parcels'][i,:len(e.flow.p)]))))
        threads &= bool(np.array_equal(e.engaged_all,z['thread_states'][i,:,0]))
        if peak>1e-6 or material_peak>1e-6 or not threads:
            raise RuntimeError(f'Continuous replay diverged at {i}: state={peak}, material={material_peak}')
        e.step_control(action)
        if i%1000==0:print('REPLAY',i,len(z['actions']),peak,flush=True)
    terminal=float(np.max(abs(e.snapshot()-z['final_state'])))
    task=validate(z,notes)
    passed=task['pass_all'] and peak<1e-8 and material_peak<1e-8 and parcel_peak<2e-7 and terminal<1e-8 and threads
    return dict(pass_all=bool(passed),continuous=True,intermediate_state_resets=0,
        max_state_error=peak,max_material_error_ml=material_peak,max_float32_parcel_error_m=parcel_peak,
        terminal_state_error=terminal,steps=len(z['actions']),task_qa=task)


def action_replay(task,scene,z,notes):
    if task==21:
        from table_cleaning_validation import validate
        from table_cleaning_process_v3 import SurfaceProcess
        return validate(mujoco.MjModel.from_xml_path(str(scene)),z,notes,SurfaceProcess)
    if task==22:
        from table_edge_lamp_validation import validate
        return validate(mujoco.MjModel.from_xml_path(str(scene)),z,notes)
    if task==23:
        from qa_candy_air_assist import validate
        result,_=validate(scene,z['states'],z['actions'],z['final_state'],z['phases'],notes,execution=z)
        result['pass_all']=result['pass_'];return result
    return replay_jam(scene,z,notes)


def visual_model(task,scene,z):
    tree=ET.parse(scene).getroot()
    for node in tree.iter():
        file=node.get('file')
        if file:node.set('file',str((scene.parent/file).resolve()))
    if task==24:
        from jam_breakfast_visual import augment_surface_visual
        augment_surface_visual(tree)
    model=mujoco.MjModel.from_xml_string(ET.tostring(tree,encoding='unicode'))
    model.vis.global_.offwidth=960;model.vis.global_.offheight=720
    model.vis.quality.offsamples=4;model.vis.quality.shadowsize=4096
    visual=None
    if task==24:
        from jam_breakfast_visual import JamVisual
        visual=JamVisual(model,z['parcels'].shape[1])
    return model,mujoco.MjData(model),visual


def set_visual(task,m,d,z,k,visual,context):
    s=z['states'][k];d.time=s[0];d.qpos[:]=s[1:1+m.nq];d.qvel[:]=s[1+m.nq:1+m.nq+m.nv]
    if m.na:d.act[:]=s[1+m.nq+m.nv:]
    if task==21:
        from table_cleaning_process_v3 import apply_surface
        apply_surface(m,z['surfaces'][k],z['tool_states'][k],context,z['resources'][k])
    if visual is not None:
        visual.apply(z['material'][k],z['parcels'][k],z['parcel_owners'][k]);visual.upload(context)
    mujoco.mj_forward(m,d)


def render_check(root,task,entry,z,scene):
    import cv2
    from multiview_renderer import MultiViewRenderer
    m,d,visual=visual_model(task,scene,z);renderer=MultiViewRenderer(m)
    rig=json.loads((root/'camera_rig.json').read_text())['review']
    samples=sorted({0,len(z['states'])//2,len(z['states'])-1});rows=[]
    caps={c:cv2.VideoCapture(str(root/p)) for c,p in entry['image_streams'].items()}
    try:
        for k in samples:
            set_visual(task,m,d,z,k,visual,renderer.context)
            for name,(_,_,w,h) in rig['panel_xywh'].items():
                raw=renderer.render(d,name,w,h)
                if (w,h)!=(480,360):raw=cv2.resize(raw,(480,360),interpolation=cv2.INTER_AREA)
                caps[name].set(cv2.CAP_PROP_POS_FRAMES,k);ok,decoded=caps[name].read()
                if not ok:raise RuntimeError(f'Missing frame {name}/{k}')
                decoded=cv2.cvtColor(decoded,cv2.COLOR_BGR2RGB)
                error=float(np.abs(raw.astype(float)-decoded.astype(float)).mean())
                rows.append(dict(frame=k,camera=name,mean_absolute_rgb_error=error))
    finally:
        renderer.close()
        for cap in caps.values():cap.release()
    return dict(pass_all=max(r['mean_absolute_rgb_error'] for r in rows)<12,
        comparisons=rows,physics_steps=0,same_state_all_views=True,
        note='H.264 and cross-platform rasterization are not byte-identical; nominal RGB MAE tolerance 12 reused from sibling delivery.')


def main():
    p=argparse.ArgumentParser();p.add_argument('--root',type=Path,default=Path(__file__).resolve().parent)
    p.add_argument('--demo',type=int,default=1);p.add_argument('--list',action='store_true')
    p.add_argument('--check',action='store_true');p.add_argument('--action-replay',action='store_true')
    p.add_argument('--render-check',action='store_true');p.add_argument('--report',type=Path)
    a=p.parse_args();root=a.root.resolve()
    if a.list:
        print(json.dumps(json.loads((root/'manifest.json').read_text())['episodes'],ensure_ascii=False,indent=2));return
    if a.check:
        files=json.loads((root/'checksums.json').read_text())['files']
        errors=[name for name,expected in files.items() if not (root/name).is_file() or sha(root/name)!=expected]
        result=dict(pass_all=not errors,files_checked=len(files),errors=errors)
    else:
        manifest,entry,z,notes,scene=load(root,a.demo);task=manifest['task_id']
        if a.action_replay:result=action_replay(task,scene,z,notes)
        elif a.render_check:result=render_check(root,task,entry,z,scene)
        else:
            print(root/entry['video']);return
    if a.report:a.report.write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not result['pass_all']:raise SystemExit(1)


if __name__=='__main__':main()
