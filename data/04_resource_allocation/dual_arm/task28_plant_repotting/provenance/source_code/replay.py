"""Standalone saved-state replay for the approved resource-task models."""
import argparse
import hashlib
import json
from pathlib import Path
import time
import h5py
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parent


def restore(model,data,group,index,task,cache=None):
    cache={} if cache is None else cache
    state=group['states'][index]
    data.time=state[0];data.qpos[:]=state[1:1+model.nq];data.qvel[:]=state[1+model.nq:1+model.nq+model.nv]
    if model.na:data.act[:]=state[-model.na:]
    if 'eq_active' in group:
        data.eq_active[:]=group['eq_active'][index];model.eq_data[:]=group['eq_data'][index]
    if task==29:
        if 'mocap_ids' not in cache:cache['mocap_ids']=[int(model.body(n).mocapid[0]) for n in json.loads(group.attrs['object_names'])]
        ids=cache['mocap_ids']
        data.mocap_pos[ids]=group['mocap_positions'][index];data.mocap_quat[ids]=group['mocap_quaternions'][index]
    mujoco.mj_forward(model,data)
    if task==28:
        if 'grain_ids' not in cache:
            cache['grain_ids']=[model.geom(f'grain_vis_{i}').id for i in range(group['particle_positions'].shape[1])]
            for gid in range(model.ngeom):
                name=model.geom(gid).name or ''
                if name.startswith('soil_cup_') and not any(x in name for x in ('handle','grip_pad')):
                    model.geom_rgba[gid]=[.32,.70,.78,.12 if 'lid' in name or 'roof' in name else .20]
        ids=cache['grain_ids']
        data.geom_xpos[ids]=group['particle_positions'][index]
    return float(np.max(np.abs(data.qpos-state[1:1+model.nq])))


def check(root=ROOT,verify=True):
    root=Path(root);manifest=json.loads((root/'manifest.json').read_text());task=manifest['task_number'];entries=[]
    if task==28 and manifest.get('full_soil_replay_supported') is False:
        from training_data_check import check_training
        return check_training(root, verify=verify)
    if verify:
        expected=json.loads((root/'checksums.json').read_text())['files']
        for rel,digest in expected.items():
            h=hashlib.sha256()
            with (root/rel).open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
            assert h.hexdigest()==digest,rel
    with h5py.File(root/manifest['dataset'],rdcc_nbytes=16*1024*1024) as file:
        for item in manifest['episodes']:
            group=file['data'][item['demo_id']];model=mujoco.MjModel.from_xml_path(str(root/item['scene']));data=mujoco.MjData(model)
            actions=group['actions'][:];assert hashlib.sha256(actions.tobytes()).hexdigest()==item['trajectory_hash']
            assert len(group['states'])==len(actions)+1
            maximum=0.;cache={}
            # Every saved state is reconstructed; material arrays are checked in chunks.
            for k in range(len(group['states'])):maximum=max(maximum,restore(model,data,group,k,task,cache))
            for name in ('states','actions','particle_positions'):
                if name in group:
                    for k in range(0,len(group[name]),64):assert np.isfinite(group[name][k:k+64]).all()
            assert maximum==0
            if task==29:
                import importlib.util
                spec=importlib.util.spec_from_file_location('cake_material',root/'cake_material_replay.py')
                material=importlib.util.module_from_spec(spec);spec.loader.exec_module(material)
                # Reconstruct the density and surface from packaged material samples.
                # Full 15 Hz appearance was independently rendered and decoded at collection.
                from skimage.measure import marching_cubes
                for k in np.linspace(0,len(group['particle_counts'])-1,5).astype(int):
                    count=int(group['particle_counts'][k]);particles=group['particle_positions'][k,:count]
                    if count<4:continue
                    field,level,origin,grid=material.density(particles)
                    vertices,faces,_,_=marching_cubes(field,level,spacing=(grid,)*3)
                    assert len(vertices)>0 and len(faces)>0 and np.isfinite(vertices).all()
            entries.append(dict(demo_id=item['demo_id'],states=len(group['states']),max_qpos_restore_error=maximum))
    return dict(pass_=True,task=task,episodes=entries,mode='All saved states; no physics steps during reconstruction',
        physical_action_replay='Separately tested during collection, except the approved kinematic task 29')


def main():
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');p.add_argument('--list',action='store_true')
    p.add_argument('--demo',type=int,default=1);p.add_argument('--speed',type=float,default=1.)
    a=p.parse_args();manifest=json.loads((ROOT/'manifest.json').read_text())
    if a.list:
        for row in manifest['episodes']:print(row['demo_id'],row['duration_s'],row['video'])
        return
    if a.check:print(json.dumps(check(),indent=2));return
    if manifest.get('full_soil_replay_supported') is False:
        p.error('This training-only dataset omits particle_positions; full soil replay is unavailable. Use videos/ to view the demonstrations or --check to validate training data.')
    item=manifest['episodes'][a.demo-1];task=manifest['task_number']
    if task==29:
        from cake_material_replay import SceneReplay,render_saved
        import cv2
        scene=SceneReplay(ROOT/item['scene'],width=960,height=720)
        try:
            with h5py.File(ROOT/manifest['dataset']) as file:
                group=file['data'][item['demo_id']];names=json.loads(group.attrs['object_names'])
                for k in range(len(group['video_state_indices'])):
                    frame=render_saved(scene,group,k,names)
                    cv2.imshow('Reconstructed material and recorded rigid states',cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
                    if cv2.waitKey(max(1,round(1000/item['video_fps']/a.speed)))==27:break
        finally:scene.close();cv2.destroyAllWindows()
        return
    import mujoco.viewer
    model=mujoco.MjModel.from_xml_path(str(ROOT/item['scene']));data=mujoco.MjData(model)
    with h5py.File(ROOT/manifest['dataset'],rdcc_nbytes=16*1024*1024) as file,mujoco.viewer.launch_passive(model,data) as viewer:
        group=file['data'][item['demo_id']];viewer.opt.geomgroup[0]=0;viewer.opt.sitegroup[:]=0;k=0;cache={}
        if task==28:viewer.opt.geomgroup[:]=0;viewer.opt.geomgroup[1]=1
        while viewer.is_running():
            restore(model,data,group,k,task,cache);viewer.sync();k=(k+1)%len(group['states']);time.sleep(.05/a.speed)


if __name__=='__main__':main()
