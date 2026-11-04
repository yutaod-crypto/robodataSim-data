"""Render accepted recovery states and fully verify all six video streams."""
from pathlib import Path
import json
import shutil
import sys
from xml.etree import ElementTree as ET
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT),str(ROOT/'scripts')]
from scripts import render_sequence_collection as pipeline
from scripts.qa_acceptance_media import sha

WORK=ROOT/'outputs/recovery_acceptance_20261028'
NATIVE=Path('/mnt/c/Users/admin/.codex/visualizations/2026/10/28/01a1806f-aa13-75d0-9773-a5b3667f74b2/recovery_collection_render')
TASKS={21:'branch_table_cleaning',22:'table_edge_lamp_direct',23:'candy_boxing',24:'four_jam_silicone'}


def prepare(task,item):
    source=Path(item['folder']);name=f'task{task}_{item["demo_id"]}'
    dest=NATIVE/name;dest.mkdir(parents=True,exist_ok=True)
    root=ET.parse(source/'scene.xml').getroot()
    rig_path=source/'camera_rig.json'
    if task==21 and not rig_path.exists():
        # Early candidates used the same XML cameras before the collector
        # began copying their calibration. Verify the actual parents below.
        rig=json.loads((ROOT/'outputs/portable/21.branch_table_cleaning/camera_rig.json').read_text())
        rig=rig.get('review',rig)
        pipeline.save(rig_path,rig)
    else:
        rig=json.loads(rig_path.read_text())
    if 'review' in rig:rig=rig['review']
    arrays=np.load(source/'trajectory.npz');states=arrays['states']
    trace=dict(states=states,indices=np.arange(len(states)))
    adapter=None
    if task==21:
        adapter='recovery_cleaning'
        for key in ('surfaces','tool_states','resources'):trace[key]=arrays[key]
        shutil.copy2(source/'native_surface_visual.py',dest/'native_surface_visual.py')
    elif task==24:
        adapter='recovery_jam'
        from jam_breakfast_visual import augment_surface_visual
        augment_surface_visual(root)
        for key in ('material','parcels','parcel_owners'):trace[key]=arrays[key]
        shutil.copy2(ROOT/'scripts/jam_breakfast_visual.py',dest/'jam_breakfast_visual.py')
    root.find('compiler').set('meshdir','.')
    root.find('compiler').set('texturedir','.')
    for node in root.iter():
        file=node.get('file')
        if not file:continue
        path=Path(file)
        if not path.is_absolute():path=source/path
        digest=sha(path);target=NATIVE/'assets'/(digest+path.suffix)
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists():
            temporary=target.with_name(target.name+f'.{name}.tmp')
            shutil.copy2(path,temporary);temporary.replace(target)
        node.set('file','../assets/'+target.name)
    (dest/'scene.xml').write_text(ET.tostring(root,encoding='unicode'))
    calibration={}
    for parent in root.iter():
        for camera in parent.findall('camera'):
            name_c=camera.get('name')
            if name_c not in rig['panel_xywh']:continue
            x,y,w,h=rig['panel_xywh'][name_c]
            focal=h/2/np.tan(np.deg2rad(float(camera.get('fovy')))/2)
            expected='worldbody' if name_c=='overview_five' else 'robot1_right_hand' if name_c.startswith('robot1') else 'robot0_right_hand'
            actual=parent.get('name',parent.tag)
            assert actual==expected,(name_c,actual,expected)
            calibration[name_c]=dict(parent=actual,attributes=camera.attrib,width=w,height=h,
                fx=float(focal),fy=float(focal),cx=w/2,cy=h/2)
    assert len(calibration)==5 and len(states)==len(arrays['actions'])
    assert np.allclose(np.diff(states[:,0]),.05,atol=1e-8,rtol=0)
    np.savez_compressed(dest/'trace.npz',**trace)
    job=dict(task=f'{task}.{TASKS[task]}',demo_id=item['demo_id'],fps=20,resolution=[1920,720],
        panels=rig['panel_xywh'],frame_count=len(states),same_pre_action_state=True,
        playback_speed=1,overlays=False,export_camera_streams=True,combined_encoder='h264_nvenc',
        visual_adapter=adapter,render_quality=dict(msaa_samples=4,shadowmap_size=4096),
        calibration=calibration,source_trajectory_hash=sha(source/'trajectory.npz'),action_sha256=item['trajectory_hash'])
    pipeline.save(dest/'job.json',job)
    return dest,job


if __name__=='__main__':
    pipeline.WORK=WORK;pipeline.NATIVE=NATIVE;pipeline.TASKS=TASKS;pipeline.prepare=prepare
    pipeline.main()
