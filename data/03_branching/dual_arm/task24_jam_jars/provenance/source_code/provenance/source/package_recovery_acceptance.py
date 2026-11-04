"""Package completed recovery quotas without modifying the sealed baselines."""
import argparse
import hashlib
import importlib.metadata
import json
from pathlib import Path
import shutil
import sys
from xml.etree import ElementTree as ET
import h5py
import mujoco
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from scripts.collect_recovery_fifty import NAMES,too_similar
from scripts.qa_acceptance_media import sha
WORK=ROOT/'outputs/recovery_acceptance_20261028'
DEST=ROOT/'outputs/recovery_delivery_20261028'
TITLES={21:'Table cleaning with feedback-driven recovery',22:'Table-edge lamp clamping with feedback-guided tightening',23:'Continuous spatula holding and portioning candy into three boxes',24:'Feedback-driven recovery while handling four jam jars'}
INSTRUCTIONS={21:'Put away the cup and saucer and collect the crumbs. Use the same sponge to finish cleaning according to stain and water-mark feedback, then return the supplies.',
22:'Install the C-clamp on the table edge. Begin testing after six turns and retest every two turns. Once stable, use both arms to insert the lamp body.',
23:'The right arm continuously holds the spatula while filling three boxes with three candies each. If the amount is insufficient, tip the candies back and scoop again. The left arm returns excess candies from the suspended spatula. Close each box after it is filled.',
24:'Open four jam jars in sequence. Recover according to whether the jar body rotates, the lid slips, or the lid remains stuck despite a secure grasp. Pour a small amount of jam onto the corresponding bread, then close the jar and return it.'}
RUNTIME={21:['table_cleaning_validation.py','table_cleaning_process_v3.py'],
22:['table_edge_lamp_validation.py'],23:['qa_candy_air_assist.py'],
24:['jam_validation.py','jam_portable_runtime.py','jam_physics.py','jam_breakfast_visual.py']}


def save(path,value):
    path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def seal(root):
    save(root/'checksums.json',dict(algorithm='sha256',files={str(p.relative_to(root)):sha(p)
        for p in sorted(root.rglob('*')) if p.is_file() and p.name!='checksums.json'
        and '__pycache__' not in p.parts}))


def physical_xml_signature(path):
    root=ET.parse(path).getroot()
    for node in root.iter():
        if node.get('file'):node.set('file','<verified-asset-bytes>')
        if node.tag=='compiler':
            node.attrib.pop('meshdir',None);node.attrib.pop('texturedir',None)
    def canonical(node):
        return node.tag,tuple(sorted(node.attrib.items())),(node.text or '').strip(),tuple(canonical(x) for x in node)
    return canonical(root)


def portable_scene(source,target,assets):
    tree=ET.parse(source).getroot()
    compiler=tree.find('compiler')
    compiler.attrib.pop('meshdir',None);compiler.attrib.pop('texturedir',None)
    inventory={}
    for node in tree.iter():
        if not node.get('file'):continue
        path=Path(node.get('file'))
        if not path.is_absolute():path=source.parent/path
        digest=sha(path);name=digest+path.suffix
        if not (assets/name).exists():shutil.copy2(path,assets/name)
        node.set('file','../assets/'+name)
        inventory[name]=dict(sha256=digest,bytes=path.stat().st_size,original_name=path.name)
    target.write_text(ET.tostring(tree,encoding='unicode'))
    assert physical_xml_signature(source)==physical_xml_signature(target)
    before=mujoco.MjModel.from_xml_path(str(source));after=mujoco.MjModel.from_xml_path(str(target))
    fields=('qpos0','body_pos','body_quat','body_ipos','body_iquat','body_mass','body_inertia',
        'geom_pos','geom_quat','geom_size','geom_friction','geom_solref','geom_solimp','geom_contype','geom_conaffinity',
        'mesh_vert','mesh_face','pair_geom1','pair_geom2','pair_friction','pair_solref','pair_solimp',
        'jnt_pos','jnt_axis','jnt_range','dof_damping','dof_armature','actuator_gainprm','actuator_biasprm',
        'actuator_forcerange','actuator_ctrlrange','eq_data','eq_solref','eq_solimp')
    for name in fields:assert np.array_equal(getattr(before,name),getattr(after,name)),name
    return inventory,dict(pass_all=True,fields=list(fields),all_non_path_xml_content_identical=True,
        source_xml_sha256=sha(source),portable_xml_sha256=sha(target))


def package(task,count):
    report=json.loads((WORK/f'task{task}/collection_index.json').read_text())
    items=report['accepted'][:count]
    assert len(items)==count
    assert len({e['trajectory_hash'] for e in items})==count
    for i,a in enumerate(items):
        assert not any(too_similar(task,a['variation_features'],b['variation_features']) for b in items[:i])
    dest=DEST/f'{task}.{NAMES[task]}'
    if (dest/'manifest.json').exists():raise FileExistsError(dest)
    for folder in ('assets','scenes','data/videos','data/images','conditions','provenance/source','previews'):
        (dest/folder).mkdir(parents=True,exist_ok=True)
    entries=[];inventory={};relocations=[];text=h5py.string_dtype('utf-8');camera_record=None
    with h5py.File(dest/'data/successes.hdf5','w') as h:
        data=h.create_group('data');data.attrs.update(task_id=task,task_name=NAMES[task],control_freq=20,arm_type='Dual_Arm')
        for index,item in enumerate(items,1):
            source=Path(item['folder']);name=f'demo_{index}';media=WORK/f'media/task{task}_{item["demo_id"]}'
            marker=json.loads((media/'media_complete.json').read_text())
            qa=json.loads((source/'acceptance_qa.json').read_text())
            video_qa=json.loads((media/'video_qa.json').read_text())
            assert qa['pass_all'] and video_qa['pass_'] and marker['fully_decoded']
            assert marker['action_sha256']==item['trajectory_hash']
            for rel,digest in marker['files'].items():assert sha(media/rel)==digest
            render=json.loads((media/'part_0.json').read_text())
            z=dict(np.load(source/'trajectory.npz'))
            if task==23:z['proprio']=np.load(source/'observations.npz')['proprio']
            n=len(z['actions']);assert n==video_qa['frames']
            notes=json.loads((source/('collection.json' if task==24 else 'preview_notes.json')).read_text())
            assets,comparison=portable_scene(source/'scene.xml',dest/f'scenes/{name}.xml',dest/'assets')
            inventory.update(assets);relocations.append(dict(demo_id=name,**comparison))
            rig=json.loads((source/'camera_rig.json').read_text());rig=rig.get('review',rig)
            if camera_record is None:camera_record=rig
            else:assert rig['panel_xywh']==camera_record['panel_xywh'] and rig['poses']==camera_record['poses']
            public=np.c_[z['actions'],z['probe_controls']] if task==22 else np.c_[z['actions'],z['controller_modes']] if task==23 else z['actions']
            group=data.create_group(name);group.attrs.update(num_samples=n,scene=f'scenes/{name}.xml',task_success=True,dependency_success=True,human_reviewed=False)
            group.create_dataset('actions',data=public,compression='gzip',compression_opts=4)
            group.create_dataset('language_instruction',data=INSTRUCTIONS[task],dtype=text)
            obs=group.create_group('obs');obs.create_dataset('proprio',data=z['proprio'],compression='gzip',compression_opts=4)
            obs.create_dataset('timestamp',data=np.arange(n)/20)
            streams={c:f'data/images/{name}/{c}.mp4' for c in rig['panel_xywh']}
            images=obs.create_group('images');images.attrs.update(**streams);images.attrs['storage']='H.264; synchronized pre-action state s[t]'
            privileged=group.create_group('privileged')
            for k,v in z.items():
                if k=='proprio':continue
                if k=='actions':k='actuator_targets'
                if v.dtype.kind in 'USO':privileged.create_dataset(k,data=v.astype(object),dtype=text)
                else:privileged.create_dataset(k,data=v,**(dict(compression='gzip',compression_opts=4) if v.ndim else {}))
            privileged.create_dataset('notes',data=json.dumps(notes,ensure_ascii=False),dtype=text)
            shutil.copy2(media/'part_0.mp4',dest/f'data/videos/{name}.mp4')
            for camera,path in streams.items():
                (dest/path).parent.mkdir(parents=True,exist_ok=True)
                shutil.copy2(media/render['camera_streams'][camera]['path'],dest/path)
            shutil.copy2(source/'variation.json',dest/f'conditions/{name}.json')
            if (source/'source_at_launch').exists():
                shutil.copytree(source/'source_at_launch',dest/f'provenance/{name}_source_at_launch',dirs_exist_ok=True)
            for filename,src in [('acceptance_qa.json',source),('video_qa.json',media),('part_0.json',media),('job.json',media)]:
                shutil.copy2(src/filename,dest/f'provenance/{name}_{filename}')
            from PIL import Image
            first=media/'frame_000000.ppm'
            if first.exists():
                Image.open(first).save(dest/f'previews/{name}.jpg',quality=92)
                if index==1:Image.open(first).save(dest/'scene_preview.png')
            entries.append(dict(index=index,demo_id=name,source_candidate=source.name,seed=qa['seed'],
                scene=f'scenes/{name}.xml',video=f'data/videos/{name}.mp4',image_streams=streams,
                condition=f'conditions/{name}.json',action_count=n,pre_action_state_count=n,terminal_state_count=1,
                duration_s=n/20,trajectory_hash=hashlib.sha256(public.tobytes()).hexdigest(),
                source_action_trajectory_hash=item['trajectory_hash'],
                source_hash_contract='36D joint targets and force-test controls' if task==22 else '18D requested joint targets',human_reviewed=False,
                meaningful_variation_features=item['variation_features']))
            print('PACKAGED',task,index,count,flush=True)
        data.attrs['total']=sum(e['action_count'] for e in entries)
    features={}
    for name,pose in camera_record['poses'].items():
        if name not in camera_record['panel_xywh']:continue
        focal=float(180/np.tan(np.deg2rad(float(pose['fovy']))/2))
        features[name]=dict(pose=pose,width=480,height=360,fx=focal,fy=focal,cx=240,cy=180,distortion=[0]*5,
            resampling='area from native 960x720 before encoding' if name=='overview_five' else 'none')
    save(dest/'camera_rig.json',dict(review=camera_record,image_features=features))
    for name in RUNTIME[task]+['multiview_renderer.py']:
        shutil.copy2(ROOT/'scripts'/name,dest/name)
    shutil.copy2(ROOT/'scripts/recovery_portable_replay.py',dest/'replay.py')
    for name in ('collect_recovery_acceptance.py','collect_recovery_fifty.py','run_recovery_diagnostics.py','render_recovery_collection.py','render_portable_multiview.py','package_recovery_acceptance.py'):
        shutil.copy2(ROOT/'scripts'/name,dest/'provenance/source'/name)
    shutil.copy2(ROOT/'outputs/recovery_group_review_20261028/video_approval_20261028.json',dest/'provenance/video_approval.json')
    shutil.copy2(WORK/'variation_plan.md',dest/'provenance/variation_plan.md')
    shutil.copy2(WORK/f'task{task}/collection_index.json',dest/'provenance/collection_index.json')
    save(dest/'provenance/model_relocation.json',dict(pass_all=True,episodes=relocations,
        validation_reuse='Candidate continuous replay and task/contact QA reused after exact public/privileged data copy and numeric compiled-model equivalence. Relocated runtime check recorded separately.'))
    save(dest/'provenance/trajectory_diversity.json',dict(pass_all=True,unique_action_hashes=count,
        inspected_meaningful_features=[x['variation_features'] for x in items],diagnostics_excluded=True,
        source='Fresh independently integrated candidates; hashes and task-specific operation features checked against accepted entries.'))
    contract='18 actuator position targets'
    if task==22:contract+=' plus 18 explicit Cartesian force-test parameters (36 total)'
    if task==23:contract+=' plus explicit contact-limit mode (19 total); privileged/substep_controls records actual 1kHz actuator targets'
    manifest=dict(task_id=task,task_name=NAMES[task],task_name_cn=TITLES[task],arm_type='Dual_Arm',
        demo_count=count,dataset='data/successes.hdf5',control_freq=20,total_steps=sum(e['action_count'] for e in entries),
        status='PORTABILITY_QA_PENDING',diagnostic_video_user_approved=True,individual_episodes_user_reviewed=0,
        action_contract=contract,proprio_contract='32D: robot0 then robot1; seven joints, EEF xyz, xyzw quaternion, two finger joints per arm',
        state_contract='T pre-action [time,qpos,qvel,act] states plus separate terminal and initial integration state',
        review_video_contract='1920x720,20fps,1x,no overlays; center960x720, four wrists480x360',
        image_contract='Five separate 480x360 H.264 streams encoded from synchronized raw frames',
        policy_observation_whitelist=['obs/proprio','selected obs/images camera keys','language_instruction'],
        privileged_excluded=['privileged','conditions','provenance','oracle phases, object inventory and success truth'],
        asset_mode='existing approved synthetic task CAD and robot meshes',mujoco_version=mujoco.__version__,
        episodes=entries,assets=inventory)
    save(dest/'manifest.json',manifest)
    shutil.copy2(ROOT/f'outputs/portable/{task}.{NAMES[task]}/ROBOSUITE_LICENSE',dest/'ROBOSUITE_LICENSE')
    requirements=['mujoco=='+mujoco.__version__,'numpy>=1.26,<3','scipy>=1.11,<2','h5py>=3.11,<4','opencv-python>=4.10,<5','Pillow>=10','PyOpenGL>=3.1','imageio-ffmpeg>=0.5']
    if task==24:requirements.append('numba=='+importlib.metadata.version('numba'))
    (dest/'requirements.txt').write_text('\n'.join(requirements)+'\n')
    (dest/'README.md').write_text(f'''# {TITLES[task]} · {count} new trajectories

The user approved the diagnostic for this group. This directory contains newly collected trajectories, excluding the diagnostic. Each receives automatic validation and is not marked as individually reviewed by the user. See manifest.json and portability_check.json for the current relocation checks.

Open acceptance_index.html to play the complete five-view videos. HDF5 contains actions, proprioception, timestamps, separate-camera references, and separate privileged audit data. Control contract: {contract}. Frame t depicts pre-action state s[t]; the terminal state is stored separately.

Install requirements.txt, then run:

    python replay.py --list
    python replay.py --check
    python replay.py --action-replay --demo 1
    python replay.py --render-check --demo 1

For headless execution, set MUJOCO_GL=egl. Runtime uses only packaged scenes, assets, and scripts; provenance records the original development sources. Contact and task checks retain the established standards. See provenance for penetration residuals, feedback evidence, replay errors, and video checks. Assets are synthetic. Special cleaning, threading, and material processes use each task's declared simulation approximations. No real-world or visual-policy performance is claimed. Not uploaded to the cloud.
''')
    html='''<!doctype html><meta charset="utf-8"><title>Acceptance videos</title><style>body{max-width:1500px;margin:30px auto;font:17px system-ui;background:#f6f5f1;color:#26352e}video{width:100%;background:#151515}select{font:inherit;margin:15px 0}a{color:#285448}</style><h1>__TITLE__</h1><select id="choose"></select><video id="video" controls playsinline preload="metadata"></video><p id="detail"></p><p><a href="README.md">Instructions</a> · <a href="manifest.json">Manifest</a></p><script>const entries=__DATA__,s=document.getElementById('choose'),v=document.getElementById('video');entries.forEach((e,i)=>s.add(new Option('Episode '+e.index,i)));function show(){const e=entries[+s.value];v.src=e.video;document.getElementById('detail').textContent=e.duration_s+' s | 20 fps | five synchronized views | real time';}s.onchange=show;show();</script>'''
    (dest/'acceptance_index.html').write_text(html.replace('__TITLE__',TITLES[task]).replace('__DATA__',json.dumps(entries,ensure_ascii=False)))
    seal(dest);print('PACKAGE_AWAITING_PORTABILITY',dest,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',type=int,choices=NAMES,required=True);p.add_argument('--count',type=int,default=50)
    a=p.parse_args();package(a.task,a.count)
