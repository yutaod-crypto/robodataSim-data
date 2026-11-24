"""Read-only current canonical training audit; preserve earlier full video audits."""
import os
os.environ.setdefault('HF_HUB_OFFLINE', '1')
os.environ.setdefault('HF_HOME', '/tmp/lerobot_training_smoke_cache')
import sys, json, hashlib, traceback, datetime
from pathlib import Path
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import h5py, mujoco

ROOT = Path('/home/yutao-deng/robosuite')
OUT = Path('/home/yutao-deng/Downloads/tempo-publication-20261124/numeric-audit.json')
sys.path.insert(0, str(ROOT/'custom_tasks/lerobot_pipeline'))
from expansion_registry import TASKS
import copy
TASKS=copy.deepcopy(TASKS)
for task,spec in TASKS.items():
    ready=json.loads((Path('/home/yutao-deng/Downloads/trajectory-tempo-20261120')/(task+'-staged-ready.json')).read_text())
    spec['source']=ready['source'];spec['output']=str(OUT.parent/'release'/task)
CAMERAS = ['observation.images.'+c for c in ['robot0_eye_in_hand', 'wrist_lower', 'ego']]

def check(task, spec):
    root = ROOT/spec['output']
    info = json.loads((root/'meta/info.json').read_text())
    manifest = json.loads((root/'provenance/conversion.json').read_text())
    stats = json.loads((root/'meta/stats.json').read_text())
    features = info['features']
    assert info['codebase_version'] == 'v3.0' and info['fps'] == 20
    assert info['total_episodes'] == len(manifest['episodes']) == 50
    assert {k for k,v in features.items() if v['dtype']=='video'} == set(CAMERAS)
    for key in CAMERAS:
        assert features[key]['shape'] == [360,480,3]
        for field in ('min','max','mean','std'):
            a = np.asarray(stats[key][field])
            assert a.shape == (3,1,1) and np.isfinite(a).all(), (key,field)
        assert np.all(np.asarray(stats[key]['std']) > 0)
        assert np.all(np.asarray(stats[key]['min']) >= 0)
        assert np.all(np.asarray(stats[key]['max']) <= 1)
    for key, values in stats.items():
        for field, value in values.items():
            assert np.isfinite(np.asarray(value)).all(), (key,field)
    action_dim = 7 if spec['control']=='osc_pose' else 8
    assert features['action']['shape'] == [action_dim]
    assert manifest['action_semantics'] == spec['control']
    controller = json.loads((root/'provenance/controller.json').read_text())['body_parts']
    arm = controller.get('right') or controller.get('arms',{}).get('right')
    assert arm['type'] == ('OSC_POSE' if action_dim==7 else 'JOINT_POSITION')
    assert arm['input_type'] == ('delta' if action_dim==7 else 'absolute')
    files = sorted((root/'data').rglob('*.parquet'))
    table = pq.read_table(files)
    assert set(table.column_names) == set(features)-set(CAMERAS)
    assert len(table) == info['total_frames']
    arrays = {}
    for key in table.column_names:
        field = table.schema.field(key).type
        scalar = field.value_type if pa.types.is_list(field) or pa.types.is_fixed_size_list(field) else field
        assert scalar == pa.from_numpy_dtype(features[key]['dtype']), (key,scalar)
        a = np.asarray(table[key].to_pylist(), dtype=features[key]['dtype'])
        if a.ndim==1: a=a[:,None]
        assert list(a.shape[1:]) == features[key]['shape'] and np.isfinite(a).all(), key
        arrays[key]=a
        a64=a.astype(np.float64)
        for name, value in [('min',a64.min(0)),('max',a64.max(0)),('mean',a64.mean(0)),('std',a64.std(0))]:
            np.testing.assert_allclose(stats[key][name],value,rtol=1e-4,atol=1e-5,err_msg=key+'/'+name)
        assert stats[key]['count']==[len(table)]
    np.testing.assert_array_equal(arrays['index'][:,0],np.arange(len(table)))
    file_indices = {str(p.relative_to(root)):pq.read_table(p, columns=['index'])['index'].to_numpy() for p in files}
    episodes=sorted(pq.read_table(sorted((root/'meta/episodes').rglob('*.parquet'))).to_pylist(),key=lambda e:e['episode_index'])
    assert [e['episode_index'] for e in episodes]==list(range(50))
    tasks=pq.read_table(root/'meta/tasks.parquet').to_pandas()
    task_map={int(row['task_index']):str(label) for label,row in tasks.iterrows()}
    assert len(task_map)==info['total_tasks']
    with (ROOT/spec['source']).open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==manifest['source_sha256']
    start=0
    with h5py.File(ROOT/spec['source']) as source:
        for ei,(ep,meta) in enumerate(zip(manifest['episodes'],episodes)):
            n=ep['frames']; stop=start+n; sl=slice(start,stop)
            assert meta['length']==n and meta['dataset_from_index']==start and meta['dataset_to_index']==stop
            path=info['data_path'].format(chunk_index=meta['data/chunk_index'],file_index=meta['data/file_index'])
            assert np.isin(np.arange(start,stop),file_indices[path]).all()
            np.testing.assert_array_equal(arrays['timestamp'][sl,0],(np.arange(n)/20).astype(np.float32))
            np.testing.assert_array_equal(arrays['frame_index'][sl,0],np.arange(n))
            np.testing.assert_array_equal(arrays['episode_index'][sl,0],np.full(n,ei))
            instruction=ep.get('instruction',manifest['instruction'])
            assert instruction and meta['tasks']==[instruction]
            assert all(task_map[int(t)]==instruction for t in np.unique(arrays['task_index'][sl]))
            for key in arrays:
                a=arrays[key][sl].astype(np.float64)
                for name,value in [('min',a.min(0)),('max',a.max(0)),('mean',a.mean(0)),('std',a.std(0))]:
                    np.testing.assert_allclose(meta[f'stats/{key}/{name}'],value,rtol=1e-4,atol=1e-5,err_msg=f'{ei}/{key}/{name}')
                assert meta[f'stats/{key}/count']==[n]
            g=source['data'][ep['source_demo']]
            assert len(g['actions'])==n and len(g['states'])>=n
            model=mujoco.MjModel.from_xml_string(g.attrs.get('model_file',g.attrs.get('model_xml')))
            states=g['states'][:n]
            np.testing.assert_array_equal(arrays['action'][sl],g['actions'][:n].astype(np.float32))
            np.testing.assert_array_equal(arrays['observation.state'][sl],states[:,1+np.asarray(ep['qpos_indices'])].astype(np.float32))
            np.testing.assert_array_equal(arrays['observation.velocity'][sl],states[:,1+model.nq+np.asarray(ep['qvel_indices'])].astype(np.float32))
            for key in CAMERAS:
                prefix='videos/'+key+'/'
                assert meta[prefix+'from_timestamp']==0
                assert abs(meta[prefix+'to_timestamp']-n/20)<1e-4
            start=stop
    assert start==len(table)
    image_report=json.loads((root/'image_statistics_validation.json').read_text())
    assert image_report['passed'] and image_report['episodes']==50
    old_report=root/'validation.json'
    previous=json.loads(old_report.read_text())
    assert previous['passed'] and previous['frames']==len(table)
    return {'task':task,'passed':True,'episodes':50,'frames':len(table),'action_dimension':action_dim,'action_semantics':spec['control'],
            'all_numeric_rows_and_episode_statistics_verified':True,'source_sha256_verified':True,'all_source_actions_states_velocities_match':True,
            'schema_dtypes_shapes_and_indices_verified':True,'instructions_and_file_references_verified':True,'three_camera_timestamps_match':True,
            'image_statistics_finite_and_nonzero_std':True,'existing_image_statistics_validation':str(root/'image_statistics_validation.json'),
            'previous_complete_video_decode_report':str(old_report),'previous_decoded_video_frames':previous['decoded_video_frames'],
            'splits':info['splits']}

report={'started_at':datetime.datetime.now(datetime.timezone.utc).isoformat(),'scope':'Fresh all-row numeric/source/metadata audit. Image statistic recomputation and complete video decode are prior reports, not rerun here. Fresh all-video header/first-frame checks and fresh ACT optimization checks are separate companion reports.','tasks':[],'training_data_modified':False}
if '--resume' in sys.argv and OUT.exists():
    report=json.loads(OUT.read_text())
    report['tasks']=[row for row in report['tasks'] if row['passed']]
completed={row['task'] for row in report['tasks']}
for task,spec in TASKS.items():
    if task in completed: continue
    try: result=check(task,spec)
    except Exception as exc: result={'task':task,'passed':False,'error':str(exc),'traceback':traceback.format_exc()}
    report['tasks'].append(result)
    report['complete']=len(report['tasks'])==len(TASKS)
    report['passed']=report['complete'] and all(r['passed'] for r in report['tasks'])
    OUT.write_text(json.dumps(report,indent=2)+'\n')
    print(task,'PASS' if result['passed'] else result['traceback'],flush=True)
