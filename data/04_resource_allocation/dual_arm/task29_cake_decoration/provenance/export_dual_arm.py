"""Export accepted dual-arm HDF5s to LeRobot v3, without simulation or source edits.
Run with --inventory source_inventory.json --cameras camera_stream_inventory.json
--output NEW_OUTPUT --work WORK; optional --tasks 5 6, --workers 4.
"""
from __future__ import annotations
import argparse, hashlib, json, math, os, shutil, subprocess, time
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import h5py, mujoco, pyarrow as pa, pyarrow.parquet as pq, pandas as pd, cv2, av
os.environ.setdefault('HF_HUB_OFFLINE','1')
CAMERAS=['overview','robot0_eye_in_hand','robot0_wrist_lower','robot1_eye_in_hand','robot1_wrist_lower']
MAP={'overview_five':'overview','robot0_eye_in_hand':'robot0_eye_in_hand','wrist_lower':'robot0_wrist_lower','robot0_wrist_lower':'robot0_wrist_lower','robot1_eye_in_hand':'robot1_eye_in_hand','robot1_wrist_lower':'robot1_wrist_lower'}
CATEGORY={'01_conditional':'01_conditional','02_memory':'02_memory','03_branch':'03_branching','04_resource':'04_resource_allocation','05_sequence':'05_ordering'}
JOINTS=sum(([f'robot{a}_joint{i}' for i in range(1,8)]+[f'gripper{a}_right_finger_joint{i}' for i in (1,2)] for a in (0,1)),[])
QUANTILES=[.01,.10,.50,.90,.99]
def js(p,x):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(x,ensure_ascii=False,indent=2,default=lambda v:v.tolist() if hasattr(v,'tolist') else str(v))+'\n');t.replace(p)
def sha(p):
 h=hashlib.sha256()
 with open(p,'rb') as f:
  for b in iter(lambda:f.read(8*1024*1024),b''):h.update(b)
 return h.hexdigest()
def feature(names):return {'dtype':'float32','shape':[len(names)],'names':names}
def stats(v):
 v=np.asarray(v,dtype=np.float64)
 if v.ndim==1:v=v[:,None]
 assert np.isfinite(v).all()
 r={k:fn(v,axis=0) for k,fn in [('min',np.min),('max',np.max),('mean',np.mean),('std',np.std)]};r['count']=np.array([len(v)])
 r.update({f'q{int(q*100):02d}':z for q,z in zip(QUANTILES,np.quantile(v,QUANTILES,axis=0))});return r

def histogram_stats(hist,frames):
 values=np.arange(256)/255.;n=hist.sum(axis=1);mean=(hist*values).sum(axis=1)/n
 r={'min':np.array([np.flatnonzero(h)[0]/255 for h in hist]),'max':np.array([np.flatnonzero(h)[-1]/255 for h in hist]),'mean':mean,'std':np.sqrt(np.maximum(0,(hist*values**2).sum(axis=1)/n-mean**2))}
 for q in QUANTILES:r[f'q{int(q*100):02d}']=np.array([np.searchsorted(np.cumsum(h),q*nn)/255 for h,nn in zip(hist,n)])
 r={k:v[:,None,None] for k,v in r.items()};r['count']=np.array([frames]);return r

def sample_video(path,n,thumb):
 # Sixteen evenly spaced frames, including boundaries; RGB 160x120 for stats.
 cap=cv2.VideoCapture(str(path));assert cap.isOpened(),path
 assert int(cap.get(cv2.CAP_PROP_FRAME_COUNT))==n,(path,cap.get(7),n)
 assert (int(cap.get(3)),int(cap.get(4)))==(480,360)
 ids=np.unique(np.linspace(0,n-1,16).round().astype(int));hist=np.zeros((3,256),np.int64)
 for i in ids:
  cap.set(cv2.CAP_PROP_POS_FRAMES,int(i));ok,frame=cap.read();assert ok,(path,i)
  if i==0:
   thumb.parent.mkdir(parents=True,exist_ok=True);assert cv2.imwrite(str(thumb),frame)
  rgb=cv2.cvtColor(cv2.resize(frame,(160,120),interpolation=cv2.INTER_AREA),cv2.COLOR_BGR2RGB)
  for c in range(3):hist[c]+=np.bincount(rgb[:,:,c].ravel(),minlength=256)
 cap.release();return hist,len(ids),ids.tolist()

def video_job(job):
 source,target,n,fps,indices,thumb=job;source=Path(source);target=Path(target)
 target.parent.mkdir(parents=True,exist_ok=True)
 with av.open(str(source)) as c:
  s=c.streams.video[0];source_n=s.frames;source_fps=float(s.average_rate)
  assert s.width==480 and s.height==360
 assert source_n==len(indices),(source,source_n,len(indices))
 if fps==60:
  assert source_fps==15 and np.array_equal(indices,np.arange(source_n)*4)
  if not target.exists():
   tmp=target.with_suffix('.tmp.mp4')
   # Four exact temporal repeats of each decoded source frame; no future frame lookahead.
   ffmpeg=shutil.which('ffmpeg') or str(Path(os.sys.executable).with_name('ffmpeg'))
   subprocess.run([ffmpeg,'-hide_banner','-loglevel','error','-y','-threads','1','-i',str(source),'-an','-vf','fps=60:start_time=0:round=up','-r','60','-frames:v',str(n),'-c:v','libx264','-preset','ultrafast','-crf','18','-pix_fmt','yuv420p','-threads','1','-movflags','+faststart',str(tmp)],check=True)
   tmp.replace(target)
 else:
  assert source_fps==fps and source_n==n and np.array_equal(indices,np.arange(n))
  if not target.exists():shutil.copy2(source,target)
 hist,count,ids=sample_video(target,n,Path(thumb))
 with av.open(str(target)) as c:
  s=c.streams.video[0];assert float(s.average_rate)==fps
  codec=s.codec_context.name;pix_fmt=s.codec_context.format.name
 result={'source':str(source),'source_sha256':sha(source),'sha256':sha(target),'bytes':target.stat().st_size,'frames':n,'capture_fps':source_fps,'stored_fps':fps,'codec':codec,'pix_fmt':pix_fmt,'sampled_indices':ids,'source_frames':source_n}
 if fps!=60:assert result['source_sha256']==result['sha256']
 return result,hist,count

def get_names(m,g,manifest,number,dim):
 if dim==14:return [f'robot{a}_{n}' for a in (0,1) for n in ['delta_x','delta_y','delta_z','delta_rot_x','delta_rot_y','delta_rot_z','gripper']]
 if number==29:return JOINTS
 names=manifest.get('action_actuators')
 if 'action_names' in g:names=g['action_names'].asstr()[:].tolist()
 if names is None:names=[m.actuator(i).name for i in range(m.nu)]
 if dim==36:names=names+['probe_enabled','probe_robot_index']+[f'probe_position_{v}' for v in 'xyz']+[f'probe_rotation_{r}{c}' for r in range(3) for c in range(3)]+[f'probe_axis_{v}' for v in 'xyz']+['probe_force_magnitude']
 if dim==19:names=names+['contact_limit_mode']
 assert len(names)==dim,(number,names,dim)
 return names

def copy_evidence(source,dest,e):
 paths=set()
 for k,v in e.items():
  if ('qa' in k or 'condition'==k) and isinstance(v,str) and (source/v).is_file():paths.add(source/v)
 for base in [source/'provenance'/e['demo_id']]:
  if base.exists():
   for p in base.glob('*.json'):
    if any(t in p.name for t in ('qa','audit','validation','calibration','camera','replay')):paths.add(p)
 for p in (source/'provenance').glob(e['demo_id']+'_*qa.json'):paths.add(p)
 for p in sorted(paths):
  rel=p.relative_to(source);target=dest/'provenance/source_evidence'/rel;target.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,target)
 return [str(p.relative_to(source)) for p in sorted(paths)]

def export_task(job):
 x,cameras,output,work=job;source=Path(x['source']);number=x['number'];output=Path(output);work=Path(work)
 dest=output/'data'/CATEGORY[source.parent.name]/'dual_arm'/x['task'];done=work/f'{x["task"]}_complete.json'
 if done.exists():return json.loads(done.read_text())
 dest.mkdir(parents=True,exist_ok=True);manifest=json.loads((source/'manifest.json').read_text());episodes=manifest['episodes'];assert len(episodes)==50
 fps=60 if number==29 else 20;streams={}
 for s in cameras['all_streams']:
  if s['camera'] in MAP:streams.setdefault(s['demo_id'],{})[MAP[s['camera']]]=s['resolved']
 numeric=[];rows=[];conversion=[];video_hist={c:np.zeros((3,256),np.int64) for c in CAMERAS};video_samples={c:0 for c in CAMERAS};offset=0;all_features=None
 hdf=source/x['dataset'];assert number!=28 or hdf.name=='successes_training.hdf5'
 from concurrent.futures import ThreadPoolExecutor
 with h5py.File(hdf,'r') as f, ThreadPoolExecutor(max_workers=5) as pool:
  for ei,e in enumerate(episodes):
   g=f['data'][e['demo_id']];actions=g['actions'][:].astype(np.float32);n=len(actions)
   model=mujoco.MjModel.from_xml_path(str(source/e['scene']));qids=[int(model.joint(j).qposadr[0]) for j in JOINTS];vids=[int(model.joint(j).dofadr[0]) for j in JOINTS]
   sk='states' if 'states' in g else 'privileged/states';saved=g[sk][:n];assert saved.shape[1]==1+model.nq+model.nv+model.na,(x['task'],saved.shape,model.nq,model.nv)
   state=saved[:,np.array(qids)+1].astype(np.float32);velocity=saved[:,np.array(vids)+1+model.nq].astype(np.float32)
   pk='obs/proprio' if 'obs/proprio' in g else 'observations/proprio';proprio=g[pk][:].astype(np.float32)
   tk='obs/timestamp' if 'obs/timestamp' in g else 'timestamps';ts=g[tk][:];normalized=ts-ts[0]
   assert np.allclose(normalized,np.arange(n)/fps,rtol=0,atol=2e-5),(number,e['demo_id'],'timestamps')
   # The archived state time may have a nonzero simulation origin.
   assert np.allclose(saved[:,0]-saved[0,0],normalized,rtol=0,atol=3e-4),(number,e['demo_id'],'state timestamps')
   language=g['language_instruction'].asstr()[()];assert isinstance(language,str) and language.strip()
   if not rows:tasks=[]
   if language not in tasks:tasks.append(language)
   ti=tasks.index(language)
   names=get_names(model,g,manifest,number,actions.shape[1])
   pn=sum((([f'robot{a}_joint{i}' for i in range(1,8)] if proprio.shape[1]==32 else [])+[f'robot{a}_eef_{v}' for v in ['x','y','z','qx','qy','qz','qw']]+[f'gripper{a}_finger{i}' for i in (1,2)] for a in (0,1)),[])
   feats={'observation.state':feature(JOINTS),'observation.velocity':feature(JOINTS),'action':feature(names),'observation.source_proprio':feature(pn)}
   arrays={'observation.state':state,'observation.velocity':velocity,'action':actions,'observation.source_proprio':proprio,'timestamp':(np.arange(n)/fps).astype(np.float32),'frame_index':np.arange(n,dtype=np.int64),'episode_index':np.full(n,ei,dtype=np.int64),'index':np.arange(offset,offset+n,dtype=np.int64),'task_index':np.full(n,ti,dtype=np.int64)}
   for k in ['timestamp','frame_index','episode_index','index','task_index']:feats[k]={'dtype':'float32' if k=='timestamp' else 'int64','shape':[1],'names':None}
   assert all(np.isfinite(a).all() and len(a)==n for a in arrays.values())
   if number!=13:
    orig_joint=proprio[:,list(range(7))+[14,15]+list(range(16,23))+[30,31]]
    np.testing.assert_allclose(state,orig_joint,atol=2e-6,rtol=0)
   p=dest/f'data/chunk-000/file-{ei:03d}.parquet';p.parent.mkdir(parents=True,exist_ok=True)
   table=pa.table({k:pa.array(a.tolist(),type=pa.list_(pa.float32())) if a.ndim==2 else pa.array(a) for k,a in arrays.items()});pq.write_table(table,p,compression='zstd',row_group_size=10000)
   reread=pq.read_table(p)
   for k,a in arrays.items():np.testing.assert_array_equal(np.asarray(reread[k].to_pylist(),dtype=a.dtype),a)
   episode_stats={k:stats(a) for k,a in arrays.items()}
   indices=g['video_state_indices'][:] if 'video_state_indices' in g else np.arange(n)
   assert set(streams[e['demo_id']])==set(CAMERAS)
   jobs=[(streams[e['demo_id']][c],dest/f'videos/observation.images.{c}/chunk-000/file-{ei:03d}.mp4',n,fps,indices,dest/f'review/thumbnails/episode_{ei:03d}_{c}.jpg') for c in CAMERAS]
   results=list(pool.map(video_job,jobs));video_result={}
   row={'episode_index':ei,'tasks':[language],'length':n,'data/chunk_index':0,'data/file_index':ei,'dataset_from_index':offset,'dataset_to_index':offset+n,'meta/episodes/chunk_index':0,'meta/episodes/file_index':0}
   for c,(vr,hist,count) in zip(CAMERAS,results):
    vk='observation.images.'+c;video_result[c]=vr;video_hist[c]+=hist;video_samples[c]+=count;episode_stats[vk]=histogram_stats(hist,count)
    for k,v in {'chunk_index':0,'file_index':ei,'from_timestamp':0.,'to_timestamp':n/fps}.items():row[f'videos/{vk}/{k}']=v
    feats[vk]={'dtype':'video','shape':[360,480,3],'names':['height','width','channels'],'info':{'video.height':360,'video.width':480,'video.codec':'h264','video.pix_fmt':vr['pix_fmt'],'video.is_depth_map':False,'video.fps':fps,'video.channels':3,'has_audio':False}}
   for k,s in episode_stats.items():
    for stat,v in s.items():row[f'stats/{k}/{stat}']=v.tolist()
   if all_features is not None:assert all_features==feats
   all_features=feats;rows.append(row);numeric.append(arrays)
   proof=copy_evidence(source,dest,e)
   rec={'episode_index':ei,'source_demo':e['demo_id'],'frames':n,'source_state_key':sk,'source_proprio_key':pk,'qpos_indices':qids,'qvel_indices':vids,'nq':model.nq,'nv':model.nv,'source_scene':e['scene'],'source_scene_sha256':sha(source/e['scene']),'source_timestamp_origin':float(ts[0]),'source_state_time_origin':float(saved[0,0]),'action_sha256_float32':hashlib.sha256(actions.tobytes()).hexdigest(),'source_episode':e,'source_evidence':proof,'videos':video_result}
   if number==29:
    rec['video_alignment']={'rule':'output frame t uses source frame max(k: video_state_indices[k] <= t); no interpolation; terminal image after final action is not used','source_state_indices':indices.tolist(),'output_to_source_frame':np.searchsorted(indices,np.arange(n),side='right').__sub__(1).tolist()}
   conversion.append(rec);offset+=n
   js(work/f'{x["task"]}_progress.json',{'episodes':ei+1,'total':50,'frames':offset,'updated':time.time()})
   if (ei+1)%5==0:print(f'{x["task"]} {ei+1}/50',flush=True)
 (dest/'meta/episodes/chunk-000').mkdir(parents=True,exist_ok=True);pq.write_table(pa.Table.from_pylist(rows),dest/'meta/episodes/chunk-000/file-000.parquet',compression='zstd')
 df=pd.DataFrame({'task_index':np.arange(len(tasks),dtype=np.int64)},index=tasks);df.to_parquet(dest/'meta/tasks.parquet')
 fullstats={k:stats(np.concatenate([a[k] for a in numeric])) for k in numeric[0]}
 for c in CAMERAS:fullstats['observation.images.'+c]=histogram_stats(video_hist[c],video_samples[c])
 js(dest/'meta/stats.json',fullstats)
 info={'codebase_version':'v3.0','robot_type':'dual_panda_'+('osc_pose' if number in (5,13) else 'kinematic_joint_position' if number==29 else 'joint_position'),'total_episodes':50,'total_frames':offset,'total_tasks':len(tasks),'chunks_size':1000,'data_files_size_in_mb':100,'video_files_size_in_mb':200,'fps':fps,'splits':{'train':'0:50'},'data_path':'data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet','video_path':'videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4','features':all_features}
 js(dest/'meta/info.json',info)
 js(dest/'provenance/controller.json',{'action_contract':manifest.get('action_contract'),'action_names':names,'action_dimension':len(names),'observation_joint_order':JOINTS,'joint_units':['rad']*7+['m']*2+['rad']*7+['m']*2,'velocity_units':['rad/s']*7+['m/s']*2+['rad/s']*7+['m/s']*2,'velocity_source':'finite difference kinematic qvel' if number==29 else 'saved simulation qvel','extra_action_parameters':'After18actuator targets: enabled, robot index, xyz position, row-major3x3rotation, xyz axis, force magnitude; see source_code/table_edge_lamp_validation.py advance().' if number==22 else None,'dynamic_action_replay_verified_by_this_export':False})
 js(dest/'provenance/source_contract.json',{'source_manifest':manifest,'export_observation_state':'18 robot joint/finger positions; original policy proprio is preserved separately as observation.source_proprio','policy_permission':'Archival conversion does not expand benchmark policy permissions. Use the original whitelist/proprio/image sampling for the original benchmark. Five-camera joint-state training is a separately declared observation track.','source_hdf5':str(hdf),'omitted_from_lerobot':'Full simulation state, particles, contacts, monitor internals and auxiliary grip requests remain in the original portable source package; this package is not a simulator replay replacement.','source_replay_entrypoint':'replay.py in original source package','original_package':str(source)})
 calibration={}
 for cfile in sorted(source.rglob('*calibration*.json'))+sorted(source.glob('*camera*.json')):
  calibration[str(cfile.relative_to(source))]=json.loads(cfile.read_text())
 js(dest/'provenance/camera_calibration.json',{'mapping':MAP,'output_resolution':[480,360],'source_records':calibration,'note':'Use matching source camera and episode record. Intrinsics recorded at 960x720 for overview must be scaled by 0.5 to 480x360. Missing parameters are unknown; not inferred from unrelated cameras.'})
 # Preserve compact source control/replay helpers under provenance for semantic review.
 control_dir=dest/'provenance/source_code';control_dir.mkdir(exist_ok=True)
 for p in list(source.glob('*.py'))+list((source/'provenance/source').glob('*.py')):
  if '__pycache__' in p.parts:continue
  rel=p.relative_to(source);q=control_dir/rel;q.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(p,q)
 js(dest/'provenance/conversion.json',{'format':'LeRobot v3.0; reference lerobot 0.4.4','reference_repository':'yutaod-crypto/robodataSim-data','reference_commit':'852444b2fb65cc7158a7f479c66f45c639dcc8de','source_hdf5':str(hdf),'source_hdf5_sha256':sha(hdf),'source_manifest_sha256':sha(source/'manifest.json'),'camera_mapping':MAP,'observation_alignment':'pre-action','numeric_conversion':'float32 cast, original order; timestamps normalized to episode origin','source_proprio_preserved':True,'image_statistics':'16 uniformly spaced frames per episode/camera including boundaries; area resize to160x120; RGB normalized0..1; exact 256-bin quantiles of sampled pixels; count=sampled frames','numeric_statistics':'all exported rows; float64 population moments; exact numpy quantiles','video_conversion':'19 tasks byte-identical copies; cake15Hz held causally at60Hz, H264 CRF18' ,'new_behavior_or_physics_generation':False,'episodes':conversion})
 shutil.copy2(__file__,dest/'provenance/export_dual_arm.py')
 result={'task':x['task'],'number':number,'title':x.get('task_name_cn') or manifest.get('task_name_cn') or manifest.get('task_name'),'path':str(dest.relative_to(output)),'episodes':50,'frames':offset,'fps':fps,'action_dim':len(names),'videos':250,'conversion_pass':True}
 js(done,result);return result

def main():
 p=argparse.ArgumentParser();p.add_argument('--inventory',type=Path,required=True);p.add_argument('--cameras',type=Path,required=True);p.add_argument('--output',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--tasks',nargs='*',type=int);p.add_argument('--workers',type=int,default=4);a=p.parse_args()
 xs=json.loads(a.inventory.read_text());cs={x['task']:x for x in json.loads(a.cameras.read_text())};a.work.mkdir(parents=True,exist_ok=True)
 jobs=[(x,cs[x['task']],str(a.output),str(a.work)) for x in xs if not a.tasks or x['number'] in a.tasks]
 with ProcessPoolExecutor(max_workers=a.workers) as pool:
  for r in pool.map(export_task,jobs):print(json.dumps(r,ensure_ascii=False),flush=True)
if __name__=='__main__':main()
