"""Stage lossless-in-time video repair; retain all original numeric/language files.

Render saved pre-action states and full-rate appearance, never step physics.
Original canonical exports remain untouched until an independently validated
replacement is promoted. Episode reports make interrupted rendering resumable.
"""
import os
for key,value in {'MUJOCO_GL':'egl','OPENBLAS_NUM_THREADS':'1','OMP_NUM_THREADS':'1','HF_HUB_OFFLINE':'1','HF_HOME':'/home/yutao-deng/robosuite/.cache/huggingface'}.items():os.environ.setdefault(key,value)
import sys,json,hashlib,shutil,time,argparse,multiprocessing
from concurrent.futures import ProcessPoolExecutor,as_completed
from contextlib import ExitStack
from fractions import Fraction
from pathlib import Path
import av,h5py,mujoco,numpy as np,pyarrow as pa,pyarrow.parquet as pq
R=Path('/home/yutao-deng/robosuite');P=R/'custom_tasks/lerobot_pipeline';sys.path.insert(0,str(P))
from cameras import augment_xml,CAMERAS,WIDTH,HEIGHT,FPS
from frame_visuals import FrameVisuals,set_recorded_state
from recorded_renderer import RecordedRenderer
from expansion_registry import TASKS,DYNAMIC
WORK=R/'exports/lerobot/_work/2026-11-03_visual_repair'
def digest(p):
 with Path(p).open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):
 p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_suffix(p.suffix+'.tmp');tmp.write_text(json.dumps(v,indent=2)+'\n');tmp.replace(p)
def video_path(root,info,row,camera):
 key='observation.images.'+camera;prefix='videos/'+key+'/'
 assert row[prefix+'from_timestamp']==0
 return root/info['video_path'].format(video_key=key,chunk_index=row[prefix+'chunk_index'],file_index=row[prefix+'file_index'])
def render_episode(job):
 task,stage,info,row,signature=job;stage=Path(stage);ep=row['episode_index'];done=WORK/'reports'/task/f'episode_{ep:03d}.json'
 if done.exists():
  previous=json.loads(done.read_text());assert previous['signature']==signature
  assert all(digest(stage/p)==h for p,h in previous['video_sha256'].items())
  return previous
 spec=TASKS[task];start=time.monotonic()
 with h5py.File(R/spec['source']) as f:
  g=f[f'data/demo_{ep+1}'];n=len(g['actions']);states=g['states'][:n];xml=g.attrs.get('model_file',g.attrs.get('model_xml'))
  assert n==row['length'];m=mujoco.MjModel.from_xml_string(augment_xml(xml));d=mujoco.MjData(m)
  trace=R/'exports/lerobot/_work/expansion_50_visuals_v2'/task/f'demo_{ep+1}.hdf5' if task in DYNAMIC else None
  visuals=FrameVisuals(task,g,m,trace)
 opt=mujoco.MjvOption();opt.geomgroup[0]=0;checks=set([0,n//4,n//2,3*n//4,n-1]);reference={cam:{} for cam in CAMERAS}
 paths={cam:video_path(stage,info,row,cam) for cam in CAMERAS};tmp={cam:p.with_suffix('.rendering.mp4') for cam,p in paths.items()}
 with ExitStack() as stack,RecordedRenderer(m,HEIGHT,WIDTH) as renderer:
  streams={};containers={}
  for cam,path in tmp.items():
   path.parent.mkdir(parents=True,exist_ok=True)
   c=stack.enter_context(av.open(str(path),'w',options={'movflags':'+faststart'}));s=c.add_stream('libx264',rate=FPS)
   s.width=WIDTH;s.height=HEIGHT;s.pix_fmt='yuv420p';s.options={'crf':'18','preset':'fast'};s.codec_context.thread_count=2
   streams[cam]=s;containers[cam]=c
  for i,state in enumerate(states):
   set_recorded_state(m,d,state);renderer.prepare(visuals.apply(m,d,i))
   for cam in CAMERAS:
    renderer.update_scene(d,camera=cam,scene_option=opt);rgb=renderer.render().copy()
    if i in checks:reference[cam][i]=rgb
    frame=av.VideoFrame.from_ndarray(rgb,format='rgb24');frame.pts=i;frame.time_base=Fraction(1,FPS)
    for packet in streams[cam].encode(frame):containers[cam].mux(packet)
   if i%1000==0:
    save(WORK/'progress'/task/f'episode_{ep:03d}.json',{'episode':ep,'rendered':i+1,'total':n,'seconds':round(time.monotonic()-start,1)})
    print('RENDER',task,ep+1,i+1,'/',n,round(time.monotonic()-start,1),'sec',flush=True)
  for cam in CAMERAS:
   for packet in streams[cam].encode():containers[cam].mux(packet)
  rebuilds=renderer.rebuilds
 for cam in CAMERAS:tmp[cam].replace(paths[cam])
 from lerobot.datasets.compute_stats import sample_indices,auto_downsample_height_width,get_feature_stats
 wanted=set(sample_indices(n));statistics={};quality=[]
 for cam,path in paths.items():
  images=[];count=0
  with av.open(str(path)) as c:
   s=c.streams.video[0];assert s.frames==n and s.width==WIDTH and s.height==HEIGHT and float(s.average_rate)==FPS
   for i,frame in enumerate(c.decode(video=0)):
    assert abs(float(frame.pts*frame.time_base)-i/FPS)<1e-6
    if i in wanted or i in checks:
     rgb=frame.to_ndarray(format='rgb24')
     if i in wanted:images.append(auto_downsample_height_width(rgb.transpose(2,0,1)))
     if i in checks:
      delta=rgb.astype(float)-reference[cam][i].astype(float);mae=float(np.abs(delta).mean());psnr=float(10*np.log10(255**2/max(1e-12,np.mean(delta**2))))
      assert mae<5 and psnr>28,(task,ep,cam,i,mae,psnr)
      quality.append({'camera':cam,'frame':i,'mae':mae,'psnr_db':psnr})
    count+=1
  assert count==n and len(images)==len(wanted)
  stats=get_feature_stats(np.stack(images),axis=(0,2,3),keepdims=True)
  statistics['observation.images.'+cam]={k:(v if k=='count' else np.squeeze(v/255.,axis=0)).tolist() for k,v in stats.items()}
 result={'signature':signature,'episode':ep,'source_demo':f'demo_{ep+1}','frames':n,'all_video_timestamps_passed':True,'renderer_context_builds':rebuilds,'quality_checks':quality,'image_statistics':statistics,'video_sha256':{str(p.relative_to(stage)):digest(p) for p in paths.values()},'seconds':round(time.monotonic()-start,1)}
 save(done,result);print('EPISODE_READY',task,ep+1,'seconds',result['seconds'],flush=True);return result

def prepare(task):
 spec=TASKS[task];original=R/spec['output'];stage=WORK/'staged'/task
 manifest=json.loads((original/'provenance/conversion.json').read_text());assert digest(R/spec['source'])==manifest['source_sha256']
 signature=hashlib.sha256((digest(__file__)+digest(P/'recorded_renderer.py')+manifest['source_sha256']).encode()).hexdigest()
 prep=WORK/'prepared'/f'{task}.json'
 if not prep.exists():
  assert not stage.exists()
  shutil.copytree(original,stage,ignore=shutil.ignore_patterns('videos','validation.json','portability_check.json'))
  save(prep,{'signature':signature,'original':str(original),'stage':str(stage),'source_sha256':manifest['source_sha256'],'numeric_hashes':{str(p.relative_to(original)):digest(p) for p in sorted((original/'data').rglob('*.parquet'))}})
 else:assert json.loads(prep.read_text())['signature']==signature
 info=json.loads((stage/'meta/info.json').read_text());rows=pq.read_table(sorted((stage/'meta/episodes').rglob('*.parquet'))).to_pylist();rows.sort(key=lambda e:e['episode_index'])
 return stage,info,rows,signature

def finalize(task,stage,results,signature):
 original=R/TASKS[task]['output'];results.sort(key=lambda x:x['episode']);assert len(results)==50
 from lerobot.datasets.compute_stats import aggregate_stats
 image_stats=[{key:{k:np.array(v) for k,v in stats.items()} for key,stats in r['image_statistics'].items()} for r in results]
 agg=aggregate_stats(image_stats);stats=json.loads((original/'meta/stats.json').read_text())
 for key,value in agg.items():stats[key]={k:v.tolist() for k,v in value.items()}
 save(stage/'meta/stats.json',stats)
 for path in sorted((stage/'meta/episodes').rglob('*.parquet')):
  old=pq.read_table(original/path.relative_to(stage));rows=old.to_pylist()
  for row in rows:
   for key,values in results[row['episode_index']]['image_statistics'].items():
    for stat,value in values.items():
     name=f'stats/{key}/{stat}';assert name in row;row[name]=value
  new=pa.Table.from_pylist(rows,schema=old.schema)
  untouched=[k for k in old.column_names if not k.startswith('stats/observation.images.')]
  assert old.select(untouched).equals(new.select(untouched),check_metadata=False)
  pq.write_table(new,path)
 prep=json.loads((WORK/'prepared'/f'{task}.json').read_text())
 for relative,sha in prep['numeric_hashes'].items():assert digest(stage/relative)==sha==digest(original/relative)
 manifest=json.loads((stage/'provenance/conversion.json').read_text())
 manifest['video_repair']={'date':'2026-11-03','signature':signature,'reason':'NVIDIA incremental mesh upload omitted visual geometry; complete context reconstruction fixes it.','numeric_files_byte_identical':True,'saved_states_only':True,'physics_stepped':False,'image_stats':'Recomputed from decoded corrected video using official LeRobot sampling and statistics functions.','human_review':'pending; technical repair is not task acceptance'}
 save(stage/'provenance/conversion.json',manifest)
 for name in ['recorded_renderer.py','frame_visuals.py','cameras.py']:shutil.copy2(P/name,stage/'provenance'/name)
 shutil.copy2(__file__,stage/'provenance/repair_videos.py')
 save(stage/'visual_repair.json',{'task':task,'episodes':50,'cameras':list(CAMERAS),'signature':signature,'numeric_files_byte_identical':True,'episodes_report':results,'status':'rendered_awaiting_independent_validation'})
 print('STAGED',stage,flush=True)

if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('--task',required=True,choices=TASKS);p.add_argument('--workers',type=int,default=2);p.add_argument('--episodes',type=int,default=50);a=p.parse_args()
 stage,info,rows,signature=prepare(a.task);jobs=[(a.task,str(stage),info,row,signature) for row in rows[:a.episodes]]
 with ProcessPoolExecutor(max_workers=a.workers,mp_context=multiprocessing.get_context('spawn')) as pool:
  results=[f.result() for f in as_completed([pool.submit(render_episode,j) for j in jobs])]
 if a.episodes==50:finalize(a.task,stage,results,signature)
