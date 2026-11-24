"""Recompute decoded RGB statistics with floating-point accumulation.

LeRobot 0.4.4's uint8 input path can overflow when squaring pixel values. Use its
sampling and statistic shapes. Accumulate exact uint8 channel histograms and
compute moments in float64; independently compare against direct float64 pixel
sums and squared sums. Quantiles use NumPy's linear rank interpolation exactly.
"""
import sys,json
from pathlib import Path
import av,numpy as np,pyarrow as pa,pyarrow.parquet as pq
from lerobot.datasets.compute_stats import sample_indices,auto_downsample_height_width,get_feature_stats,aggregate_stats

def save(p,v):
 t=p.with_suffix(p.suffix+'.tmp');t.write_text(json.dumps(v,indent=2)+'\n');t.replace(p)
def recompute(root,limit=None):
 root=Path(root);info=json.loads((root/'meta/info.json').read_text());keys=[k for k,v in info['features'].items() if v['dtype']=='video']
 cache=root/'provenance/image_statistics_repair';cache.mkdir(parents=True,exist_ok=True)
 paths=sorted((root/'meta/episodes').rglob('*.parquet'));rows=pq.read_table(paths).to_pylist();rows.sort(key=lambda e:e['episode_index']);allstats=[]
 for row in rows[:limit]:
  ep=row['episode_index'];report=cache/f'episode_{ep:03d}.json'
  if report.exists() and json.loads(report.read_text()).get('method_version')==2:
   stats=json.loads(report.read_text())['statistics']
  else:
   stats={}
   for key in keys:
    prefix='videos/'+key+'/';assert row[prefix+'from_timestamp']==0
    path=root/info['video_path'].format(video_key=key,chunk_index=row[prefix+'chunk_index'],file_index=row[prefix+'file_index'])
    wanted=set(sample_indices(row['length']));hist=np.zeros((3,256),dtype=np.int64);raw_sum=np.zeros(3);raw_sq=np.zeros(3);pixels=0;sample_count=0;count=0
    with av.open(str(path)) as c:
     for i,frame in enumerate(c.decode(video=0)):
      if i in wanted:
       a=auto_downsample_height_width(frame.to_ndarray(format='rgb24').transpose(2,0,1)).reshape(3,-1)
       for channel in range(3):hist[channel]+=np.bincount(a[channel],minlength=256)
       f=a.astype(np.float64);raw_sum+=f.sum(axis=1);raw_sq+=np.square(f).sum(axis=1);pixels+=a.shape[1];sample_count+=1
      count+=1
    assert count==row['length'] and sample_count==len(wanted)
    values=np.arange(256,dtype=np.float64);mean=(hist*values).sum(axis=1)/pixels
    std=np.sqrt(np.maximum(0,(hist*values**2).sum(axis=1)/pixels-mean**2))
    np.testing.assert_allclose(mean,raw_sum/pixels,rtol=1e-10,atol=1e-10)
    np.testing.assert_allclose(std,np.sqrt(np.maximum(0,raw_sq/pixels-(raw_sum/pixels)**2)),rtol=1e-10,atol=1e-10)
    nonzero=hist>0;cumulative=np.cumsum(hist,axis=1)
    def shaped(v):return (np.asarray(v,dtype=float).reshape(3,1,1)/255.).tolist()
    stats[key]={'min':shaped(np.argmax(nonzero,axis=1)),'max':shaped(255-np.argmax(nonzero[:,::-1],axis=1)),'mean':shaped(mean),'std':shaped(std),'count':[sample_count]}
    for q in [1,10,50,90,99]:
     rank=(pixels-1)*q/100.;lo=int(np.floor(rank));hi=int(np.ceil(rank));weight=rank-lo
     a=np.array([np.searchsorted(h,lo,side='right') for h in cumulative]);b=np.array([np.searchsorted(h,hi,side='right') for h in cumulative])
     stats[key]['q'+str(q).zfill(2)]=shaped(a+(b-a)*weight)
   save(report,{'episode':ep,'method_version':2,'accumulation':'float64 exact uint8 histogram with independent float64 sums','independent_mean_std_check':True,'statistics':stats})
  allstats.append({key:{k:np.array(v) for k,v in values.items()} for key,values in stats.items()})
  print('IMAGE_STATS',root.name,ep+1,'/',len(rows),'verified float64',flush=True)
 if limit and limit<len(rows):return
 for path in paths:
  old=pq.read_table(path);entries=old.to_pylist()
  for row in entries:
   for key,values in allstats[row['episode_index']].items():
    for stat,value in values.items():row[f'stats/{key}/{stat}']=value.tolist()
  new=pa.Table.from_pylist(entries,schema=old.schema);keep=[k for k in old.column_names if not k.startswith('stats/observation.images.')]
  assert old.select(keep).equals(new.select(keep),check_metadata=False);pq.write_table(new,path)
 full=json.loads((root/'meta/stats.json').read_text())
 for key,values in aggregate_stats(allstats).items():full[key]={k:v.tolist() for k,v in values.items()}
 save(root/'meta/stats.json',full)
 if (root/'visual_repair.json').exists():
  report=json.loads((root/'visual_repair.json').read_text())
  for ep in report['episodes_report']:ep['image_statistics']={key:{k:v.tolist() for k,v in values.items()} for key,values in allstats[ep['episode']].items()}
  report['image_statistics_float64_verified']=True;save(root/'visual_repair.json',report)
 save(root/'image_statistics_validation.json',{'passed':True,'episodes':len(rows),'cameras':keys,'method':__doc__,'independent_mean_std_checks':len(rows)*len(keys),'numeric_statistics_preserved':True})
if __name__=='__main__':
 import argparse
 p=argparse.ArgumentParser();p.add_argument('root',type=Path);p.add_argument('--limit',type=int);a=p.parse_args();recompute(a.root,a.limit)
