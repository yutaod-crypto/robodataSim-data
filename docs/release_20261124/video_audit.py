from pathlib import Path
import json,concurrent.futures,traceback
import av,pyarrow.parquet as pq,numpy as np
OUT=Path(__file__).parent

def probe(item):
 p,n=item
 with av.open(str(p)) as c:
  s=c.streams.video[0];assert s.width==480 and s.height==360 and s.average_rate==20
  assert s.frames==n,(p,s.frames,n)
  f=next(c.decode(s));assert abs(float(f.time))<1e-7
  assert f.to_ndarray(format='rgb24').shape==(360,480,3)
  c.seek(max(0,int(((n-1)/20-.5)/s.time_base)),stream=s,backward=True)
  last=None
  for f in c.decode(s):last=f
  assert last is not None and abs(float(last.time)-(n-1)/20)<1e-6,(p,last.time if last else None,n)
 return dict(path=str(p.relative_to(OUT/'release')),frames=n,passed=True)
report=dict(tasks=[],passed=False,scope='Fresh all-video header, first-frame and final-frame decode/timestamp checks; prior full-frame decoding retained separately.')
for root in sorted((OUT/'release').iterdir()):
 try:
  info=json.loads((root/'meta/info.json').read_text());eps=pq.read_table(sorted((root/'meta/episodes').rglob('*.parquet'))).to_pylist();keys=[k for k,v in info['features'].items() if v['dtype']=='video'];items=[]
  for ep in eps:
   for k in keys:
    pre='videos/'+k+'/';p=root/info['video_path'].format(video_key=k,chunk_index=ep[pre+'chunk_index'],file_index=ep[pre+'file_index']);items.append((p,ep['length']))
  assert len(items)==150 and len({str(x[0]) for x in items})==150
  with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:checks=list(pool.map(probe,items))
  row=dict(task=root.name,passed=True,checks=checks)
 except Exception:row=dict(task=root.name,passed=False,error=traceback.format_exc())
 report['tasks'].append(row);report['passed']=len(report['tasks'])==20 and all(x['passed'] for x in report['tasks']);(OUT/'video-audit.json').write_text(json.dumps(report,indent=2)+'\n');print(root.name,row['passed'],row.get('error',''),flush=True)
