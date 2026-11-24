"""Create independent metadata copies; hardlink immutable recordings, never edit links."""
from pathlib import Path
import json,os,shutil,sys,hashlib
import numpy as np,pyarrow as pa,pyarrow.parquet as pq
OUT=Path(__file__).parent;WORK=Path('/home/yutao-deng/Downloads/trajectory-tempo-20261120')
rows=[]
for ready_path in sorted(WORK.glob('*-staged-ready.json')):
 ready=json.loads(ready_path.read_text());task=ready['task'];src=Path(ready['staged_export']);dst=OUT/'release'/task
 if True:
  def cp(a,b):
   p=Path(a)
   if p.suffix=='.mp4' or 'data' in p.relative_to(src).parts:(None if Path(b).exists() else os.symlink(a,b))
   else:shutil.copy2(a,b)
  shutil.copytree(src,dst,dirs_exist_ok=True,copy_function=cp,ignore=shutil.ignore_patterns('__pycache__'))
 info=json.loads((dst/'meta/info.json').read_text());stats=json.loads((dst/'meta/stats.json').read_text())
 controller=dst/'provenance/controller.json'
 if not controller.exists():
  choices=sorted((src/'provenance').rglob('controller.json'),key=lambda p:len(p.parts));assert choices
  assert len({p.read_bytes() for p in choices})==1,'Conflicting controller evidence'
  shutil.copy2(choices[0],controller)
 table=pq.read_table(sorted((dst/'data').rglob('*.parquet')))
 arrays={k:np.asarray(table[k].to_pylist(),dtype=np.float64).reshape(len(table),-1) for k in table.column_names}
 def compute(a):
  return dict(min=a.min(0).tolist(),max=a.max(0).tolist(),mean=a.mean(0).tolist(),std=a.std(0).tolist(),count=[len(a)])
 changes=[]
 for k,a in arrays.items():
  new=compute(a)
  if stats[k]!=new:changes.append(k)
  stats[k]=new
 (dst/'meta/stats.json').write_text(json.dumps(stats,indent=2)+'\n')
 for p in sorted((dst/'meta/episodes').rglob('*.parquet')):
  old=pq.read_table(p);ep_rows=old.to_pylist()
  for ep in ep_rows:
   sl=slice(ep['dataset_from_index'],ep['dataset_to_index'])
   for k,a in arrays.items():
    for field,value in compute(a[sl]).items():ep[f'stats/{k}/{field}']=value
  pq.write_table(pa.Table.from_pylist(ep_rows,schema=old.schema),p,compression='snappy')
 report=dict(task=task,original_export=str(src),source=ready['source'],release_export=str(dst),numeric_statistics_recomputed_float64_from_all_rows=True,changed_global_numeric_features=changes,controller_metadata_restored_from_prior_provenance=not (src/'provenance/controller.json').exists(),actions_states_videos_unchanged=True)
 (dst/'provenance/publication_metadata_repair.json').write_text(json.dumps(report,indent=2)+'\n');rows.append(report)
 (OUT/'release-manifest.json').write_text(json.dumps(rows,indent=2)+'\n');print(task,'READY',flush=True)
