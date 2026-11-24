"""Fresh terminal-state scoring plus exact binding to prior full action replay.
Does not claim a new full physics replay or human visual acceptance.
"""
import os,sys,json,hashlib,traceback,copy
from pathlib import Path
os.environ['PYNPUT_BACKEND']='dummy';os.environ['MUJOCO_GL']='egl'
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
ROOT=Path('/home/yutao-deng/robosuite');WORK=Path('/home/yutao-deng/Downloads/trajectory-tempo-20261120');OUT=Path(__file__).parent
sys.path[:0]=[str(WORK/'repairs_20261122/adapters/resource_precision'),str(WORK),str(ROOT)]
import numpy as np,h5py
import retime_joint as joint,retime_memory as memory,retime_resource as resource,retime_history as history,retime_water as water,retime_osc as osc

def save(p,d):
 t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item())+'\n');t.replace(p)
def digest(p):
 with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(task):
 ready=json.loads((WORK/(task+'-staged-ready.json')).read_text());source=Path(ready['source']);root=Path(ready['staged_export'])
 manifest=json.loads((root/'provenance/conversion.json').read_text())
 report=dict(task=task,scope='Fresh final-state and recorded-history success predicates; prior complete action replay bound to exact arrays and model/context',episodes=[],passed=False,human_review='pending')
 path=OUT/(task+'-success.json')
 with h5py.File(source) as f:
  for i,ep in enumerate(manifest['episodes']):
   row=dict(episode_index=i,source_demo=ep['source_demo'],passed=False)
   e=None
   try:
    g=f['data'][ep['source_demo']];attrs=dict(g.attrs);terminal=g['terminal_state'][:];xml=attrs.get('model_file',attrs.get('model_xml'))
    np.testing.assert_array_equal(terminal,ep['terminal_state'])
    proof=ROOT/ep['source_replay_validation']['evidence_path'];replay=json.loads(proof.read_text())
    assert replay==ep['source_replay_validation']['report'],'Replay provenance changed'
    assert replay['replay_passed'] and replay['metric_success'],'Prior replay/task check failed'
    recorded=ROOT/attrs['source_path'];result=json.loads((recorded.parent/'result.json').read_text())
    assert result['success'] and not result.get('reason'),'Selected attempt unsuccessful'
    with h5py.File(recorded) as raw:
     rg=raw['data/demo_1']
     assert set(g)==set(rg),'Source dataset fields differ'
     for name in g:np.testing.assert_array_equal(g[name][:],rg[name][:],err_msg=name)
     for name in ['model_file','model_xml','initial_context','final_context','final_history','history_context','volume_keys','tempo_original_recording_folder']:
      assert attrs.get(name)==rg.attrs.get(name),name+' differs from replayed attempt'
    initial=json.loads(attrs['initial_context']) if 'initial_context' in attrs else None
    final=json.loads(attrs['final_context']) if 'final_context' in attrs else None
    if task in resource.DYNAMIC:
     e=resource.make(task,source,ep['source_demo']);resource.restore(e,task,xml,terminal,final)
    elif task=='water_recovery':
     e=water.make(attrs);water.restore(e,xml,terminal,final)
     np.testing.assert_allclose([e.volume[k] for k in json.loads(attrs['volume_keys'])],g['terminal_volumes_ml'][:],rtol=0,atol=1e-10)
    elif task in joint.SUPPORTED:
     e=joint.make(task,attrs,initial);joint.restore(e,xml,terminal,final)
    elif task in ['fridge_memory','lunchbox_cleanup']:
     # Reconstruct saved history explicitly; constructors restore only reset history.
     metadata=dict(result);metadata['seed']=int(attrs['seed'])
     history_folder=recorded.parent
     if task=='lunchbox_cleanup':
      with h5py.File(ROOT/history.TASKS[task]['source']) as original:
       original_group=original['data'][ep['source_demo']]
       assert original_group.attrs['model_file']==xml
       history_folder=(ROOT/original_group.attrs['source_path']).parent
      original_metadata=json.loads((history_folder/'result.json').read_text())
      assert int(original_metadata['seed'])==int(attrs['seed'])
      metadata['condition']=original_metadata['condition']
     e=history.make(task,history_folder,metadata);history.restore(e,task,attrs,terminal)
     final_history=json.loads(attrs['final_history']);h=e.history
     if task=='fridge_memory':
      for k in ['covered','all_staged','shelf_removed','staged','steps','events']:
       setattr(h,k,np.asarray(final_history[k],bool) if k=='covered' else copy.deepcopy(final_history[k]))
     else:
      for k in ['cleaned','first_entry','steps','order_violation','wipe_before_disposal','sponge_used','wipe_contact_steps','events']:
       setattr(h,k,np.asarray(final_history[k],bool) if k=='cleaned' else copy.deepcopy(final_history[k]))
      e.sim.model._model.geom_rgba[h.stain_ids,3]=g['terminal_stain_alpha'][:]
    elif task in memory.SUPPORTED:
     e=memory.make(task,attrs);memory.restore(e,attrs,terminal,final)
    else:
     e=osc.make(task,max(0,int(attrs.get('tempo_runtime_constructor_seed',attrs.get('seed',0)))));osc.restore(e,xml,terminal)
    success=bool(e._check_success())
    fn=next((getattr(e,n) for n in ['evaluator_status','status','installation_status','placement_status','packing_status'] if hasattr(e,n)),None)
    metrics=fn() if fn else {'success':success}
    row.update(fresh_terminal_success=success,metrics=metrics,prior_replay_passed=True,all_recorded_arrays_and_context_match_replayed_attempt=True,replay_report_sha256=digest(proof))
    assert success,'Fresh terminal task predicate failed'
    row['passed']=True
   except Exception:row['error']=traceback.format_exc()
   finally:
    if e is not None:e.close()
   report['episodes'].append(row);report['complete']=len(report['episodes'])==50;report['passed']=report['complete'] and all(x['passed'] for x in report['episodes']);save(path,report)
   print(task,i,'PASS' if row['passed'] else row['error'],flush=True)
 return report['passed']
if __name__=='__main__':sys.exit(0 if check(sys.argv[1]) else 1)
