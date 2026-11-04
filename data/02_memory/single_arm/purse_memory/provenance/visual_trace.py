"""Apply baked model appearance without a task environment or controller."""
import h5py
import numpy as np
class VisualTrace:
 def __init__(self,path):
  self.fields={};self.current=-1
  with h5py.File(path) as f:
   self.indices=f['frame_indices'][:]
   for key in f:
    if key in ('frame_indices','checkpoints'):continue
    self.fields[key]={n:f[key][n][:] for n in ('base','offsets','row_ids','values')}
   self.checkpoints={int(k):v[:] for k,v in f.get('checkpoints',{}).items()}
 def apply(self,model,index):
  frame=int(np.searchsorted(self.indices,index,side='right')-1)
  if frame<0:raise ValueError(index)
  mesh_changed=False
  if self.current<0 or frame<self.current:
   for key,x in self.fields.items():getattr(model,key)[:]=x['base']
   self.current=-1;mesh_changed=True
  for key,x in self.fields.items():
   arr=getattr(model,key);flat=arr.reshape(arr.shape[0],-1) if arr.shape[0] else arr.reshape(0,3)
   for k in range(self.current+1,frame+1):
    lo,hi=x['offsets'][k:k+2]
    flat[x['row_ids'][lo:hi]]=x['values'][lo:hi]
    if key=='mesh_vert' and hi>lo:mesh_changed=True
  self.current=frame
  return mesh_changed
