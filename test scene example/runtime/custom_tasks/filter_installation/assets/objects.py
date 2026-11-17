from pathlib import Path
from robosuite.models.objects import MujocoXMLObject
HERE=Path(__file__).resolve().parent
class FilterHousing(MujocoXMLObject):
 def __init__(self):super().__init__(str(HERE/'housing.xml'),name='filter_housing',joints=None,obj_type='all',duplicate_collision_geoms=True)
class FilterCartridge(MujocoXMLObject):
 def __init__(self):super().__init__(str(HERE/'cartridge.xml'),name='filter_cartridge',obj_type='all',duplicate_collision_geoms=True)

class PreFilter(MujocoXMLObject):
 def __init__(self):super().__init__(str(HERE/'prefilter.xml'),name='pre_filter',obj_type='all',duplicate_collision_geoms=True)
class RetainingCollar(MujocoXMLObject):
 def __init__(self):super().__init__(str(HERE/'collar.xml'),name='retaining_collar',obj_type='all',duplicate_collision_geoms=True)

class StagingStand(MujocoXMLObject):
 def __init__(self):super().__init__(str(HERE/'staging_stand.xml'),name='prefilter_stand',obj_type='all',duplicate_collision_geoms=True)

def collision_bounds(model,data,names):
 """World bounds of supported primitive/convex-mesh collision geometry."""
 import numpy as np
 import mujoco
 lows=[];highs=[]
 for name in names:
  gid=model.geom_name2id(name);r=data.geom_xmat[gid].reshape(3,3);p=data.geom_xpos[gid];s=model.geom_size[gid];kind=model.geom_type[gid]
  if kind==mujoco.mjtGeom.mjGEOM_MESH:
   mi=model.geom_dataid[gid];a=model.mesh_vertadr[mi];n=model.mesh_vertnum[mi];v=model.mesh_vert[a:a+n]@r.T+p;lows.append(v.min(0));highs.append(v.max(0));continue
  if kind==mujoco.mjtGeom.mjGEOM_BOX:extent=abs(r)@s
  elif kind==mujoco.mjtGeom.mjGEOM_CYLINDER:extent=s[0]*np.sqrt(np.maximum(0,1-r[:,2]**2))+s[1]*abs(r[:,2])
  else:raise ValueError('Unsupported collision primitive')
  lows.append(p-extent);highs.append(p+extent)
 return np.min(lows,axis=0),np.max(highs,axis=0)
