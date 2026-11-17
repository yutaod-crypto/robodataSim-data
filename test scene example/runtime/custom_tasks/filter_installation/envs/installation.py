"""Task 4 prototype: seat and secure cartridge, close cover."""
import numpy as np
from custom_tasks.base_env import CustomTaskEnv
from ..assets.objects import FilterHousing,FilterCartridge,PreFilter,RetainingCollar,StagingStand
class Placement:
 def __init__(self,env):self.env=env;self.last_layout=None
 def sample(self):
  from ..assets.workspace import sample_layout
  e=self.env;layout=sample_layout(e.rng);self.last_layout=layout;result={}
  def put(name,obj,xy,z,yaw):result[name]=(e.table_offset+np.r_[xy,z],[np.cos(yaw/2),0,0,np.sin(yaw/2)],obj)
  put('housing',e.housing,layout['housing_xy'],.001,layout['housing_yaw'])
  for name,z in [('cartridge',.0285),('prefilter',.031),('collar',.043)]:
   v=layout['parts'][name];put(name,getattr(e,name),v['xy'],z,v['yaw'])
  put('stand',e.stand,layout['parts']['prefilter']['xy'],.001,0)
  return result
class FilterInstallation(CustomTaskEnv):
 def __init__(self,robots='Panda',control_mode='osc',**kwargs):
  self.control_mode=control_mode
  if control_mode=='joint':
   kwargs.setdefault('controller_configs',dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP')))))
  elif control_mode!='osc':raise ValueError(control_mode)
  kwargs.setdefault('table_full_size',(1.1,1.1,.05));super().__init__(robots=robots,**kwargs)
 def _create_task_objects(self):
  self.housing=FilterHousing();self.cartridge=FilterCartridge();self.prefilter=PreFilter();self.collar=RetainingCollar();self.components=[self.housing,self.cartridge,self.prefilter,self.collar];self.stand=StagingStand();return self.components+[self.stand]
 def _task_placement_initializer(self,objects):return Placement(self)
 def _load_model(self):
  super()._load_model()
  # Completion is installation plus closure; no destination marker is needed.
 def _setup_references(self):
  super()._setup_references();m=self.sim.model
  self.housing_id=m.body_name2id(self.housing.root_body);self.cartridge_id=m.body_name2id(self.cartridge.root_body)
  self.prefilter_id=m.body_name2id(self.prefilter.root_body);self.collar_id=m.body_name2id(self.collar.root_body)
  self.cover_addr=m.get_joint_qpos_addr(self.housing.naming_prefix+'cover_hinge')
 def _reset_internal(self):
  # The housing is a fixed fixture; only its lid has a joint.
  from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
  ManipulationEnv._reset_internal(self)
  if not self.deterministic_reset:
   for pos,quat,obj in self.placement_initializer.sample().values():
    if obj is self.housing:
     self.sim.model.body_pos[self.housing_id]=pos
     self.sim.model.body_quat[self.housing_id]=quat
    else:
     self.sim.data.set_joint_qpos(obj.naming_prefix+'joint0',np.r_[pos,quat])
   self.sim.data.qpos[self.cover_addr]=2.15
  self.sim.forward()
 def installation_status(self):
  d=self.sim.data;p=d.body_xpos[self.housing_id];r=d.body_xmat[self.housing_id].reshape(3,3)
  local=r.T@(d.body_xpos[self.cartridge_id]-p);relative=r.T@d.body_xmat[self.cartridge_id].reshape(3,3)
  yaw=np.arctan2(relative[1,0],relative[0,0]);seated=np.linalg.norm(local[:2])<.004 and abs(local[2]-.0335)<.004 and relative[2,2]>.99
  locked=abs(np.cos(yaw))<np.sin(np.deg2rad(12));closed=abs(d.qpos[self.cover_addr])<.025
  extra={};diagnostics={}
  for name,bid,z in [('prefilter',self.prefilter_id,.064),('collar',self.collar_id,.073)]:
   lp=r.T@(d.body_xpos[bid]-p);rr=r.T@d.body_xmat[bid].reshape(3,3)
   diagnostics[name+'_local_position']=lp.tolist();diagnostics[name+'_relative_yaw']=float(np.arctan2(rr[1,0],rr[0,0]));diagnostics[name+'_upright_cosine']=float(rr[2,2])
   extra[name+'_installed']=bool(np.linalg.norm(lp[:2])<.004 and abs(lp[2]-z)<.003 and rr[2,2]>.99 and abs(rr[0,0])>np.cos(np.deg2rad(12)))
  released=not any(self._check_grasp(self.robots[0].gripper,o) for o in self.components)
  return dict(metric_version='filter-installation-closure3',**extra,**diagnostics,seated=bool(seated),locked=bool(locked),cover_closed=bool(closed),released=bool(released),cartridge_local_position=local.tolist(),relative_yaw=float(yaw),success=bool(seated and locked and closed and released and all(extra.values())))
 def _check_success(self):return self.installation_status()['success']
 def _setup_observables(self):
  from robosuite.utils.observables import Observable,sensor
  obs=super()._setup_observables()
  for name,attr in [('housing','housing_id'),('cartridge','cartridge_id'),('prefilter','prefilter_id'),('collar','collar_id')]:
   def make_position(key):
    @sensor(modality='object')
    def position(cache):return self.sim.data.body_xpos[getattr(self,key)].copy()
    return position
   obs[name+'_pos']=Observable(name=name+'_pos',sensor=make_position(attr),sampling_rate=self.control_freq)
  return obs
