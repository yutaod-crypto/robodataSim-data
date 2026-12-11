"""Task 16 design prototype: state-dependent cup recovery and simplified liquid-volume pouring."""
import copy
import numpy as np
from scipy.spatial.transform import Rotation as R
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from custom_tasks.base_env import CustomTaskEnv
from ..assets.objects import Prop
class Placement:
 def sample(self):return {}
class WaterBottleRecovery(CustomTaskEnv):
 def __init__(self,robots='Panda',branch='tipped',**kwargs):
  if branch not in ['tipped','upside_down','missing']:raise ValueError('branch must be tipped, upside_down or missing')
  self.branch=branch;self.control_mode='joint';self.events=[];self.violations=[];self.ready=False;self.spare_fetched=False;self.poured=False
  kwargs.setdefault('controller_configs',dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP')))))
  kwargs.setdefault('table_full_size',(.9,1.,.05));kwargs.setdefault('camera_names',['robot0_eye_in_hand']);kwargs.setdefault('horizon',12000)
  super().__init__(robots=robots,**kwargs)
 def _create_task_objects(self):
  self.bottle=Prop('bottle','water_bottle');self.spare=Prop('cup','spare_cup');self.mat=Prop('mat','target_mat',True);self.supply=Prop('spare_pad','spare_station',True)
  self.primary=Prop('cup','primary_cup') if self.branch!='missing' else None
  return [self.bottle,self.spare,self.mat,self.supply]+([self.primary] if self.primary else [])
 def _task_placement_initializer(self,objects):return Placement()
 def _setup_references(self):
  super()._setup_references();m=self.sim.model
  for name in ['bottle','spare','mat','supply','primary']:
   obj=getattr(self,name);setattr(self,name+'_id',m.body_name2id(obj.root_body) if obj else None)
  self.liquid_gids={name:m.geom_name2id(getattr(self,name).naming_prefix+'liquid_surface') for name in ['bottle','spare','primary'] if getattr(self,name)}
 def put(self,obj,pos,rot=None):
  q=[1,0,0,0] if rot is None else R.from_matrix(rot).as_quat()[[3,0,1,2]]
  self.sim.data.set_joint_qpos(obj.joints[0],np.r_[pos,q])
 def _reset_internal(self):
  ManipulationEnv._reset_internal(self)
  if not self.deterministic_reset:
   rng=self.rng;mat=rng.uniform([-.28,-.045],[-.21,.035]);supply=rng.uniform([-.19,.18],[-.12,.25]);bottle=rng.uniform([-.33,-.29],[-.25,-.22])
   z=self.table_offset[2]
   self.sim.model.body_pos[self.mat_id]=[*mat,z];self.sim.model.body_pos[self.supply_id]=[*supply,z]
   self.put(self.bottle,[*bottle,z+.001],R.from_euler('z',rng.uniform(-np.pi,np.pi)).as_matrix())
   self.put(self.spare,[*supply,z+.007],R.from_euler('z',rng.uniform(-.35,.35)).as_matrix())
   if self.primary:
    yaw=rng.uniform(-.35,.35);rot=R.from_euler('z',yaw).as_matrix()@R.from_euler('x',np.pi if self.branch=='upside_down' else np.pi/2).as_matrix()
    xy=mat+rng.uniform(-.012,.012,2);center=np.r_[xy,z+.006+.034]
    self.put(self.primary,np.r_[xy,z+.006+.073] if self.branch=='upside_down' else center-rot@[0,0,.035],rot)
  self.sim.forward();self.initial_spare=self.sim.data.body_xpos[self.spare_id].copy()
  self.events=[];self.violations=[];self.ready=False;self.spare_fetched=False;self.poured=False
  self.volume=dict(bottle=150.,primary=0.,spare=0.,spilled=0.);self.update_liquid_visuals()
 def pose(self,bid):return self.sim.data.body_xpos[bid].copy(),self.sim.data.body_xmat[bid].reshape(3,3).copy()
 def event(self,name,**kw):self.events.append(dict(event=name,time=float(self.sim.data.time),**kw))
 def measurements(self):
  bid=self.primary_id if self.primary else self.spare_id;obj=self.primary if self.primary else self.spare;p,r=self.pose(bid);mat=self.sim.data.body_xpos[self.mat_id]
  released=not self._check_grasp(self.robots[0].gripper,obj.contact_geoms)
  upright=r[2,2]>np.cos(np.deg2rad(10));on_mat=bool(upright and released and np.linalg.norm(p[:2]-mat[:2])<.025 and abs(p[2]-mat[2]-.006)<.005)
  _,br=self.pose(self.bottle_id)
  return dict(on_mat=on_mat,upright=bool(upright),released=bool(released),received_ml=self.volume['primary' if self.primary else 'spare'],spilled_ml=self.volume['spilled'],bottle_ml=self.volume['bottle'],bottle_upright=bool(br[2,2]>.96),spare_displacement=float(np.linalg.norm(self.sim.data.body_xpos[self.spare_id]-self.initial_spare)))
 def update_liquid_visuals(self):
  # Visual fill markers only; no colliding fluid geometry or particle dynamics.
  for name,gid in self.liquid_gids.items():
   volume=self.volume[name];area=np.pi*(.030 if name=='bottle' else .029)**2
   self.sim.model.geom_pos[gid,2]=.005+min(.11 if name=='bottle' else .063,volume*1e-6/area)
   self.sim.model.geom_rgba[gid,3]=.85 if volume>.1 else 0.
  self.sim.forward()
 def transfer_volume(self,dt):
  p,r=self.pose(self.bottle_id);axis=r[:,2];mouth=p+r@[0,0,.173]
  amount=min(self.volume['bottle'],40.*float(np.clip((.42-axis[2])/.92,0,1))*dt)
  self.volume['bottle']-=amount;recipient=None
  for name in ['primary','spare']:
   bid=getattr(self,name+'_id')
   if bid is None:continue
   cp,cr=self.pose(bid);height=mouth[2]-(cp[2]+.072)
   if cr[2,2]<np.cos(np.deg2rad(10)) or not .005<height<.16:continue
   vz=.15*axis[2];flight=(vz+np.sqrt(vz*vz+2*9.81*height))/9.81
   impact=mouth[:2]+.15*axis[:2]*flight
   if np.linalg.norm(impact-cp[:2])<.024:recipient=name;break
  if recipient:
   received=min(amount,max(0.,150.-self.volume[recipient]));self.volume[recipient]+=received;self.volume['spilled']+=amount-received
  else:self.volume['spilled']+=amount
  for name in ['primary','spare']:
   bid=getattr(self,name+'_id')
   if bid is not None and self.pose(bid)[1][2,2]<.7:
    loss=min(self.volume[name],60.*dt);self.volume[name]-=loss;self.volume['spilled']+=loss
  if amount>0 and not self.ready and 'pour_before_recovery' not in self.violations:self.violations.append('pour_before_recovery')
  self.update_liquid_visuals()
 def export_episode_context(self):
  return dict(branch=self.branch,volume=self.volume.copy(),events=list(self.events),violations=list(self.violations),ready=self.ready,spare_fetched=self.spare_fetched,poured=self.poured,initial_spare=self.initial_spare.tolist())
 def restore_episode_context(self,c):
  if c['branch']!=self.branch:raise ValueError('branch/model mismatch')
  for key in ['volume','events','violations','ready','spare_fetched','poured']:setattr(self,key,copy.deepcopy(c[key]))
  self.initial_spare=np.asarray(c['initial_spare']);self.update_liquid_visuals()
 def _post_action(self,action):
  m=self.measurements()
  if m['spare_displacement']>.04 and not self.spare_fetched:
   self.spare_fetched=True;self.event('spare_fetched')
   if self.primary:self.violations.append('unnecessary_replacement')
  if m['on_mat'] and not self.ready:
   self.ready=True;self.event('primary_righted' if self.primary else 'spare_placed')
   if not self.primary and not self.spare_fetched:self.violations.append('spare_not_fetched')
  self.transfer_volume(self.control_timestep);m=self.measurements()
  if m['received_ml']>=60. and not self.poured:
   self.poured=True;self.event('transfer_threshold_reached')
   if not self.ready:self.violations.append('poured_before_recovery')
  return super()._post_action(action)
 def _check_success(self):
  if not hasattr(self,'initial_spare'):return False
  m=self.measurements();return bool(self.ready and self.poured and not self.violations and m['on_mat'] and m['received_ml']>=60. and m['spilled_ml']<=10. and m['bottle_upright'])
 def evaluator_status(self):return dict(branch=self.branch,success=self._check_success(),measurements=self.measurements(),events=self.events,violations=self.violations,stage='development metrics; see per-recording execution evidence')
