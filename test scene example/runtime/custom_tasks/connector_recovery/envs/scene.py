"""Three-part connector recovery with state and dependency metrics."""
import copy
import numpy as np
from scipy.spatial.transform import Rotation as R
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from custom_tasks.base_env import CustomTaskEnv
from ..assets.objects import Prop
PILLAR_CASES=['left_pillar_skewed','right_pillar_skewed','both_pillars_skewed','bridge_left_missing_right','bridge_right_missing_left']
DEPENDENCY_CASES=['bridge_left_missing_right','bridge_right_missing_left']
class Placement:
 def sample(self):return {}
class ConnectorRecoveryDesign(CustomTaskEnv):
 def __init__(self,condition='correct',asset_root=None,**kwargs):
  if condition not in ['assembly','correct','misaligned','damaged','left_only','right_only','detached','module_unseated']+PILLAR_CASES:raise ValueError(condition)
  self.asset_root=asset_root
  self.condition=condition;self.control_mode='joint'
  self.instruction='Inspect the bridge connector. Leave it in place if correctly seated, reseat it if misaligned, or replace it with the spare if damaged. Close the lid once both modules and the bridge are correctly installed.'
  if condition in PILLAR_CASES:self.instruction='Inspect both pillars and the bridge connector. Before repairing a pillar, remove and set aside any bridge resting on the assembly. Seat both pillars correctly, then reinstall the bridge, replacing it only if damaged. Leave already correct parts alone and close the lid only after the assembly is complete.'
  kwargs.setdefault('controller_configs',dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP')))))
  kwargs.setdefault('table_full_size',(.9,1.,.05));kwargs.setdefault('camera_names',['robot0_eye_in_hand'])
  super().__init__(robots='Panda',**kwargs)
 def _create_task_objects(self):
  def P(kind,name,fixed=False):return Prop(kind,name,fixed,asset_root=self.asset_root)
  self.housing=P('housing','housing',True);self.connector=P('damaged_bridge' if self.condition=='damaged' else 'bridge','installed');self.spare=P('bridge','spare');self.cradle=P('spare_cradle','cradle',True);self.discard=P('discard_tray','discard',True)
  self.left_module=P('left_module','left_module');self.right_module=P('right_module','right_module')
  for obj,pos in [(self.housing,[-.10,.02,.8]),(self.cradle,[-.27,-.19,.8]),(self.discard,[-.05,-.25,.8])]:obj.get_obj().set('pos',' '.join(map(str,pos)))
  return [self.housing,self.connector,self.spare,self.cradle,self.discard,self.left_module,self.right_module]
 def _task_placement_initializer(self,objects):return Placement()
 def _setup_references(self):
  super()._setup_references();self.ids={k:self.sim.model.body_name2id(getattr(self,k).root_body) for k in ['housing','connector','spare','cradle','discard','left_module','right_module']}
 def _reset_internal(self):
  ManipulationEnv._reset_internal(self)
  if not self.deterministic_reset:
   z=self.table_offset[2];self.origin=np.array([-.10,.02,z]);self.sim.model.body_pos[self.ids['housing']]=self.origin
   for k,p in [('cradle',[-.27,-.19,z]),('discard',[-.05,-.25,z])]:self.sim.model.body_pos[self.ids[k]]=p
   self.sim.data.set_joint_qpos('housing_lid_hinge',-2.44)
   height=.029 if self.condition=='correct' else .049 if self.condition=='damaged' else .047
   yaw=float(self.rng.choice([-1,1])*self.rng.uniform(.28,.40)) if self.condition=='misaligned' else 0
   quat=R.from_euler('z',yaw).as_quat()[[3,0,1,2]]
   pos=self.origin+[0,0,height]
   if self.condition in ['left_only','right_only']+DEPENDENCY_CASES:
    side=1 if self.condition in ['right_only','bridge_right_missing_left'] else -1
    rot=R.from_euler('z',self.rng.uniform(.09,.12)).as_matrix()@R.from_euler('y',side*self.rng.uniform(.20,.22)).as_matrix()
    pivot=np.array([side*.037,0,.009]);pos=self.origin+[side*.037,0,.042]-rot@pivot;quat=R.from_matrix(rot).as_quat()[[3,0,1,2]]
   self.sim.data.set_joint_qpos(self.connector.joints[0],np.r_[pos,quat])
   for obj,x in [(self.left_module,-.037),(self.right_module,.037)]:self.sim.data.set_joint_qpos(obj.joints[0],np.r_[self.origin+[x,0,.008],[1,0,0,0]])
   if self.condition in ['detached','module_unseated']:
    self.sim.data.set_joint_qpos(self.connector.joints[0],np.r_[[-.08,-.13,z]+np.r_[self.rng.uniform(-.008,.008,2),0],R.from_euler('z',self.rng.uniform(-.18,.18)).as_quat()[[3,0,1,2]]])
    if self.condition=='module_unseated':self.sim.data.set_joint_qpos(self.left_module.joints[0],[-.29,.04,z,1,0,0,0])
   if self.condition in PILLAR_CASES:
    if self.condition not in DEPENDENCY_CASES:self.sim.data.set_joint_qpos(self.connector.joints[0],[-.08,-.13,z,1,0,0,0])
    for name,side in [('left_module',-1),('right_module',1)]:
     skew=(self.condition=='both_pillars_skewed' or self.condition==('left_pillar_skewed' if side<0 else 'right_pillar_skewed'))
     missing=(self.condition=='bridge_left_missing_right' and side>0) or (self.condition=='bridge_right_missing_left' and side<0)
     if skew:
      q=R.from_euler('z',side*self.rng.uniform(.20,.26)).as_quat()[[3,0,1,2]];self.sim.data.set_joint_qpos(getattr(self,name).joints[0],np.r_[self.origin+[side*.037,0,.029],q])
     if missing:self.sim.data.set_joint_qpos(getattr(self,name).joints[0],[-.29,.04 if side<0 else .19,z,1,0,0,0])
   if self.condition=='assembly':
    for obj,p in [(self.left_module,[-.29,.04,z]),(self.right_module,[-.29,.19,z]),(self.connector,[-.08,-.13,z])]:self.sim.data.set_joint_qpos(obj.joints[0],np.r_[p,[1,0,0,0]])
   self.sim.data.set_joint_qpos(self.spare.joints[0],np.r_[[-.27,-.19,z+.006]+np.r_[self.rng.uniform(-.003,.003,2),0],[1,0,0,0]])
  self.sim.forward();self.extracted=False;self.premature_close=False;self.events=[]
  if self.condition in PILLAR_CASES:self.recovery_history=dict(bridge_staged=False,pillars_ready=False,order_violation=False,module_starts={n:self.pose(n)[0].tolist() for n in ['left_module','right_module']})
 def pose(self,name):
  b=self.ids[name];return self.sim.data.body_xpos[b].copy(),self.sim.data.body_xmat[b].reshape(3,3).copy()
 def status(self):
  origin=self.sim.data.body_xpos[self.ids['housing']];modules=[]
  for n,x in [('left_module',-.037),('right_module',.037)]:
   p,r=self.pose(n);modules.append(bool(np.linalg.norm(p-origin-[x,0,.008])<.006 and r[2,2]>.97))
  name='spare' if self.condition=='damaged' else 'connector';p,r=self.pose(name)
  released=not self._check_grasp(self.robots[0].gripper,getattr(self,name).contact_geoms)
  bridge=bool(np.linalg.norm(p-origin-[0,0,.029])<.005 and abs(r[0,0])>np.cos(.14) and r[2,2]>np.cos(.14) and released)
  angle=float(self.sim.data.get_joint_qpos('housing_lid_hinge'));closed=abs(angle)<.06
  if self.condition in ['misaligned','left_only','right_only']:branch=self.extracted
  elif self.condition=='correct':branch=not self.extracted
  elif self.condition=='damaged':branch=self.extracted and np.linalg.norm(self.pose('connector')[0][:2]-self.sim.data.body_xpos[self.ids['discard']][:2])<.05
  elif self.condition in PILLAR_CASES:
   h=self.recovery_history;branch=h['pillars_ready'] and not h['order_violation'] and (self.condition not in DEPENDENCY_CASES or (self.extracted and h['bridge_staged']))
  else:branch=True
  return dict(modules_seated=modules,bridge_seated=bridge,bridge_released=bool(released),original_extracted=bool(self.extracted),branch_correct=bool(branch),lid_angle=angle,lid_closed=closed,premature_close=bool(self.premature_close),success=bool(all(modules) and bridge and closed and branch and not self.premature_close))
 def _post_action(self,action):
  origin=self.sim.data.body_xpos[self.ids['housing']]
  if not self.extracted and self.pose('connector')[0][2]>origin[2]+.09:
   self.extracted=True;self.events.append(dict(event='original_extracted',time=float(self.sim.data.time)))
  st=self.status()
  if self.condition in PILLAR_CASES:
   h=self.recovery_history;p,_=self.pose('connector');released=not self._check_grasp(self.robots[0].gripper,self.connector.contact_geoms)
   if not h['bridge_staged'] and self.extracted and np.linalg.norm(p[:2]-[-.08,-.13])<.035 and abs(p[2]-.8)<.015 and released:
    h['bridge_staged']=True;self.events.append(dict(event='bridge_staged',time=float(self.sim.data.time)))
   if self.condition in DEPENDENCY_CASES and not h['bridge_staged']:
    for n in ['left_module','right_module']:
     if not self._check_grasp(self.robots[0].gripper,getattr(self,n).contact_geoms) and np.linalg.norm(self.pose(n)[0]-h['module_starts'][n])<.05:continue
     h['order_violation']=True
   if all(st['modules_seated']) and not h['pillars_ready']:
    h['pillars_ready']=True;self.events.append(dict(event='pillars_ready',time=float(self.sim.data.time)))
   # An initial bridge over an empty socket can match its nominal pose.
   # Only score a premature reinstall after the bridge has been staged.
   if h['bridge_staged'] and st['bridge_seated'] and not h['pillars_ready']:h['order_violation']=True
  if st['lid_closed'] and not (all(st['modules_seated']) and st['bridge_seated']):self.premature_close=True
  return super()._post_action(action)
 def _check_success(self):return self.status()['success'] if hasattr(self,'extracted') else False
 def export_episode_context(self):
  c=dict(condition=self.condition,instruction=self.instruction,extracted=self.extracted,premature_close=self.premature_close,events=self.events)
  if self.condition in PILLAR_CASES:c['recovery_history']=self.recovery_history
  return copy.deepcopy(c)
 def restore_episode_context(self,c):
  for k,v in c.items():setattr(self,k,copy.deepcopy(v))
