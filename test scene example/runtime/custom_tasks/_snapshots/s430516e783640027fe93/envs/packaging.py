"""Task33 scene prototype: separate movable cases start outside the shipping box."""
import copy
import numpy as np
from scipy.spatial.transform import Rotation as R
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from custom_tasks.base_env import CustomTaskEnv
from ..assets.objects import Prop
class Placement:
 def sample(self):return {}
class IndividualPackaging(CustomTaskEnv):
 def __init__(self,**kwargs):
  self.control_mode='joint'
  kwargs.setdefault('controller_configs',dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP')))))
  self.instruction='Insert the loose foam pad into the long protective case first, then put the bottle on the pad and the jar into the octagonal case. Close both cases, place them inside the delivery box, then close its outer lid. Either case may be prepared first.'
  kwargs.setdefault('table_friction',(3.0,.005,.0001));kwargs.setdefault('table_full_size',(.9,1.,.05));kwargs.setdefault('camera_names',['robot0_eye_in_hand']);super().__init__(robots='Panda',**kwargs)
 def _create_task_objects(self):
  self.box=Prop('box','packing_box',True);self.cases=[Prop('bottle_case','bottle_case'),Prop('jar_case','jar_case')];self.items=[Prop('bottle','bottle'),Prop('jar','jar')];self.pad=Prop('foam_pad','foam_pad');return [self.box,*self.cases,*self.items,self.pad]
 def _task_placement_initializer(self,objects):return Placement()
 def _setup_references(self):
  super()._setup_references();self.box_id=self.sim.model.body_name2id(self.box.root_body);self.hinges=[self.sim.model.get_joint_qpos_addr(o.name+'_inner_hinge') for o in self.cases];self.outer=self.sim.model.get_joint_qpos_addr('packing_box_outer_hinge')
 def put(self,o,position,yaw=0):
  free=next(j for j in o.joints if isinstance(self.sim.model.get_joint_qpos_addr(j),tuple))
  self.sim.data.set_joint_qpos(free,np.r_[position,R.from_euler('z',yaw).as_quat()[[3,0,1,2]]]);self.sim.data.set_joint_qvel(free,np.zeros(6))
 def _reset_internal(self):
  ManipulationEnv._reset_internal(self)
  if not self.deterministic_reset:
   z=self.table_offset[2]
   for attempt in range(200):
    xy=np.array([-.10,0])+self.rng.uniform([-.005,-.008],[.005,.008]);box_yaw=float(self.rng.uniform(-.04,.04))
    self.sim.model.body_pos[self.box_id]=[*xy,z];self.sim.model.body_quat[self.box_id]=R.from_euler('z',box_yaw).as_quat()[[3,0,1,2]]
    manifest={'packing_box':dict(position=[*xy,z],yaw=box_yaw)}
    specs=[(self.cases[0],[-.30,-.16]),(self.cases[1],[-.30,.16]),(self.items[0],[-.26,-.32]),(self.items[1],[-.26,.32]),(self.pad,[-.30,0])]
    for obj,center in specs:
     pos=np.r_[np.array(center)+self.rng.uniform(-.012,.012,2),z+.001];yaw=float(self.rng.uniform(-.12,.12));self.put(obj,pos,yaw);manifest[obj.name]=dict(position=pos.tolist(),yaw=yaw)
    for j in self.pad.joints:
     if 'compression_' in j:self.sim.data.set_joint_qpos(j,0.)
    self.sim.data.qpos[self.hinges]=self.rng.uniform(2.24,2.34,2);self.sim.data.qpos[self.outer]=self.rng.uniform(2.25,2.35)
    self.sim.forward();bad=False
    for c in self.sim.data.contact:
     a=self.sim.model.geom_id2name(int(c.geom1)) or '';b=self.sim.model.geom_id2name(int(c.geom2)) or ''
     if c.dist<-.0005 and not any(n.startswith(('robot0_','gripper0_')) for n in [a,b]):bad=True;break
    if not bad:
     self.reset_manifest=dict(layout=manifest,inner_open_angles=self.sim.data.qpos[self.hinges].tolist(),outer_open_angle=float(self.sim.data.qpos[self.outer]),resample_attempts=attempt+1,version='clear-grasp-corridors-v3');break
   else:raise RuntimeError('No collision-free randomized reset found')
  self.history=[];self.pad_seen=False;self.bottle_seen=False;self.closed_seen=[];self.violations=[]
  self.sim.forward()
 def reference_state(self,state):
  """Assigned preview/check states only; never a robot control action."""
  z=self.table_offset[2]
  self.sim.data.qvel[:]=0
  self.sim.model.body_pos[self.box_id]=[-.10,0,z];self.sim.model.body_quat[self.box_id]=[1,0,0,0]
  for o,xy in zip([*self.cases,*self.items,self.pad],[[-.30,-.15],[-.30,.15],[-.12,-.235],[-.12,.235],[-.30,0]]):self.put(o,[*xy,z+.001])
  for j in self.pad.joints:
   if 'compression_' in j:self.sim.data.set_joint_qpos(j,0.)
  self.sim.data.qpos[self.hinges]=2.29;self.sim.data.qpos[self.outer]=2.30
  self.history=[];self.pad_seen=False;self.bottle_seen=False;self.closed_seen=[];self.violations=[];self.sim.forward()
  if state=='open':return
  if state=='pad_inserted':
   self.put(self.pad,[-.30,-.15,z+.007]);self.sim.forward();return
  for index,(case,item) in enumerate(zip(self.cases,self.items)):
   p=np.array([-.30,[-.15,.15][index],z+.001]) if state=='inner_complete' else np.array([-.10,[-.052,.049][index],z+.006])
   self.put(case,p);self.put(item,p+[0,0,.013 if index==0 else .010])
   if index==0:self.put(self.pad,p+[0,0,.006])
  self.sim.data.qpos[self.hinges]=0
  if state=='closed':self.sim.data.qpos[self.outer]=0
  self.sim.forward()
 def pose(self,o):
  bid=self.sim.model.body_name2id(o.root_body);return self.sim.data.body_xpos[bid].copy(),self.sim.data.body_xmat[bid].reshape(3,3).copy()
 def inside(self,obj,container,half,height):
  from custom_tasks.delivery_box.v2.assets.objects import bounds
  m=self.sim.model._model;d=self.sim.data._data;root=self.sim.model.body_name2id(obj.root_body);bodies={root}
  for i in range(root+1,m.nbody):
   if int(m.body_parentid[i]) in bodies:bodies.add(i)
  gids=[g for g in range(m.ngeom) if int(m.geom_bodyid[g]) in bodies and m.geom_contype[g]]
  p,r=self.pose(container);lo,hi=bounds(m,d,gids,p,r)
  released=not self._check_grasp(self.robots[0].gripper,obj.contact_geoms)
  return bool(np.all(lo[:2]>=-np.array(half)-.001) and np.all(hi[:2]<=np.array(half)+.001) and lo[2]>=.003 and hi[2]<height and released)
 def measurements(self):
  half=lambda name: (self.sim.model.geom_size[self.sim.model.geom_name2id(name),:2]-.003).tolist()
  bottle_half=half('bottle_case_case_floor');outer_half=half('packing_box_outer_floor')
  return dict(pad=self.inside(self.pad,self.cases[0],bottle_half,.052),bottle=self.inside(self.items[0],self.cases[0],bottle_half,.052),jar=self.inside(self.items[1],self.cases[1],[.034,.034],.052),closed=[bool(self.sim.data.qpos[q]<.12) for q in self.hinges],packed=[self.inside(o,self.box,outer_half,.075) for o in self.cases],outer_closed=bool(self.sim.data.qpos[self.outer]<.10))
 def update_history(self):
  v=self.measurements();t=float(self.sim.data.time)
  def event(name):self.history.append(dict(event=name,time=t))
  def violation(name):
   if name not in self.violations:self.violations.append(name);event(name)
  if v['bottle'] and not self.bottle_seen:
   if not self.pad_seen:violation('bottle_before_pad')
   self.bottle_seen=True;event('bottle_inserted')
  if v['pad'] and not self.pad_seen:self.pad_seen=True;event('pad_inserted')
  for i in range(2):
   contents=v['pad'] and v['bottle'] if i==0 else v['jar']
   if v['closed'][i] and contents and i not in self.closed_seen:self.closed_seen.append(i);event('case_closed_'+str(i))
   if v['packed'][i] and i not in self.closed_seen:violation('case_packed_before_protected_'+str(i))
  if self.sim.data.qpos[self.outer]<1.85 and not (all(v['packed']) and all(v['closed']) and v['pad'] and v['bottle'] and v['jar']):violation('outer_closed_too_early')
 def _post_action(self,action):self.update_history();return super()._post_action(action)
 def status(self):
  v=self.measurements();return dict(success=bool(v['pad'] and v['bottle'] and v['jar'] and all(v['closed']) and all(v['packed']) and v['outer_closed'] and self.pad_seen and self.bottle_seen and not self.violations),measurements=v,history=copy.deepcopy(self.history),violations=list(self.violations))
 def _check_success(self):return self.status()['success'] if hasattr(self,'history') else False
 def export_episode_context(self):return copy.deepcopy(dict(history=self.history,pad_seen=self.pad_seen,bottle_seen=self.bottle_seen,closed_seen=self.closed_seen,violations=self.violations))
 def restore_episode_context(self,c):
  for k,v in c.items():setattr(self,k,copy.deepcopy(v))
