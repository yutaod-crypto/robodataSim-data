"""Task 10: pack four ingredients, conceal their mapping, retrieve and stack."""
import copy
import numpy as np
from scipy.spatial.transform import Rotation as R
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from custom_tasks.base_env import CustomTaskEnv
from ..assets.objects import Drawer,Part,Shelf,Workmat
from ..assets.build import HEIGHTS,TIER_HEIGHT
PHASES=('pack','conceal','assemble','complete')
PART_NAMES=('bread','bread','lettuce','meat')
class MappingHistory:
 def __init__(self,mapping,order=None):
  self.mapping=list(map(int,mapping));self.phase='pack';self.sequence=[];self.first_choice=[];self.violations=[];self.events=[];self.previous_open=[False]*4;self.current_choice=None
 def event(self,name,t,**kw):self.events.append(dict(event=name,time=float(t),**kw))
 def violation(self,name,t):
  if name not in self.violations:self.violations.append(name);self.event('violation',t,reason=name)
 def allowed(self):
  pool=(0,1) if len(self.sequence) in (0,3) else (2,3)
  return [i for i in pool if i not in self.sequence]
 def update(self,m):
  t=m['time'];opened=[not c for c in m['closed']]
  if self.phase=='pack':
   if all(m['inside'][i][self.mapping[i]] and m['released'][i] for i in range(4)):
    self.phase='conceal';self.event('all_ingredients_stored',t)
  elif self.phase=='conceal':
   if not all(m['inside'][i][self.mapping[i]] for i in range(4)):self.phase='pack'
   elif all(m['closed']) and all(m['released']):self.phase='assemble';self.event('mapping_hidden',t)
  elif self.phase=='assemble':
   for j in range(4):
    if opened[j] and not self.previous_open[j]:
     if self.current_choice is None:
      self.current_choice=j;self.first_choice.append(j);self.event('first_drawer_choice',t,drawer=j)
      if j not in [self.mapping[i] for i in self.allowed()]:self.violation('wrong_first_drawer',t)
     elif j!=self.current_choice:self.violation('searching_multiple_drawers',t)
   candidates=[i for i in range(4) if i not in self.sequence and m['on_board'][i] and m['released'][i]]
   if candidates:
    if len(candidates)>1:self.violation('multiple_ingredients_placed_together',t)
    for i in candidates:
     if i not in self.allowed():self.violation('invalid_stack_order',t)
     if self.current_choice!=self.mapping[i]:self.violation('retrieved_without_correct_drawer_choice',t)
     self.sequence.append(i);self.event('ingredient_placed',t,ingredient=i);self.current_choice=None
    if len(self.sequence)==4:self.phase='complete';self.event('assembly_finished',t)
  self.previous_open=opened
 def export(self):return copy.deepcopy(self.__dict__)
 def restore(self,value):self.__dict__=copy.deepcopy(value)
class Placement:
 def sample(self):return {}
class DrawerMappingMemory(CustomTaskEnv):
 def __init__(self,robots='Panda',visible_mapping=False,control_mode='osc',**kwargs):
  self.control_mode=control_mode;self.visible_mapping=bool(visible_mapping);self.mapping=np.arange(4);self.pack_order=np.arange(4);self.history=MappingHistory(self.mapping)
  if control_mode=='joint':kwargs.setdefault('controller_configs',dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP')))))
  kwargs.setdefault('table_full_size',(1.1,1.1,.05));kwargs.setdefault('table_friction',(1.2,.01,.001));kwargs.setdefault('horizon',18000)
  super().__init__(robots=robots,**kwargs)
 def _create_task_objects(self):
  self.drawers=[Drawer(i) for i in range(4)];self.parts=[Part(i) for i in range(4)];self.shelf=Shelf();self.workmat=Workmat();return self.drawers+self.parts+[self.shelf,self.workmat]
 def _task_placement_initializer(self,objects):return Placement()
 def _setup_references(self):
  super()._setup_references();m=self.sim.model
  self.drawer_ids=[m.body_name2id(o.root_body) for o in self.drawers];self.part_ids=[m.body_name2id(o.root_body) for o in self.parts];self.slide_addr=[m.get_joint_qpos_addr(o.naming_prefix+'drawer_slide') for o in self.drawers];self.shelf_id=m.body_name2id(self.shelf.root_body);self.mat_id=m.body_name2id(self.workmat.root_body)
 def _reset_internal(self):
  ManipulationEnv._reset_internal(self)
  if not self.deterministic_reset:
   rng=self.rng;self.mapping=rng.permutation(4);self.pack_order=rng.permutation(4)
   origin=self.table_offset+[-.04,.20,.001]+np.r_[rng.uniform(-.012,.012,2),0]
   self.sim.model.body_pos[self.shelf_id]=origin
   for i,bid in enumerate(self.drawer_ids):
    self.sim.model.body_pos[bid]=origin+[0,0,.012+i*TIER_HEIGHT];self.sim.data.qpos[self.slide_addr[i]]=0.0
   self.sim.model.body_pos[self.mat_id]=self.table_offset+[-.31,-.22,.001]+np.r_[rng.uniform(-.012,.012,2),0]
   slots=[(-.40,.25),(-.40,.04),(-.16,-.04),(-.08,-.30)];assignment=rng.permutation(4)
   for i,o in enumerate(self.parts):
    xy=np.array(slots[assignment[i]])+rng.uniform(-.012,.012,2);p=self.table_offset+np.r_[xy,.001];q=R.from_euler('z',rng.uniform(-.3,.3)).as_quat()[[3,0,1,2]];self.sim.data.set_joint_qpos(o.naming_prefix+'joint0',np.r_[p,q])
  self.history=MappingHistory(self.mapping);self.sim.forward()
 def drawer_pose(self,i):return self.sim.data.body_xpos[self.drawer_ids[i]].copy(),self.sim.data.body_xmat[self.drawer_ids[i]].reshape(3,3).copy()
 def drawer_ceiling(self,j):
  gid=self.sim.model.geom_name2id(self.drawers[j].naming_prefix+'roof');return float(self.sim.model.geom_pos[gid,2]-self.sim.model.geom_size[gid,2])
 def part_vertices(self,i):
  p=self.sim.data.body_xpos[self.part_ids[i]];r=self.sim.data.body_xmat[self.part_ids[i]].reshape(3,3);w=.031 if i<2 else .029;v=np.array([[x,y,z] for x in (-w,w) for y in (-w,w) for z in (0,HEIGHTS[i])]);return v@r.T+p
 def measurements(self):
  d=self.sim.data;inside=[];on_board=[];released=[];board=d.body_xpos[self.mat_id]+[0,0,.012]
  for i in range(4):
   v=self.part_vertices(i);row=[]
   for j in range(4):
    p,r=self.drawer_pose(j);local=(v-p)@r;local[:,0]+=d.qpos[self.slide_addr[j]]
    row.append(bool(np.all(local.min(0)>=np.array([-.072,-.064,.014])) and np.all(local.max(0)<=np.array([.072,.064,self.drawer_ceiling(j)]))))
   inside.append(row);p=d.body_xpos[self.part_ids[i]]
   on_board.append(bool(np.linalg.norm(p[:2]-board[:2])<.028 and board[2]-.003<=p[2]<=board[2]+.08 and d.body_xmat[self.part_ids[i]].reshape(3,3)[2,2]>.97))
   released.append(not self._check_grasp(self.robots[0].gripper,self.parts[i]))
  return dict(time=float(d.time),inside=inside,on_board=on_board,released=released,closed=[bool(d.qpos[a]<.010) for a in self.slide_addr])
 def stack_valid(self):
  seq=self.history.sequence
  if len(seq)!=4 or set(seq)!=set(range(4)) or seq[0]>1 or seq[3]>1 or set(seq[1:3])!={2,3}:return False
  z=self.sim.data.body_xpos[self.mat_id][2]+.012;previous=None
  for i in seq:
   p=self.sim.data.body_xpos[self.part_ids[i]]
   if abs(p[2]-z)>.004:return False
   if previous is not None and np.linalg.norm(p[:2]-previous[:2])>.012:return False
   previous=p;z=p[2]+HEIGHTS[i]
  m=self.measurements();return all(m['on_board']) and all(m['released'])
 def _post_action(self,action):
  self.history.update(self.measurements());reward,done,info=super()._post_action(action);info['phase']=self.history.phase;return reward,done,info
 def _check_success(self):return bool(self.history.phase=='complete' and not self.history.violations and self.stack_valid())
 def evaluator_status(self):return dict(metric_version='sandwich-memory-v2',success=self._check_success(),stack_valid=self.stack_valid(),history=self.history.export(),measurements=self.measurements())
 def instruction(self):
  if self.history.phase=='pack':return 'Store each ingredient in its indicated drawer and remember the mapping. Both bread slices are interchangeable.'
  if self.history.phase=='conceal':return 'Close all four drawers.'
  if self.history.phase=='assemble':return 'Assemble bread, either filling, the other filling, then bread. Recall the drawers without searching.'
  return 'Assembly finished.'
 def _setup_observables(self):
  from robosuite.utils.observables import Observable,sensor
  obs=super()._setup_observables()
  @sensor(modality='task')
  def phase(cache):return np.eye(len(PHASES))[PHASES.index(self.history.phase)]
  @sensor(modality='task')
  def storage_assignment(cache):return np.eye(4)[self.mapping].ravel() if self.visible_mapping or self.history.phase=='pack' else np.zeros(16)
  @sensor(modality='task')
  def packing_order(cache):return np.eye(4)[self.pack_order].ravel() if self.history.phase=='pack' else np.zeros(16)
  for n,fn in [('phase',phase),('storage_assignment',storage_assignment),('packing_order',packing_order)]:obs[n]=Observable(name=n,sensor=fn,sampling_rate=self.control_freq)
  return obs
 def export_episode_context(self):return dict(mapping=self.mapping.tolist(),pack_order=self.pack_order.tolist(),visible_mapping=self.visible_mapping,history=self.history.export())
 def restore_episode_context(self,c):
  self.mapping=np.array(c['mapping']);self.pack_order=np.array(c['pack_order']);self.visible_mapping=c['visible_mapping'];self.history.restore(c['history'])
