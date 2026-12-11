"""Task 17: independent place-setting branches followed by shared completion."""
import copy
import numpy as np
from scipy.spatial.transform import Rotation as R
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from custom_tasks.base_env import CustomTaskEnv
from ..assets.objects import Prop
PATTERNS=['woven_mat','coaster','napkin']
KINDS=['cup','glass','bowl','plate','spoon','fork']
DESCRIPTIONS={'cup':'blue handled mug','glass':'clear drinking glass','bowl':'orange bowl','plate':'white dinner plate','spoon':'metal spoon','fork':'wooden fork'}
MAT_NAMES=['large woven placemat','round coaster','linen napkin']
class Placement:
 def sample(self):return {}
class TableSettingBranches(CustomTaskEnv):
 def __init__(self,robots='Panda',initial_states=None,episode_spec=None,asset_root=None,**kwargs):
  self.asset_root=asset_root;self.asset_version=5
  rng=np.random.default_rng(kwargs.get('seed',0));self.required=['plate','cup','spoon']
  options=[['correct','missing','misplaced'],['correct','missing','misplaced','tipped'],['correct','missing','misplaced','disoriented']]
  self.initial_states=list(initial_states or [str(rng.choice(v)) for v in options])
  self.initial_states=['missing' if v=='empty' else v for v in self.initial_states]
  if not episode_spec and (len(self.initial_states)!=3 or any(v not in options[i] for i,v in enumerate(self.initial_states))):raise ValueError('Use correct/missing/misplaced; tipped is for the drinking vessel, disoriented for cutlery')
  self.initial_kinds=list(self.required)
  if episode_spec:
   self.asset_version=episode_spec.get('asset_version',1)
   self.required=list(episode_spec['required']);self.initial_states=list(episode_spec['initial_states']);self.initial_kinds=list(episode_spec['initial_kinds'])
  self.instruction=' '.join(f'Place the {DESCRIPTIONS[kind]} fully inside the stitched boundary on the {pattern}.' for kind,pattern in zip(self.required,MAT_NAMES))+' Leave correct items untouched; move misplaced items inside their boundaries and put wrong items in the wooden return tray. Only after all three settings are correct, place the green serving bowl on the small serving trivet.'
  if self.asset_version>=4:
   self.instruction=' '.join(f'Place the {DESCRIPTIONS[kind]} fully inside the stitched boundary on the {pattern}.' for kind,pattern in zip(self.required,MAT_NAMES))+' Each item exists only once. Retrieve missing items from elsewhere on the table, right tipped vessels, and align cutlery along the napkin with its working end toward the far end of the napkin. Leave correct items untouched. Only after all three settings are correct, place the green serving bowl on the small serving trivet.'
  if self.asset_version>=5:
   self.instruction='Place the white plate inside the boundary on the woven placemat, the blue mug upright on the round coaster, and the silver spoon inside the boundary on the linen napkin with its scoop pointing toward the back of the table. Retrieve any missing item from elsewhere on the table and correct any misplaced, tipped, or rotated item. Leave correctly placed items untouched. Finally, place the green serving bowl on the small trivet.'
  self.control_mode='joint';self.events=[];self.violations=[]
  kwargs.setdefault('controller_configs',dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP')))))
  kwargs.setdefault('camera_names',['robot0_eye_in_hand']);kwargs.setdefault('table_full_size',(.9,1.,.05));kwargs.setdefault('horizon',18000)
  super().__init__(robots=robots,**kwargs)
 def _create_task_objects(self):
  self.items={};self.kinds={};self.mats=[]
  for i,kind in enumerate(self.required):
   if self.asset_version<4:
    name=f'supply{i}';self.items[name]=Prop(kind,name,asset_root=self.asset_root);self.kinds[name]=kind
   if self.initial_kinds[i]:
    name=f'initial{i}';self.items[name]=Prop(self.initial_kinds[i],name,asset_root=self.asset_root);self.kinds[name]=self.initial_kinds[i]
   self.mats.append(Prop((PATTERNS if self.asset_version>=3 else ['striped','dotted','plain'])[i],f'mat{i}',True,asset_root=self.asset_root))
  self.items['serving']=Prop('serving','serving',asset_root=self.asset_root);self.kinds['serving']='serving'
  self.finish=Prop('finish','finish',True,asset_root=self.asset_root);self.tray=Prop('return_tray','return_tray',True,asset_root=self.asset_root) if self.asset_version<4 else None
  self.decor=Prop('dining_decor','dining_decor',True,asset_root=self.asset_root) if self.asset_version>=3 else None
  return list(self.items.values())+self.mats+[self.finish]+([self.tray] if self.tray else [])+([self.decor] if self.decor else [])
 def _task_placement_initializer(self,objects):return Placement()
 def _setup_references(self):
  super()._setup_references();m=self.sim.model
  self.ids={n:m.body_name2id(o.root_body) for n,o in self.items.items()};self.mat_ids=[m.body_name2id(o.root_body) for o in self.mats];self.finish_id=m.body_name2id(self.finish.root_body)
  if self.tray:self.tray_id=m.body_name2id(self.tray.root_body)
  if self.decor:self.decor_id=m.body_name2id(self.decor.root_body)
 def pose(self,name):
  bid=self.ids[name];return self.sim.data.body_xpos[bid].copy(),self.sim.data.body_xmat[bid].reshape(3,3).copy()
 def put(self,name,pos,rot=None):
  quat=[1,0,0,0] if rot is None else R.from_matrix(rot).as_quat()[[3,0,1,2]]
  self.sim.data.set_joint_qpos(self.items[name].joints[0],np.r_[pos,quat])
 def _reset_internal(self):
  ManipulationEnv._reset_internal(self)
  if not self.deterministic_reset:
   z=self.table_offset[2];rng=self.rng
   self.mat_positions=np.array([[-.10,-.12,z],[-.08,.17,z],[-.25,-.10,z]])
   self.mat_positions[:,:2]+=rng.uniform(-.008,.008,(3,2))
   for i,bid in enumerate(self.mat_ids):self.sim.model.body_pos[bid]=self.mat_positions[i]
   self.sim.model.body_pos[self.finish_id]=[-.24,.16,z]
   if self.tray:self.sim.model.body_pos[self.tray_id]=[-.15,-.385,z]
   if self.decor:self.sim.model.body_pos[self.decor_id]=[0,0,z]
   rows=rng.permutation(3)
   for i in range(3):
    if self.asset_version<4:self.put(f'supply{i}',np.array([-.33,[-.25,.02,.32][rows[i]],z+.001])+np.r_[rng.uniform(-.006,.006,2),0],R.from_euler('z',rng.uniform(-.25,.25)).as_matrix())
    if f'initial{i}' in self.items:
     offset=np.r_[rng.uniform(-.003,.003,2),.007]
     if self.initial_states[i]=='misplaced':offset+=np.array([[0,-.105,0],[-.025,.10,0],[0,.095,0]][i])
     pos=self.mat_positions[i]+offset;rot=R.from_euler('z',rng.uniform(-.25,.25)).as_matrix()
     if self.asset_version>=4:
      if self.initial_states[i]=='missing':pos=np.array([-.33,[-.25,.02,.32][rows[i]],z+.001])+np.r_[rng.uniform(-.006,.006,2),0]
      if self.initial_states[i]=='disoriented':rot=R.from_euler('z',rng.choice([-1,1])*np.pi/2+rng.uniform(-.10,.10)).as_matrix()
      if self.initial_states[i]=='tipped':
       rot=R.from_euler('x',np.pi/2).as_matrix();h=.072 if self.required[i]=='cup' else .09;radius=.034 if self.required[i]=='cup' else .025
       pos=self.mat_positions[i]+[0,0,.006+radius+.001]-rot@np.array([0,0,h/2])
     self.put(f'initial{i}',pos,rot)
   self.put('serving',[.04,.30,z+.001],R.from_euler('z',rng.uniform(-.25,.25)).as_matrix())
  self.sim.forward();self.events=[];self.violations=[];self.initial_positions={n:self.pose(n)[0].tolist() for n in self.items};self.completed=[False]*3;self.finished=False
 def released(self,name):return not self._check_grasp(self.robots[0].gripper,self.items[name].contact_geoms)
 def on(self,name,center,height=.006,radius=.035):
  p,r=self.pose(name);return bool(np.linalg.norm(p[:2]-center[:2])<radius and abs(p[2]-center[2]-height)<.008 and r[2,2]>np.cos(np.deg2rad(15)) and self.released(name))
 def footprint(self,name):
  kind=self.kinds[name];p,r=self.pose(name)
  if kind in ['cup','glass','bowl','plate','serving']:
   radius={'cup':.034,'glass':.025,'bowl':.034,'plate':.055,'serving':.034}[kind]
   points=[[radius*np.cos(a),radius*np.sin(a)] for a in np.linspace(0,2*np.pi,33)[:-1]]
   if kind=='cup':points += [[x,y] for x in [.031,.056] for y in [-.005,.005]]
  else:points=[[x,y] for x in [-.016,.016] for y in [-.049,.048]]
  height={'cup':.072,'glass':.09,'bowl':.032,'plate':.014,'serving':.042,'spoon':.012,'fork':.012}[kind]
  return np.array([p+r@np.array([x,y,z]) for x,y in points for z in [0,height]])[:,:2]
 def inside_setting(self,name,i):
  center=self.sim.data.body_xpos[self.mat_ids[i]]
  if self.asset_version<3:return self.on(name,center)
  p,r=self.pose(name);delta=self.footprint(name)-center[:2]
  bounds=bool(np.all(np.abs(delta)<np.array([.032,.060])+.002)) if i==2 else bool(np.max(np.linalg.norm(delta,axis=1))<.067)
  if self.asset_version>=4 and self.kinds[name] in ['spoon','fork']:bounds=bounds and r[1,1]>np.cos(np.deg2rad(20))
  return bool(bounds and abs(p[2]-center[2]-.006)<.008 and r[2,2]>np.cos(np.deg2rad(15)) and self.released(name))
 def return_target(self,i):
  p=self.sim.data.body_xpos[self.tray_id].copy();p[0]+=(i-1)*.110;return p
 def returned(self,name):
  center=self.sim.data.body_xpos[self.tray_id]
  if self.asset_version<3:return self.on(name,center,height=.004,radius=.115) and abs(self.pose(name)[0][0]-center[0])<.052
  p,r=self.pose(name);delta=self.footprint(name)-center[:2]
  return bool(np.all(np.abs(delta)<np.array([.18,.065])+.003) and abs(p[2]-center[2]-.004)<.008 and r[2,2]>np.cos(np.deg2rad(15)) and self.released(name))
 def status(self):
  ready=[]
  for i,s in enumerate(self.initial_states):
   mat=self.sim.data.body_xpos[self.mat_ids[i]];occupants=[n for n in self.items if self.inside_setting(n,i)]
   correct=len(occupants)==1 and self.kinds[occupants[0]]==self.required[i]
   if self.asset_version>=4 or s in ['correct','misplaced']:correct=correct and occupants==[f'initial{i}']
   if s=='wrong':correct=correct and self.returned(f'initial{i}')
   ready.append(bool(correct))
  finish=self.on('serving',self.sim.data.body_xpos[self.finish_id])
  return dict(settings_correct=ready,serving_placed=finish,violations=list(self.violations),success=bool(all(ready) and finish and not self.violations))
 def _post_action(self,action):
  for i,s in enumerate(self.initial_states):
   if s=='correct':
    n=f'initial{i}';key=f'correct_setting_{i}_disturbed'
    if (np.linalg.norm(self.pose(n)[0]-self.initial_positions[n])>.02 or not self.released(n)) and key not in self.violations:self.violations.append(key)
  status=self.status()
  for i,ready in enumerate(status['settings_correct']):
   if ready and not self.completed[i]:self.completed[i]=True;self.events.append(dict(event=f'setting_{i}_ready',time=float(self.sim.data.time)))
  if status['serving_placed'] and not self.finished:
   self.finished=True;self.events.append(dict(event='shared_finish',time=float(self.sim.data.time)))
   if not all(status['settings_correct']):self.violations.append('premature_shared_finish')
  return super()._post_action(action)
 def _check_success(self):return self.status()['success'] if hasattr(self,'initial_positions') else False
 def export_episode_context(self):
  c=dict(required=self.required,initial_states=self.initial_states,initial_kinds=self.initial_kinds,instruction=self.instruction,initial_positions=self.initial_positions,events=self.events,violations=self.violations,completed=self.completed,finished=self.finished)
  if self.asset_version>=2:c['asset_version']=self.asset_version
  if self.asset_version>=5:c['object_catalog']={'initial0':{'name':'white plate','target':'woven placemat'},'initial1':{'name':'blue mug','target':'round coaster'},'initial2':{'name':'silver spoon','target':'linen napkin'},'serving':{'name':'green serving bowl','target':'small trivet'}}
  return copy.deepcopy(c)
 def restore_episode_context(self,c):
  for k,v in c.items():setattr(self,k,copy.deepcopy(v))
