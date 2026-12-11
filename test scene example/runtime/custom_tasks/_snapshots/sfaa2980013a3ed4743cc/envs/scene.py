"""Shared ready-cut portions for two burgers. No hidden portion labels for a policy."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from custom_tasks.base_env import CustomTaskEnv
from ..assets.objects import Prop
from ..assets.build import HEIGHTS,WIDTHS
ROOT=Path(__file__).resolve().parents[1]
FOOD=tuple(f'{kind}{i}' for kind in ('bottom','top') for i in range(2))+tuple(f'{kind}{i}' for kind in ('meat','vegetable') for i in range(4))
FIXED=('plate0','plate1','meat_tray','vegetable_tray','bread_board')
def kind(name):return ''.join(c for c in name if not c.isdigit())
class Placement:
 def sample(self):return {}
class BurgerAllocationScene(CustomTaskEnv):
 def __init__(self,portion_case='mixed',**kwargs):
  if portion_case not in ('equal','mixed'):raise ValueError(portion_case)
  self.portion_case=portion_case;self.control_mode='joint'
  self.instruction='Make two burgers. Divide the shared meat and vegetables into approximately equal portions, put both ingredients on each bottom bun, and cover each burger with a top bun on its plate.'
  kwargs.setdefault('table_full_size',(.9,1.,.05));kwargs.setdefault('camera_names',['robot0_eye_in_hand'])
  kwargs.setdefault('controller_configs',dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP')))))
  super().__init__(robots='Panda',**kwargs)
 def _create_task_objects(self):
  self.sizes={n:('equal' if self.portion_case=='equal' else 'small' if int(n[-1])%2==0 else 'large') for n in FOOD if kind(n) in ('meat','vegetable')}
  for n in FOOD+FIXED:
   k=kind(n) if n in FOOD else 'plate' if n.startswith('plate') else 'tray' if n.endswith('tray') else n
   if n in self.sizes:k+='_'+self.sizes[n]
   setattr(self,n,Prop(k,n,n in FIXED))
  return [getattr(self,n) for n in FOOD+FIXED]
 def _task_placement_initializer(self,objects):return Placement()
 def _setup_references(self):
  super()._setup_references();self.ids={n:self.sim.model.body_name2id(getattr(self,n).root_body) for n in FOOD+FIXED}
 def pose(self,n):
  i=self.ids[n];return self.sim.data.body_xpos[i].copy(),self.sim.data.body_xmat[i].reshape(3,3).copy()
 def put(self,n,p,yaw=0):self.sim.data.set_joint_qpos(getattr(self,n).joints[0],np.r_[p,R.from_euler('z',yaw).as_quat()[[3,0,1,2]]])
 def _reset_internal(self):
  ManipulationEnv._reset_internal(self)
  if not self.deterministic_reset:
   # Separate shared trays, generous vertical approach corridors, no preallocated pairs.
   layout=dict(plate0=[-.29,-.115],plate1=[-.29,.10],meat_tray=[-.055,-.265],vegetable_tray=[-.055,.015],bread_board=[-.055,.295])
   for n,xy in layout.items():self.sim.model.body_pos[self.ids[n]]=np.r_[np.array(xy)+self.rng.uniform(-.008,.008,2),self.table_offset[2]]
   self.sim.forward()
   for group,tray in [('meat','meat_tray'),('vegetable','vegetable_tray'),('bread','bread_board')]:
    names=[n for n in FOOD if (kind(n) in ('bottom','top') if group=='bread' else kind(n)==group)]
    self.rng.shuffle(names)
    for n,(x,y) in zip(names,[(x,y) for x in (-.039,.039) for y in (-.071,.071)]):
     self.put(n,self.pose(tray)[0]+[x+self.rng.uniform(-.002,.002),y+self.rng.uniform(-.004,.004),.0065],self.rng.uniform(-.12,.12))
  self.sim.forward();self.reset_manifest={n:dict(position=self.pose(n)[0].tolist(),rotation=self.pose(n)[1].tolist()) for n in FOOD+FIXED}
  self.portions={n:WIDTHS[s]/WIDTHS['equal']*.5 for n,s in self.sizes.items()}
 def evaluator_status(self):
  graph={n:set() for n in FOOD+FIXED};reverse={v:k for k,v in self.ids.items()};released=True
  for c in self.sim.data.contact:
   if c.dist>.0008:continue
   a,b=[reverse.get(int(self.sim.model.geom_bodyid[g])) for g in (c.geom1,c.geom2)]
   names=[self.sim.model.geom_id2name(int(g)) or '' for g in (c.geom1,c.geom2)]
   if any(n.startswith('gripper0_') for n in names) and (a in FOOD or b in FOOD):released=False
   if a and b:graph[a].add(b);graph[b].add(a)
  assigned=set();burgers=[]
  for i in range(2):
   plate='plate'+str(i);pp=self.pose(plate)[0]
   inside={n for n in FOOD if np.max(abs(self.pose(n)[0][:2]-pp[:2]))<.045 and self.pose(n)[1][2,2]>.85}
   bottoms=[n for n in inside if kind(n)=='bottom' and plate in graph[n]];tops=[n for n in inside if kind(n)=='top']
   supported=set(bottoms);changed=True
   while changed:
    added={n for n in inside-supported if any(p in supported and self.pose(p)[0][2]<self.pose(n)[0][2]-.002 for p in graph[n])};changed=bool(added);supported|=added
   totals={k:sum(self.portions[n] for n in supported if kind(n)==k) for k in ('meat','vegetable')}
   assembly=len(bottoms)==1 and len(tops)==1 and tops[0] in supported and any(kind(n) in ('meat','vegetable') for n in graph[tops[0]])
   if assembly:assembly=all(self.pose(bottoms[0])[0][2]<self.pose(n)[0][2]<self.pose(tops[0])[0][2] for n in supported if n in self.portions)
   burgers.append(dict(parts=sorted(supported),portions=totals,assembly=bool(assembly)));assigned|=supported
  balance=all(abs(burgers[0]['portions'][k]-burgers[1]['portions'][k])<=.2 and all(.85<=b['portions'][k]<=1.15 for b in burgers) for k in ('meat','vegetable'))
  success=bool(balance and released and all(b['assembly'] for b in burgers) and assigned==set(FOOD))
  return dict(success=success,burgers=burgers,balanced=balance,released=released,all_food_used=assigned==set(FOOD))
 def _check_success(self):return self.evaluator_status()['success']
 def reference_assembly(self,unbalanced=False):
  """Assigned design/scoring fixture, never expert actions or a successful demo."""
  for i in range(2):
   p=self.pose('plate'+str(i))[0]+[0,0,.0065];self.put('bottom'+str(i),p)
   z=HEIGHTS['bottom']
   for k in ('meat','vegetable'):
    ids=([0,2] if i==0 else [1,3]) if unbalanced else [2*i,2*i+1]
    widths=[WIDTHS[self.sizes[k+str(j)]] for j in ids];total=sum(widths);cursor=-total/2
    for j,w in zip(ids,widths):self.put(k+str(j),p+[0,cursor+w/2,z+.0002]);cursor+=w
    z+=HEIGHTS[k]
   self.put('top'+str(i),p+[0,0,z+.0004])
  self.sim.forward()
