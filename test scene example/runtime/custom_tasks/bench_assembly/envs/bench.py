"""Task35 three-piece coffee table, with state-derived ordering history."""
from pathlib import Path
import copy
import numpy as np
from scipy.spatial.transform import Rotation as R
from robosuite.models.objects import MujocoXMLObject
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from custom_tasks.base_env import CustomTaskEnv
ROOT=Path(__file__).resolve().parents[1]
class Placement:
 def sample(self):return {}
class BenchAssembly(CustomTaskEnv):
 metric_version='coffee_table_flip_assembly_v5'
 def __init__(self,variant=None,**kw):
  self.control_mode='joint'
  kw.setdefault('controller_configs',dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP')))))
  kw.setdefault('table_full_size',(.9,1.,.05));kw.setdefault('table_friction',(1.5,.005,.0001))
  self.instruction='Turn the tabletop over to expose its underside clips. Insert both black leg frames, then turn the assembled table upright and place it in the green area.'
  self.configure_variant(variant or {})
  super().__init__(robots='Panda',**kw)
 def configure_variant(self,variant):
  self.variant=dict(top_length_m=.264,top_depth_m=.144,leg_extension_m=0.,assembly_center=[-.15,0.],destination=[-.15,.22],frame_xy_jitter=.008,frame_yaw=.08,frame_slots=[[-.30,-.22],[-.06,-.22]],layout_id='both_right')
  self.variant.update(copy.deepcopy(variant))
  self.top_length=float(self.variant['top_length_m']);self.top_depth=float(self.variant['top_depth_m']);self.leg_extension=float(self.variant['leg_extension_m'])
  self.socket_x=.09*self.top_length/.264;self.frame_drop=.077+self.leg_extension;self.final_root_z=.801+self.frame_drop
  self.assembly_center=np.array(self.variant['assembly_center']);self.destination=np.array(self.variant['destination'])
  slots=np.asarray(self.variant['frame_slots'],dtype=float)
  if slots.shape!=(2,2) or not np.isfinite(slots).all():raise ValueError('frame_slots must contain two finite world XY positions')
 def frame_offset(self,name):return np.array([(-1 if name=='left' else 1)*self.socket_x,0,-self.frame_drop])
 def _create_task_objects(self):
  self.parts=[MujocoXMLObject(str(ROOT/'assets'/('seat.xml' if name=='seat' else 'frame.xml')),name=name,joints='default',obj_type='all',duplicate_collision_geoms=False) for name in ('left','right','seat')]
  for obj in self.parts:
   # Change outer dimensions while retaining the validated clip and pinch widths.
   # Source XML stays immutable; the fully parameterized model is saved per demo.
   for node in obj.get_obj().iter():
    name=node.get('name','').removeprefix(obj.name+'_')
    if node.tag=='geom':
     pos=np.fromstring(node.get('pos','0 0 0'),sep=' ')
     if obj.name=='seat':
      if name.startswith('plank'):
       if node.get('type')=='box':
        size=np.fromstring(node.get('size'),sep=' ');size[:2]=[self.top_length/2,self.top_depth/2];node.set('size',' '.join(map(str,size)))
       if node.get('mass'):node.set('mass',str(float(node.get('mass'))*self.top_length/.264*self.top_depth/.144))
      elif abs(pos[0])>.05:pos[0]+=np.sign(pos[0])*(self.socket_x-.09)
     else:
      if name.startswith('leg'):
       pos[2]+=self.leg_extension/2
       size=np.fromstring(node.get('size'),sep=' ');size[2]+=self.leg_extension/2;node.set('size',' '.join(map(str,size)))
       if node.get('mass'):node.set('mass',str(float(node.get('mass'))*(1+self.leg_extension/.07)))
      elif name.startswith(('crossbar','tenon')):pos[2]+=self.leg_extension
     node.set('pos',' '.join(map(str,pos)))
    elif node.tag=='body' and name.startswith('catch'):
     pos=np.fromstring(node.get('pos'),sep=' ');pos[2]+=self.leg_extension;node.set('pos',' '.join(map(str,pos)))
   for resource in obj.asset:
    if resource.get('file'):resource.set('file',str(ROOT/'assets'/Path(resource.get('file')).name))
    if obj.name=='seat' and resource.tag=='mesh' and 'plank' in resource.get('name',''):
     resource.set('scale',f'{self.top_length/.264} {self.top_depth/.144} 1')
  return self.parts
 def edit_model_xml(self,xml):
  import xml.etree.ElementTree as E
  tree=E.fromstring(super().edit_model_xml(xml))
  for resource in tree.find('asset'):
   file=resource.get('file')
   if file and (ROOT/'assets'/Path(file).name).is_file():resource.set('file',str(ROOT/'assets'/Path(file).name))
  return E.tostring(tree,encoding='unicode')
 def _task_placement_initializer(self,objects):return Placement()
 def _load_model(self):
  super()._load_model()
  import xml.etree.ElementTree as E
  # Passive staging battens expose the tabletop edge for a natural side pinch.
  # They remain fixed and visible throughout the episode, outside the final zone.
  for sign in (-1,1):
   E.SubElement(self.model.worldbody,'geom',name=f'staging_batten{sign}',type='box',pos=f'{self.assembly_center[0]+sign*self.socket_x} {self.assembly_center[1]} .85',size='.035 .035 .05',rgba='.60 .57 .52 1',group='1',friction='1 .005 .0001')
  for name,center,color in [('assembly',self.assembly_center,'.67 .62 .50 1'),('destination',self.destination,'.16 .60 .32 1')]:
   for axis in (0,1):
    for sign in (-1,1):
     half=[self.top_length/2+.013,self.top_depth/2+.003];pos=[*center,.8003];pos[axis]+=sign*half[axis];size=[*half,.0002];size[axis]=.001
     E.SubElement(self.model.worldbody,'geom',name=f'{name}{axis}{sign}',type='box',pos=' '.join(map(str,pos)),size=' '.join(map(str,size)),rgba=color,group='1',contype='0',conaffinity='0')
 def put(self,name,pos,yaw=0,rotation=None):
  obj=next(o for o in self.parts if o.name==name)
  joint=next(j for j in obj.joints if isinstance(self.sim.model.get_joint_qpos_addr(j),tuple))
  rot=R.from_euler('z',yaw) if rotation is None else R.from_matrix(rotation)
  self.sim.data.set_joint_qpos(joint,np.r_[pos,rot.as_quat()[[3,0,1,2]]]);self.sim.data.set_joint_qvel(joint,np.zeros(6))
 def _reset_internal(self):
  ManipulationEnv._reset_internal(self)
  if not self.deterministic_reset:
   # Robot faces +X: +Y is its left. Layout slots change occupied locations;
   # the identity shuffle below is independent of that spatial variation.
   frame_slots=copy.deepcopy(self.variant['frame_slots'])
   if self.rng.random()<.5:frame_slots.reverse()
   for name,xy in [('left',frame_slots[0]),('right',frame_slots[1]),('seat',self.assembly_center)]:
    yaw=self.rng.uniform(-.08 if name=='seat' else -self.variant['frame_yaw'],.08 if name=='seat' else self.variant['frame_yaw'])
    jitter=.008 if name=='seat' else self.variant['frame_xy_jitter']
    self.put(name,[*(np.array(xy)+self.rng.uniform(-jitter,jitter,2)),.899 if name=='seat' else .901+self.leg_extension],rotation=R.from_euler('z',yaw).as_matrix()@(np.eye(3) if name=='seat' else R.from_euler('x',np.pi).as_matrix()))
  self.sim.forward();self.reset_manifest={o.name:dict(position=self.pose(o.name)[0].tolist(),rotation=self.pose(o.name)[1].tolist()) for o in self.parts}
  self.reset_manifest['variant']=copy.deepcopy(self.variant)
  self.history=[];self.violations=[];self.frames_seen=[];self.top_seen=False;self.transfer_seen=False;self.underside_seen=False
 def pose(self,name):
  obj=next(o for o in self.parts if o.name==name);bid=self.sim.model.body_name2id(obj.root_body)
  return self.sim.data.body_xpos[bid].copy(),self.sim.data.body_xmat[bid].reshape(3,3).copy()
 def geometry_status(self):
  p,r=self.pose('seat');errors={}
  for name,x in [('left',-.09),('right',.09)]:
   q,s=self.pose(name)
   # The frame and its connector are symmetric under a half turn around Z.
   angle=min(R.from_matrix(r.T@s@R.from_euler('z',a).as_matrix()).magnitude() for a in (0,np.pi))
   errors[name]=dict(position_error=float(np.linalg.norm(q-(p+r@self.frame_offset(name)))),angle_error=float(angle))
  return dict(parts=errors,seat_upright=bool(r[2,2]>.97),geometry_assembled=bool(all(v['position_error']<.012 and v['angle_error']<.15 for v in errors.values()) and r[2,2]>.97))
 def contact_pairs(self):
  return [(self.sim.model.geom_id2name(c.geom1) or '',self.sim.model.geom_id2name(c.geom2) or '') for c in self.sim.data.contact[:self.sim.data.ncon] if c.dist<.001]
 def supported(self,name):
  return any((a.startswith(name+'_') and b=='table_collision') or (b.startswith(name+'_') and a=='table_collision') for a,b in self.contact_pairs())
 def released(self,name):
  # Any finger/palm contact counts as still being handled, not only a full pinch.
  return not any((a.startswith(name+'_') and b.startswith('gripper')) or (b.startswith(name+'_') and a.startswith('gripper')) for a,b in self.contact_pairs())
 def frame_ready(self,name):
  g=self.geometry_status()['parts'][name]
  contact=any((a.startswith(name+'_') and b.startswith('seat_')) or (b.startswith(name+'_') and a.startswith('seat_')) for a,b in self.contact_pairs())
  return bool(g['position_error']<.012 and g['angle_error']<.15 and contact and self.released(name))
 def update_history(self):
  p,r=self.pose('seat');t=float(self.sim.data.time)
  if not self.underside_seen and r[2,2]<-.97:
   self.underside_seen=True;self.history.append(dict(event='underside_exposed',time=t))
  ready={n:self.frame_ready(n) for n in ('left','right')}
  for n in ready:
   if ready[n] and n not in self.frames_seen:
    if not(self.underside_seen and r[2,2]<-.9):self.violations.append('frame_installed_without_exposed_underside')
    self.frames_seen.append(n);self.history.append(dict(event=n+'_clipped',time=t))
  if not self.top_seen and all(ready.values()) and len(self.frames_seen)==2:
   self.top_seen=True;self.history.append(dict(event='both_frames_installed',time=t))
  if not self.transfer_seen and self.underside_seen and r[2,2]>-.7:
   g=self.geometry_status();attached=all(v['position_error']<.014 and v['angle_error']<.15 for v in g['parts'].values())
   if not(self.top_seen and attached):
    violation='turn_before_both_frames' if not self.top_seen else 'connection_lost_at_turnover'
    if violation not in self.violations:self.violations.append(violation)
   self.transfer_seen=True;self.history.append(dict(event='turnover_started',time=t))
 def _post_action(self,a):self.update_history();return super()._post_action(a)
 def status(self):
  g=self.geometry_status();p,r=self.pose('seat')
  at_target=bool(np.linalg.norm(p[:2]-self.destination)<.018 and abs(p[2]-self.final_root_z)<.012)
  released=all(self.released(n) for n in ('left','right','seat'));supported=all(self.supported(n) for n in ('left','right'))
  ok=bool(g['geometry_assembled'] and at_target and released and supported and self.top_seen and self.transfer_seen and len(self.frames_seen)==2 and not self.violations)
  return dict(success=ok,metric_version=self.metric_version,geometry=g,at_target=at_target,released=released,feet_supported=supported,history=copy.deepcopy(self.history),violations=list(self.violations))
 def _check_success(self):return self.status()['success'] if hasattr(self,'history') else False
 def export_episode_context(self):return copy.deepcopy({k:getattr(self,k) for k in ('history','violations','frames_seen','top_seen','transfer_seen','underside_seen','reset_manifest','variant')})
 def restore_episode_context(self,c):
  if 'variant' in c:self.configure_variant(c['variant'])
  for k,v in c.items():setattr(self,k,copy.deepcopy(v))
