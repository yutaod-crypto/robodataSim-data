"""Task 11 scene prototype. Benchmark scoring awaits manipulation/visibility gates."""
import numpy as np
import mujoco
from .history import LabelHistory
from scipy.spatial.transform import Rotation as R
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from custom_tasks.base_env import CustomTaskEnv
from ..assets.objects import Prop
from ..assets.build import COLORS
class Placement:
 def sample(self):return {}
class HiddenLabelSorting(CustomTaskEnv):
 def __init__(self,robots='Panda',control_mode='joint',**kwargs):
  self.control_mode=control_mode;self.label_classes=np.zeros(2,dtype=int);self.label_class=0;self.history=LabelHistory([0,0])
  if control_mode=='joint':kwargs.setdefault('controller_configs',dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP')))))
  kwargs.setdefault('camera_names',['robot0_eye_in_hand']);kwargs.setdefault('table_full_size',(.9,1.,.05));kwargs.setdefault('horizon',12000)
  super().__init__(robots=robots,**kwargs)
 def _create_task_objects(self):
  self.packages=[Prop('package','label_package'+str(i),False) for i in range(2)]
  self.package=self.packages[0];self.pad=Prop('inspection_pad','label_pad');self.station=Prop('station','label_station');self.trays=[Prop('tray_'+str(i),'label_tray'+str(i)) for i in range(3)]
  return self.packages+[self.pad,self.station]+self.trays
 def _task_placement_initializer(self,objects):return Placement()
 def _setup_references(self):
  super()._setup_references();m=self.sim.model
  self.package_ids=[m.body_name2id(o.root_body) for o in self.packages];self.label_gids=[m.geom_name2id(o.naming_prefix+'hidden_label_ink') for o in self.packages]
  self.package_id=self.package_ids[0];self.pad_id=m.body_name2id(self.pad.root_body);self.station_id=m.body_name2id(self.station.root_body);self.tray_ids=[m.body_name2id(o.root_body) for o in self.trays];self.scale_addr=m.get_joint_qpos_addr(self.station.naming_prefix+'scale_slide');self.label_gid=m.geom_name2id(self.package.naming_prefix+'hidden_label_ink');self.display_gids=[[m.geom_name2id(self.station.naming_prefix+'digit_'+str(i)+'_'+str(j)) for j in range(7)] for i in range(3)]
 def _reset_internal(self):
  ManipulationEnv._reset_internal(self)
  if not self.deterministic_reset:
   rng=self.rng;self.label_classes=rng.integers(3,size=2);self.label_class=int(self.label_classes[0])
   for gid,label in zip(self.label_gids,self.label_classes):self.sim.model.geom_rgba[gid]=COLORS[label]
   # Sample whole layouts with actual projected package footprints and fixture margins.
   for attempt in range(1000):
    tray_slots=np.array([[-.36,.24],[-.16,.24],[.04,.24]])[rng.permutation(3)]
    fixture_xy=np.array([[-.29,0],[.055,-.19],*tray_slots])+rng.uniform(-.018,.018,(5,2))
    fixture_xy[0]=rng.uniform([-.32,-.005],[-.23,.055])
    fixture_xy[1]=rng.uniform([.005,-.255],[.085,-.135])
    slots=np.array([[-.35,-.29],[-.30,-.13]])[rng.permutation(2)]
    package_xy=slots+rng.uniform(-.018,.018,(2,2));yaws=rng.uniform(-.18,.18,2)
    half=np.array([[.064,.061],[.096,.068],*[ [.071,.091] ]*3]+[[abs(np.cos(y))*.04+abs(np.sin(y))*.028,abs(np.sin(y))*.04+abs(np.cos(y))*.028] for y in yaws])
    xy=np.vstack([fixture_xy,package_xy]);bounds=np.array([.45,.50])
    if np.any(np.abs(xy)+half>bounds):continue
    if any(np.all(np.abs(pos-[-.28,-.39])<extent+[.055,.045]+.008) for pos,extent in zip(xy,half)):continue
    if any(np.all(np.abs(xy[i]-xy[j])<half[i]+half[j]+.008) for i in range(7) for j in range(i)):continue
    break
   else:raise RuntimeError('Could not sample separated task layout')
   self.reset_rejections=attempt
   for bid,pos in zip([self.pad_id,self.station_id,*self.tray_ids],fixture_xy):
    self.sim.model.body_pos[bid]=self.table_offset+np.r_[pos,.001]
   for i,package in enumerate(self.packages):
    q=(R.from_euler('z',yaws[i])*R.from_euler('x',np.pi)).as_quat()[[3,0,1,2]]
    self.sim.data.set_joint_qpos(package.naming_prefix+'joint0',np.r_[self.table_offset+np.r_[package_xy[i],.037],q])
   self.sim.data.qpos[self.scale_addr]=-.025*9.81/450.
  self.sim.forward();self.update_scale_display();self.history=LabelHistory(self.label_classes)
 def scale_mass_g(self):return max(0.,(-float(self.sim.data.qpos[self.scale_addr])*450/9.81-.025)*1000)
 def update_scale_display(self):
  masks=[(0,2,3,4,5,6),(4,6),(0,1,2,4,5),(0,1,2,4,6),(1,3,4,6),(0,1,2,3,6),(0,1,2,3,5,6),(0,4,6),tuple(range(7)),(0,1,2,3,4,6)]
  text=f'{min(999,int(round(self.scale_mass_g()))):03d}'
  for ids,char in zip(self.display_gids,text):
   for j,gid in enumerate(ids):self.sim.model.geom_rgba[gid]=(.52,.76,.65,1) if j in masks[int(char)] else (.055,.16,.14,1)
 def _post_action(self,action):
  self.update_scale_display();self.history.update(self.measurements());return super()._post_action(action)
 def label_visible(self,i):
  m=self.sim.model._model;d=self.sim.data._data;cam=self.sim.model.camera_name2id('robot0_eye_in_hand')
  gid=self.label_gids[i];r=d.geom_xmat[gid].reshape(3,3);point=d.geom_xpos[gid];origin=d.cam_xpos[cam];cr=d.cam_xmat[cam].reshape(3,3)
  if np.dot(-r[:,2],origin-point)<=0:return False
  points=np.array([point+r@[x,y,-.0001] for x in [-.006,0,.006] for y in [-.006,0,.006]])
  local=(points-origin)@cr;depth=-local[:,2]
  if np.any(depth<=.01):return False
  focal=240/np.tan(np.deg2rad(m.cam_fovy[cam])/2);pixels=local[:,:2]/depth[:,None]*focal+[320,240]
  if np.any(pixels.min(0)<[0,0]) or np.any(pixels.max(0)>[640,480]) or np.prod(np.ptp(pixels,axis=0))<50:return False
  hits=0;group=np.array([0,1,1,0,0,0],dtype=np.uint8)
  for p in points:
   direction=p-origin;direction/=np.linalg.norm(direction);hit=np.array([-1],dtype=np.int32)
   mujoco.mj_ray(m,d,origin,direction,group,1,-1,hit)
   hits+=int(hit[0]==gid)
  return hits>=5
 def measurements(self):
  d=self.sim.data;poses=[d.body_xpos[b].copy() for b in self.package_ids];rots=[d.body_xmat[b].reshape(3,3) for b in self.package_ids]
  released=[not self._check_grasp(self.robots[0].gripper,o) for o in self.packages];upright=[bool(r[2,2]>.96) for r in rots]
  pad=d.body_xpos[self.pad_id];order=np.argsort([p[2] for p in poses]);low,high=[poses[i] for i in order]
  stacked=bool(all(released) and all(upright) and np.linalg.norm(low[:2]-pad[:2])<.028 and np.linalg.norm(high[:2]-low[:2])<.015 and abs(low[2]-pad[2]-.009)<.005 and abs(high[2]-low[2]-.036)<.005)
  station=d.body_xpos[self.station_id];scale=station+[-.021,0,.056+float(d.qpos[self.scale_addr])];mass=self.scale_mass_g();on_scale=[];in_trays=[]
  for i,(p,r) in enumerate(zip(poses,rots)):
   corners=np.array([[x,y,0] for x in [-.04,.04] for y in [-.028,.028]])@r.T+p
   fit=np.all(np.abs(corners[:,:2]-scale[:2])<np.array([.052,.044])+.001)
   on_scale.append(bool(fit and upright[i] and released[i] and abs(p[2]-scale[2])<.004 and 80<mass<115))
   row=[]
   for bid in self.tray_ids:
    center=d.body_xpos[bid];fit=np.all(np.abs(corners[:,:2]-center[:2])<np.array([.065,.085])+.001)
    row.append(bool(fit and upright[i] and released[i] and abs(p[2]-center[2]-.006)<.006))
   in_trays.append(row)
  return dict(time=float(d.time),visible=[self.label_visible(i) for i in range(2)],released=released,upright=upright,stacked=stacked,on_scale=on_scale,mass_g=mass,in_trays=in_trays)
 def _check_success(self):return self.history.success(self.measurements())
 def evaluator_status(self):return dict(metric_version='label-memory-v1',success=self._check_success(),history=self.history.export(),measurements=self.measurements())
 def export_episode_context(self):return dict(labels=self.label_classes.tolist(),history=self.history.export())
 def restore_episode_context(self,c):self.label_classes=np.array(c['labels']);self.label_class=int(self.label_classes[0]);self.history.restore(c['history'])
