"""Shared rigid-object inventory scene; no task state is modified by scoring."""
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation as R
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from custom_tasks.base_env import CustomTaskEnv
from custom_tasks.allocation_assets import Prop

class EmptyPlacement:
    def sample(self): return {}

class DiscreteAllocation(CustomTaskEnv):
    def __init__(self,asset_root=None,**kwargs):
        self.asset_root=Path(asset_root) if asset_root else self.ROOT/'assets'
        self.control_mode='joint'
        kwargs.pop('robots',None)
        kwargs.setdefault('controller_configs',dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP')))))
        kwargs.setdefault('table_full_size',(.9,1.,.05))
        kwargs.setdefault('camera_names',['robot0_eye_in_hand'])
        super().__init__(robots='Panda',**kwargs)
    def _task_placement_initializer(self,objects):return EmptyPlacement()
    def _setup_references(self):
        super()._setup_references()
        self.ids={n:self.sim.model.body_name2id(o.root_body) for n,o in self.objects.items()}
        m=self.sim.model._model
        self.geoms={n:[i for i in range(m.ngeom) if m.geom_bodyid[i]==b and m.geom_contype[i]] for n,b in self.ids.items()}
    def _reset_internal(self):
        ManipulationEnv._reset_internal(self)
        if not self.deterministic_reset:self.sample_layout()
        self.sim.forward()
    def put_reset(self,name,pos,yaw=0):
        obj=self.objects[name];quat=R.from_euler('z',yaw).as_quat()[[3,0,1,2]]
        if name in getattr(self,"movable",self.items):self.sim.data.set_joint_qpos(obj.joints[0],np.r_[pos,quat])
        else:
            self.sim.model.body_pos[self.ids[name]]=pos
            self.sim.model.body_quat[self.ids[name]]=quat
    def pose(self,name):
        b=self.ids[name]
        return self.sim.data.body_xpos[b].copy(),self.sim.data.body_xmat[b].reshape(3,3).copy()
    def released(self,name):
        return not self._check_grasp(self.robots[0].gripper,self.objects[name].contact_geoms)
    def contact(self,name,target):
        a=set(self.geoms[name]);b=set(self.geoms[target])
        return any(c.dist<.001 and ((c.geom1 in a and c.geom2 in b) or (c.geom2 in a and c.geom1 in b)) for c in self.sim.data.contact[:self.sim.data.ncon])
    def _check_success(self):return self.status()['success'] if hasattr(self,'ids') and hasattr(self,'reset_manifest') else False
    def reward(self,action=None):return float(self._check_success())
    def export_episode_context(self):
        return dict(reset_manifest=self.reset_manifest,instruction=self.instruction,kind=self.KIND)
    def restore_episode_context(self,c):
        self.reset_manifest=c['reset_manifest'];self.instruction=c['instruction']
    def actual_poses(self):
        return {n:dict(position=self.pose(n)[0].tolist(),rotation=self.pose(n)[1].tolist()) for n in self.objects}
