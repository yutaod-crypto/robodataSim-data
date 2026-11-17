"""Tighter real-prop successor; preserves the original DeliveryBoxPacking environment."""
import numpy as np
from custom_tasks.base_env import CustomTaskEnv
from ..assets.objects import ShallowBox,PackingProp,PoseSampler,bounds
from ..assets.workspace import BOX_XY


class DeliveryBoxPackingV2(CustomTaskEnv):
    def __init__(self,robots='Panda',**kwargs):
        kwargs.setdefault('table_full_size',(1.1,1.1,.05));super().__init__(robots=robots,**kwargs)
    def _load_model(self):
        super()._load_model()
        import xml.etree.ElementTree as ET
        from ..assets.workspace import XY
        x0,x1,y0,y1=XY;z=float(self.table_offset[2])+.0005
        # Purely visual paint; it must not change the physical reach/packing task.
        for name,pos,size,color in [
            ('pickup_zone',[(x0+x1)/2,(y0+y1)/2,z],[(x1-x0)/2,(y1-y0)/2,.0001],'0.1 0.8 0.35 0.18'),
            ('pickup_x0',[x0,(y0+y1)/2,z+.0002],[.001,(y1-y0)/2,.0001],'0.05 .65 .2 1'),
            ('pickup_x1',[x1,(y0+y1)/2,z+.0002],[.001,(y1-y0)/2,.0001],'0.05 .65 .2 1'),
            ('pickup_y0',[(x0+x1)/2,y0,z+.0002],[(x1-x0)/2,.001,.0001],'0.05 .65 .2 1'),
            ('pickup_y1',[(x0+x1)/2,y1,z+.0002],[(x1-x0)/2,.001,.0001],'0.05 .65 .2 1')]:
            ET.SubElement(self.model.worldbody,'geom',name=name,type='box',pos=' '.join(map(str,pos)),
                          size=' '.join(map(str,size)),rgba=color,contype='0',conaffinity='0',group='1')
    def _create_task_objects(self):
        self.box=ShallowBox();self.box.set_pos(self.table_offset+np.r_[BOX_XY,0.]);self.box.set_euler([0,0,np.pi/2])
        self.packages=[PackingProp(n) for n in ['cup','jar','bottle','spoon']]
        return [self.box]+self.packages
    def _task_placement_initializer(self,objects):return PoseSampler(self.packages,self.rng,self.table_offset)
    def _setup_references(self):
        super()._setup_references()
        self.box_id=self.sim.model.body_name2id(self.box.root_body)
        self.lid_addr=self.sim.model.get_joint_qpos_addr(self.box.lid_joint)
        self.lid_vel=self.sim.model.get_joint_qvel_addr(self.box.lid_joint)
        self.package_ids=[self.sim.model.body_name2id(o.root_body) for o in self.packages]
        self.geom_ids=[[self.sim.model.geom_name2id(n) for n in o.contact_geoms] for o in self.packages]
    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:self.sim.data.qpos[self.lid_addr]=2.443460953
        self.sim.forward()
    def packing_status(self):
        origin=self.sim.data.body_xpos[self.box_id];r=self.sim.data.body_xmat[self.box_id].reshape(3,3)
        rows=[]
        for obj,gids in zip(self.packages,self.geom_ids):
            low,high=bounds(self.sim.model,self.sim.data,gids,origin,r)
            velocity=self.sim.data.get_joint_qvel(obj.joints[0])
            clearance=float(min(np.min(low-[-.1252,-.1027,.0055]),np.min([.1252,.1027,.088]-high)))
            rows.append(dict(name=obj.name,inside=clearance>=0,clearance_m=clearance,low=low.tolist(),high=high.tolist(),
                             linear_speed=float(np.linalg.norm(velocity[:3])),angular_speed=float(np.linalg.norm(velocity[3:]))))
        angle=float(self.sim.data.qpos[self.lid_addr]);lid_speed=float(abs(self.sim.data.qvel[self.lid_vel]))
        closed=abs(angle)<.025
        released=not any(self._check_grasp(self.robots[0].gripper,obj) for obj in self.packages)
        motion_settled=lid_speed<.05 and all(o['linear_speed']<.03 and o['angular_speed']<.15 for o in rows)
        # Speeds remain diagnostics. Collection requires this packing predicate for 0.5 s.
        return dict(metric_version='delivery-box-v2-packing2',objects=rows,lid_closed=bool(closed),
                    lid_angle_rad=angle,lid_speed_rad_s=lid_speed,gripper_released=bool(released),
                    motion_settled_diagnostic=bool(motion_settled),
                    success=bool(closed and released and all(o['inside'] for o in rows)))
    def _check_success(self):return self.packing_status()['success']

    def _setup_observables(self):
        from robosuite.utils.observables import Observable,sensor
        obs=super()._setup_observables()
        def make_position(index):
            @sensor(modality='object')
            def position(cache):return self.sim.data.body_xpos[self.package_ids[index]].copy()
            return position
        def make_quaternion(index):
            @sensor(modality='object')
            def quaternion(cache):return self.sim.data.body_xquat[self.package_ids[index]][[1,2,3,0]].copy()
            return quaternion
        for i,obj in enumerate(self.packages):
            for suffix,fn in [('pos',make_position(i)),('quat',make_quaternion(i))]:
                key=obj.name+'_'+suffix;obs[key]=Observable(name=key,sensor=fn,sampling_rate=self.control_freq)
        @sensor(modality='object')
        def lid_angle(cache):return np.array([self.sim.data.qpos[self.lid_addr]])
        obs['lid_angle']=Observable(name='lid_angle',sensor=lid_angle,sampling_rate=self.control_freq)
        return obs
