"""Trusted AMP simulator adapter. Exposes sensor observations and robot geometry only.
No demonstration actions, task object poses, segmentation labels, or expert code are sent.
"""
from pathlib import Path
import sys, os, json, dataclasses
os.environ.setdefault('MUJOCO_GL','egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS','1')
from portable_scene import make_scene,mujoco,task_spec
import numpy as np
from amp.robots.capgym.adapter import CameraImage,Frame
from amp.robots.capgym.official_model import export
from amp.robots.capgym import embodiment_robosuite as ER
from amp.contracts.embodiment import Kinematics,CameraSpec,WorkspaceSpec
from amp.link.robot import description_sha256
CAMS=('ego','robot0_eye_in_hand','wrist_lower')
NAME='horizonlogic_panda'
TASK=os.environ['AMP_TASK']
WIDTH,HEIGHT=800,512
class HorizonAdapter:
    features=('grade',)
    visual_profile='enhanced-lunchbox-v1'
    scoring_profile='original'
    def __init__(self):
        self.task_spec=task_spec(TASK)
        self.env=None;self.renderer=None;self.steps=0;self.spec=None;self.task=None
        self.load(TASK)
    def close(self):
        if self.renderer is not None:self.renderer.close();self.renderer=None
        if self.env is not None:self.env.close();self.env=None
        self.task=None
    def load(self,task):
        if task!=TASK:raise ValueError('Task does not match configured task')
        if self.env is not None:return
        self.env=make_scene(self.task_spec,int(os.environ['AMP_EVAL_EPISODE']),visual_profile=self.visual_profile,scoring_profile=self.scoring_profile)
        self.task=task;self.steps=0
        self.m=self.env.sim.model._model;self.d=self.env.sim.data._data;self.robot=self.env.robots[0]
        self.ids=self.robot._ref_joint_pos_indexes;self.fids=self.robot._ref_gripper_joint_pos_indexes['right']
        self.base=self.env.sim.model.body_name2id(ER.ROOT)
        self.ee=self.env.sim.model.body_name2id(ER.EE_LINK)
        self.flange=self.env.sim.model.body_name2id(ER.FLANGE_LINK)
        ctrl=self.robot.composite_controller.part_controllers['right']
        assert ctrl.name=='JOINT_POSITION' and ctrl.input_type=='absolute'
        assert abs(self.env.control_freq-20)<1e-9
        self.description,self.meshes=export(self.m,mount=False,mount_prefix=ER.MOUNT_PREFIX)
        old=ER.capx_robosuite_panda()
        T=np.linalg.inv(self.body_pose(self.flange))@self.body_pose(self.ee)
        arm=dataclasses.replace(old.arms[0],q_home=tuple(self.d.qpos[self.ids]),kinematics=Kinematics('chain',description_sha256(self.description,self.meshes)))
        hand=dataclasses.replace(old.end_effectors[0],T_flange_ee=tuple(T.ravel()),T_ee_tcp=tuple(np.eye(4).ravel()))
        # Enable the upstream depth-based support-plane estimator. This is a
        # broad search volume, not an injected simulator table/object height.
        self.spec=dataclasses.replace(old,name=NAME,arms=(arm,),end_effectors=(hand,),cameras=tuple(CameraSpec(c,WIDTH,HEIGHT,mount='arm' if c!='ego' else 'root',depth=True,role='wrist' if c!='ego' else 'scene') for c in CAMS),workspace=WorkspaceSpec(support='table',box=(-.5,1.2,-1,1,-.3,1.2),table_region=(.15,1.0,.8,-.3,.1,-.3,.1)))
        self.m.vis.global_.offwidth=max(WIDTH,self.m.vis.global_.offwidth);self.m.vis.global_.offheight=max(HEIGHT,self.m.vis.global_.offheight)
        self.renderer=mujoco.Renderer(self.m,height=HEIGHT,width=WIDTH)
        self.option=mujoco.MjvOption();self.option.geomgroup[0]=0
        self.unit={'max_steps':self.horizon(),'source':'HorizonLogic development initial-state package','reset_index':0}
    def body_pose(self,i):
        T=np.eye(4);T[:3,:3]=self.d.xmat[i].reshape(3,3);T[:3,3]=self.d.xpos[i];return T
    def embodiment(self):return self.spec
    def robot_description(self):return self.description,self.meshes
    def control_dt(self):return .05
    def horizon(self):return int(self.task_spec['proposed_max_control_steps'])
    def success_checks(self):return 'step'
    def success(self):
        ok=bool(self.env._check_success());return ok,float(ok)
    def tasks(self):
        return [{'name':TASK,'instruction':'Inspect the lunchbox. Discard any leftovers before wiping any stains, then pack the milk carton, fruit, sandwich and snack into the lunchbox and close its lid.','attributes':['horizonlogic','development','enhanced'],'episode_length_s':self.horizon()*.05}]
    def reset(self,episode):
        if episode!=0:raise ValueError('Only development index 0; held-out states unavailable')
        self.close();self.load(TASK)
    def observe(self):
        root_inv=np.linalg.inv(self.body_pose(self.base));T=root_inv@self.body_pose(self.ee)
        quat=np.zeros(4);mujoco.mju_mat2Quat(quat,T[:3,:3].ravel())
        cams={}
        for c in CAMS:
            ci=self.env.sim.model.camera_name2id(c)
            self.renderer.disable_depth_rendering();self.renderer.update_scene(self.d,camera=c,scene_option=self.option)
            rgb=self.renderer.render().copy();self.renderer.enable_depth_rendering();depth=self.renderer.render().copy();self.renderer.disable_depth_rendering()
            Tc=np.eye(4);Tc[:3,:3]=self.d.cam_xmat[ci].reshape(3,3)@np.diag([1,-1,-1]);Tc[:3,3]=self.d.cam_xpos[ci]
            f=HEIGHT/2/np.tan(np.deg2rad(self.m.cam_fovy[ci])/2)
            K=np.array([[f,0,WIDTH/2],[0,f,HEIGHT/2],[0,0,1.]])
            cams[c]=CameraImage(rgb=rgb,depth=depth.astype(np.float32),K=K,T_root_cam=root_inv@Tc)
        return Frame(q=self.d.qpos[self.ids].copy(),grippers={ER.HAND:float(np.clip(1-self.d.qpos[self.fids[0]]/.04,0,1))},ee={ER.HAND:(T[:3,3].copy(),quat)},cameras=cams,contacts_unavailable=True)
    def apply(self,action):
        a=np.asarray(action,dtype=float)
        if a.shape!=(8,) or not np.isfinite(a).all() or not 0<=a[7]<=1:raise ValueError('Expected 7 absolute joint targets and closed fraction [0,1]')
        self.env.step(np.r_[a[:7],2*a[7]-1]);self.steps+=1
    def sim_steps(self):return self.steps
    def provenance(self):return {'benchmark':'HorizonLogic','stage':'development','visual_profile':self.visual_profile,'camera_resolution':[WIDTH,HEIGHT],'robot_unchanged':True,'expert_actions_accessed':False}

def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('--check',type=Path);p.add_argument('--server');p.add_argument('--output',type=Path)
    a=p.parse_args();adapter=HorizonAdapter()
    try:
        if a.check:
            from PIL import Image
            a.check.mkdir(parents=True,exist_ok=True)
            frame=adapter.observe();spec=adapter.embodiment()
            for name,cam in frame.cameras.items():Image.fromarray(cam.rgb).save(a.check/(name+'.png'))
            (a.check/'embodiment.json').write_text(json.dumps(spec.to_dict(),indent=2))
            (a.check/'robot_description.json').write_text(json.dumps(adapter.description.to_dict(),indent=2))
            report={'passed':True,'cameras':{k:{'shape':list(v.rgb.shape),'K':v.K.tolist(),'depth_finite':bool(np.isfinite(v.depth).all())} for k,v in frame.cameras.items()},'control_hz':20,'max_control_steps':adapter.horizon(),'initial_success':adapter.success()[0],'robot_description_sha256':description_sha256(adapter.description,adapter.meshes),'joint_positions':frame.q.tolist(),'gripper_closed_fraction':frame.grippers,'ee':{k:[x.tolist() for x in v] for k,v in frame.ee.items()},'controller':'absolute JOINT_POSITION','production_physics_unchanged':True}
            (a.check/'check.json').write_text(json.dumps(report,indent=2));print(json.dumps(report),flush=True)
        else:
            from amp.link.client import LinkClient
            from amp.robots.capgym.client import run_benchmark,wire_idle
            link=LinkClient(a.server,client='horizonlogic',embodiment=adapter.embodiment(),robot=adapter.robot_description(),features=('grade',))
            wire_idle(link,adapter)
            link.hello()
            run_benchmark(link,adapter,str(a.output),episodes_per_task=50,policy_label='AMP1 HorizonLogic portable',adapter_name='horizonlogic',depth_stride=2)
    finally:adapter.close()
if __name__=='__main__':main()
