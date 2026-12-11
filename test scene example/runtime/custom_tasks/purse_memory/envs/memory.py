"""Task 9: remember a hidden token's purse identity through rearrangement."""
import copy
import numpy as np
from custom_tasks.base_env import CustomTaskEnv
from ..assets.scale import SCALE
from ..assets.objects import Purse,Token,Cabinet,Tray
NAMES=('teal / one stripe','rust / two stripes','indigo / three stripes')
PHASES=('encode','conceal','store','recall','complete','failed')
class MemoryHistory:
    """Evaluator-only episode history. Not part of policy observations."""
    def __init__(self,target):
        self.target=int(target);self.phase='encode';self.first_open=None;self.stored_order=[];self.failure=None;self.events=[]
    def event(self,name,t,**kw):self.events.append(dict(event=name,time=float(t),**kw))
    def update(self,m):
        t=m['time'];inside=m['inside'];closed=np.asarray(m['lids'])<.008*SCALE
        if self.phase=='encode':
            if inside[self.target] and m['released_token'] and m['lids'][self.target]>.10*SCALE:
                self.event('token_deposited',t,purse=self.target);self.phase='conceal'
        elif self.phase=='conceal':
            if all(closed) and inside[self.target]:self.event('contents_hidden',t);self.phase='store'
        elif self.phase=='store':
            if not all(closed):self.failure='purse_opened_during_rearrangement'
            elif not inside[self.target]:self.failure='token_lost_during_rearrangement'
            else:
                for i,stored in enumerate(m['stored']):
                    if stored and i not in self.stored_order:self.stored_order.append(i);self.event('purse_stored',t,purse=i)
                if all(m['stored']) and m['released_all']:
                    self.phase='recall';self.event('recall_started',t)
        elif self.phase=='recall':
            opened=[i for i,v in enumerate(m['lids']) if v>.025*SCALE]
            if self.first_open is None and opened:
                self.first_open=opened[0] if len(opened)==1 else -1;self.event('first_open',t,purse=self.first_open)
                if self.first_open!=self.target:self.failure='wrong_first_purse'
            if self.first_open==self.target and m['token_in_tray'] and m['released_token']:
                self.phase='complete';self.event('retrieval_complete',t)
        if self.failure:self.phase='failed';self.event('failure',t,reason=self.failure)
    def export(self):return copy.deepcopy(self.__dict__)
    def restore(self,state):self.__dict__=copy.deepcopy(state)
class Placement:
    def __init__(self,env):self.env=env
    def sample(self):
        e=self.env;r=e.rng
        # Independent draws for identity, staging, slot assignment and order.
        e.target_purse=int(r.integers(3));e.slot_assignment=r.permutation(3);e.suggested_order=r.permutation(3)
        staging=r.permutation(3);e.reset_layout=[];result={}
        for i,purse in enumerate(e.purses):
            xy=np.array([-.31,(-.30,0,.30)[staging[i]]])+r.uniform(-.012,.012,2);yaw=float(np.pi/2+r.uniform(-.10,.10))
            e.reset_layout.append(dict(purse=i,xy=xy.tolist(),yaw=yaw))
            result[purse.name]=(e.table_offset+np.r_[xy,.002],[np.cos(yaw/2),0,0,np.sin(yaw/2)],purse)
        token_xy=np.array([-.47,-.12])+r.uniform([-.010,-.020],[.010,.020])
        token_yaw=float(r.uniform(-np.pi,np.pi))
        e.token_reset=dict(xy=token_xy.tolist(),yaw=token_yaw)
        e.initial_lid_angles=r.uniform(.115,.123,3)*SCALE
        result['token']=(e.table_offset+np.r_[token_xy,.002],[np.cos(token_yaw/2),0,0,np.sin(token_yaw/2)],e.token)
        return result
class PurseMemoryRecall(CustomTaskEnv):
    def __init__(self,robots='Panda',control_mode='osc',**kwargs):
        self.control_mode=control_mode
        if control_mode=='joint':
            kwargs.setdefault('controller_configs',dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP')))))
        elif control_mode!='osc':raise ValueError(control_mode)
        self.history=MemoryHistory(0);self.target_purse=0;self.slot_assignment=np.arange(3);self.suggested_order=np.arange(3)
        kwargs.setdefault('table_full_size',(1.1,1.1,.05));kwargs.setdefault('table_friction',(2.0,.01,.001));kwargs.setdefault('horizon',12000)
        super().__init__(robots=robots,**kwargs)
    def _create_task_objects(self):
        self.purses=[Purse(i) for i in range(3)];self.token=Token();self.cabinet=Cabinet();self.tray=Tray()
        return self.purses+[self.token,self.cabinet,self.tray]
    def _task_placement_initializer(self,objects):return Placement(self)
    def _setup_references(self):
        super()._setup_references();m=self.sim.model
        self.purse_ids=[m.body_name2id(p.root_body) for p in self.purses];self.token_id=m.body_name2id(self.token.root_body)
        self.cabinet_id=m.body_name2id(self.cabinet.root_body);self.tray_id=m.body_name2id(self.tray.root_body)
        self.lid_addr=[m.get_joint_qpos_addr(p.naming_prefix+'drawer_slide') for p in self.purses]
    def _reset_internal(self):
        from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
        ManipulationEnv._reset_internal(self)
        if not self.deterministic_reset:
            for pos,quat,obj in self.placement_initializer.sample().values():self.sim.data.set_joint_qpos(obj.naming_prefix+'joint0',np.r_[pos,quat])
            self.sim.model.body_pos[self.cabinet_id]=self.table_offset+[-.08,0,.001]
            self.sim.model.body_pos[self.tray_id]=self.table_offset+[-.47,.15,.001]
            for j,angle in zip(self.lid_addr,self.initial_lid_angles):self.sim.data.qpos[j]=angle
        self.history=MemoryHistory(self.target_purse);self.sim.forward()
    def purse_pose(self,i):
        d=self.sim.data;return d.body_xpos[self.purse_ids[i]].copy(),d.body_xmat[self.purse_ids[i]].reshape(3,3).copy()
    def token_vertices(self):
        d=self.sim.data;r=d.body_xmat[self.token_id].reshape(3,3);p=d.body_xpos[self.token_id]
        v=np.array([[x,y,z] for x in (-.016,.016) for y in (-.012,.012) for z in (0,.022)])
        return (v*SCALE)@r.T+p
    def goal_position(self,i):
        return self.sim.data.body_xpos[self.cabinet_id]+SCALE*np.array([.005,(-.23,0,.23)[self.slot_assignment[i]],.012])
    def measurements(self):
        d=self.sim.data;vertices=self.token_vertices();inside=[];stored=[]
        for i in range(3):
            p,r=self.purse_pose(i);local=(vertices-p)@r;local[:,0]+=d.qpos[self.lid_addr[i]]
            inside.append(bool(np.all(local.min(0)>=SCALE*np.array([-.062,-.048,.014])) and np.all(local.max(0)<=SCALE*np.array([.062,.048,.0725]))))
            goal=self.goal_position(i)
            # Upright within 8 degrees, footprint inside assigned cabinet bay.
            stored.append(bool(np.linalg.norm(p[:2]-goal[:2])<.022*SCALE and abs(p[2]-goal[2])<.004*SCALE and r[2,2]>.99 and abs(np.arctan2(r[1,0],r[0,0]))<.14))
        tr=self.sim.data.body_xpos[self.tray_id];v=vertices-tr
        in_tray=bool(np.all(v.min(0)>=SCALE*np.array([-.05,-.045,.005])) and np.all(v.max(0)<=SCALE*np.array([.05,.045,.04])))
        released_token=not self._check_grasp(self.robots[0].gripper,self.token)
        return dict(time=float(d.time),inside=inside,stored=stored,lids=[float(d.qpos[a]) for a in self.lid_addr],token_in_tray=in_tray,released_token=released_token,released_all=released_token and not any(self._check_grasp(self.robots[0].gripper,p) for p in self.purses))
    def _post_action(self,action):
        self.history.update(self.measurements());reward,done,info=super()._post_action(action)
        # No target/hidden-pose/containment diagnostics in policy-facing info.
        info.update(phase=self.history.phase)
        return reward,done or (not self.ignore_done and self.history.phase in ('complete','failed')),info
    def _check_success(self):return self.history.phase=='complete'
    def evaluator_status(self):
        return dict(metric_version='purse-memory-compact-v4',success=self._check_success(),recall_correct=self.history.first_open==self.target_purse,history=self.history.export(),measurements=self.measurements())
    def instruction(self):
        phase=self.history.phase
        if phase=='encode':return 'Put the gold key fob into the '+NAMES[self.target_purse]+' purse.'
        if phase=='conceal':return 'Close all three purses.'
        if phase=='store':return 'Arrange all closed purses in the cabinet using the displayed destination assignment.'
        if phase=='recall':return 'Remember where you put the key fob. Open that purse and place the fob in the silver tray.'
        return phase
    def _setup_observables(self):
        from robosuite.utils.observables import Observable,sensor
        obs=super()._setup_observables()
        @sensor(modality='task')
        def phase(cache):return np.eye(len(PHASES))[PHASES.index(self.history.phase)]
        @sensor(modality='task')
        def initial_target_cue(cache):return np.eye(3)[self.target_purse] if self.history.phase=='encode' else np.zeros(3)
        @sensor(modality='task')
        def storage_assignment(cache):return np.eye(3)[self.slot_assignment].ravel() if self.history.phase=='store' else np.zeros(9)
        @sensor(modality='task')
        def suggested_storage_order(cache):return np.eye(3)[self.suggested_order].ravel() if self.history.phase=='store' else np.zeros(9)
        for name,fn in [('phase',phase),('initial_target_cue',initial_target_cue),('storage_assignment',storage_assignment),('suggested_storage_order',suggested_storage_order)]:obs[name]=Observable(name=name,sensor=fn,sampling_rate=self.control_freq)
        return obs
    def export_episode_context(self):
        return dict(target=self.target_purse,slots=self.slot_assignment.tolist(),suggested_order=self.suggested_order.tolist(),history=self.history.export())
    def restore_episode_context(self,context):
        self.target_purse=int(context['target']);self.slot_assignment=np.array(context['slots']);self.suggested_order=np.array(context['suggested_order']);self.history.restore(context['history'])
