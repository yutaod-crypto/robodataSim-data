from custom_tasks.ordering_scene import OrderingDesignScene
import copy
import numpy as np
from scipy.spatial.transform import Rotation


class PictureFrameAssembly(OrderingDesignScene):
    task_folder = 'picture_frame_assembly'
    control_mode = 'joint'
    metric_version = 'picture_frame_ordering_v2'

    def _reset_internal(self):
        super()._reset_internal()
        self.history=[];self.violations=[];self.valid={};self.previous={}

    def pose(self,name):
        obj=next(o for o in self.parts if o.name==name)
        bid=self.sim.model.body_name2id(obj.root_body)
        return self.sim.data.body_xpos[bid].copy(),self.sim.data.body_xmat[bid].reshape(3,3).copy()

    def geometry(self):
        contacts=[]
        for c in self.sim.data.contact[:self.sim.data.ncon]:
            if c.dist<.001:contacts.append((self.sim.model.geom_id2name(c.geom1) or '',self.sim.model.geom_id2name(c.geom2) or ''))
        def touch(a,b):
            return any((x.startswith(a) and y.startswith(b)) or (y.startswith(a) and x.startswith(b)) for x,y in contacts)
        p,r=self.pose('frame');layers={}
        for name,z in [('front',.011),('picture',.018),('backing',.026)]:
            op,orr=self.pose(name);local=r.T@(op-p)
            angle=float(Rotation.from_matrix(r.T@orr).magnitude())
            released=not touch(name+'_','gripper0_')
            ready=bool(max(abs(local[:2]))<.014 and abs(local[2]-z)<.004 and angle<.15 and released)
            layers[name]=dict(local_position=local.tolist(),angle_error_rad=angle,released=released,ready=ready)
        clips=[float(self.sim.data.get_joint_qpos(f'frame_clip_slide_{s}')) for s in (-1,1)]
        stand=float(self.sim.data.get_joint_qpos('backing_stand_hinge'))
        upright=bool(r[2,0]<-.78 and r[0,2]>.78 and abs(r[2,1])<.15)
        # The leg and frame must both rest on the actual table after release.
        support=touch('backing_easel_leg','table_') and touch('frame_','table_')
        all_released=all(not touch(n+'_','gripper0_') for n in ('frame','front','picture','backing'))
        return dict(layers=layers,clip_positions_m=clips,clips_closed=all(q>.026 for q in clips),
                    stand_angle_rad=stand,stand_deployed=stand<-.60,upright=upright,
                    turnover_started=bool(r[2,2]<.85),supported=bool(support),released=bool(all_released),
                    frame_position=p.tolist())

    def _post_action(self,action):
        if hasattr(self,'history'):
            g=self.geometry();now={n:v['ready'] for n,v in g['layers'].items()}
            now.update(clips=g['clips_closed'],stand=g['stand_deployed'],turnover=g['turnover_started'])
            prerequisites=dict(front=[],picture=['front'],backing=['front','picture'],clips=['front','picture','backing'],stand=['clips'],turnover=['clips','stand'])
            for name,ready in now.items():
                # Once validly locked, settling inside the retained stack is
                # not a new insertion. Final layer geometry is still checked.
                if name in ('front','picture','backing') and self.valid.get(name,False) and self.valid.get('clips',False) and now['clips']:
                    continue
                if ready and not self.previous.get(name,False):
                    valid=all(now[n] and self.valid.get(n,False) for n in prerequisites[name])
                    self.valid[name]=valid
                    event=dict(event=name,time=float(self.sim.data.time),valid_order=valid)
                    self.history.append(event)
                    if not valid:self.violations.append(copy.deepcopy(event))
            self.previous=now
        return super()._post_action(action)

    def status(self):
        g=self.geometry()
        success=all(v['ready'] for v in g['layers'].values()) and all(g[k] for k in ('clips_closed','stand_deployed','upright','supported','released')) and all(getattr(self,'valid',{}).get(k,False) for k in ('front','picture','backing','clips','stand','turnover'))
        return dict(success=bool(success),metric_version=self.metric_version,geometry=g,
                    history=copy.deepcopy(getattr(self,'history',[])),violations=copy.deepcopy(getattr(self,'violations',[])),human_review='pending')

    def _check_success(self):
        return self.status()['success'] if hasattr(self,'history') else False

    def export_episode_context(self):
        return copy.deepcopy({k:getattr(self,k) for k in ('history','violations','valid','previous','reset_manifest')})

    def restore_episode_context(self,context):
        for k,v in context.items():setattr(self,k,copy.deepcopy(v))
