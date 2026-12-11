from custom_tasks.ordering_scene import OrderingDesignScene
import copy
import numpy as np
from scipy.spatial.transform import Rotation


class ShelfAssembly(OrderingDesignScene):
    task_folder = 'shelf_assembly'
    control_mode = 'joint'
    metric_version = 'shelf_ordering_v1'

    def _reset_internal(self):
        super()._reset_internal()
        self.history=[];self.violations=[];self.valid_placements={};self.previous_ready={}

    def pose(self,name):
        obj=next(o for o in self.parts if o.name==name)
        i=self.sim.model.body_name2id(obj.root_body)
        return self.sim.data.body_xpos[i].copy(),self.sim.data.body_xmat[i].reshape(3,3).copy()

    def geometry(self):
        pairs=[]
        for c in self.sim.data.contact[:self.sim.data.ncon]:
            if c.dist<.001:pairs.append((self.sim.model.geom_id2name(c.geom1),self.sim.model.geom_id2name(c.geom2)))
        def touching(a,b):
            return any((x.startswith(a+'_') and y.startswith(b+'_')) or (y.startswith(a+'_') and x.startswith(b+'_')) for x,y in pairs)
        support={'left':['base'],'right':['base'],'shelf':['left','right'],'back':['base'],'top':['left','right']}
        rows={}
        for name in support:
            p,r=self.pose(name);target=np.array(self.design['parts'][name]['target'])
            target_r=Rotation.from_quat(np.roll(self.design['parts'][name].get('target_quat',[1,0,0,0]),-1)).as_matrix()
            error=float(np.linalg.norm(p-target));angle=float(Rotation.from_matrix(target_r.T@r).magnitude())
            released=not touching(name,'gripper0')
            supported=all(touching(name,s) for s in support[name])
            rows[name]=dict(position_error_m=error,angle_error_rad=angle,released=released,supported=supported,
                            ready=error<.012 and angle<.12 and released and supported)
        return rows

    def _post_action(self,action):
        if hasattr(self,'history'):
            g=self.geometry();ready={n:v['ready'] for n,v in g.items()}
            required={'left':[],'right':[],'shelf':['left','right'],'back':['left','right','shelf'],'top':['left','right','shelf','back']}
            for name,ok in ready.items():
                if ok and not self.previous_ready.get(name,False):
                    valid=all(ready[n] and self.valid_placements.get(n,False) for n in required[name])
                    self.history.append(dict(event=name+'_released_seated',time=float(self.sim.data.time),valid_order=valid))
                    self.valid_placements[name]=valid
                    if not valid:self.violations.append(dict(part=name,time=float(self.sim.data.time),reason='prerequisite_not_seated'))
            self.previous_ready=ready
        return super()._post_action(action)

    def status(self):
        g=self.geometry();history=getattr(self,'history',[]);valid=getattr(self,'valid_placements',{})
        success=all(v['ready'] for v in g.values()) and all(valid.get(n,False) for n in g)
        return dict(success=bool(success),metric_version=self.metric_version,parts=g,history=copy.deepcopy(history),
                    violations=copy.deepcopy(getattr(self,'violations',[])),human_review='pending')

    def _check_success(self):
        return self.status()['success'] if hasattr(self,'history') else False

    def export_episode_context(self):
        return copy.deepcopy({k:getattr(self,k) for k in ('history','violations','valid_placements','previous_ready','reset_manifest')})

    def restore_episode_context(self,context):
        for k,v in context.items():setattr(self,k,copy.deepcopy(v))
