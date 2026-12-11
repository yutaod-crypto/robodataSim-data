"""Four observable conditions with contact-derived metrics; controller collection in development."""
from pathlib import Path
import numpy as np
from custom_tasks.ordering_scene import OrderingDesignScene
from custom_tasks.lerobot_pipeline.cameras import augment_xml
from ..assets.build import H,OPEN,SCRAPS,FRESH,PLATE
ROOT=Path(__file__).resolve().parents[1]
CONDITIONS=('clean','leftovers','stains','leftovers_and_stains')
class LunchboxCleanupScene(OrderingDesignScene):
    def __init__(self,condition='leftovers_and_stains',randomize_waste=False,asset_root=None,**kwargs):
        self.randomize_waste=randomize_waste
        self.history=None
        if condition not in CONDITIONS:raise ValueError(condition)
        self.condition=condition
        kwargs.setdefault('table_full_size',(.90,1.05,.05))
        kwargs.setdefault('table_offset',(0,0,H))
        super().__init__(root_override=Path(asset_root) if asset_root else ROOT,**kwargs)
    def edit_model_xml(self,xml):return augment_xml(super().edit_model_xml(xml))
    def _setup_references(self):
        super()._setup_references()
        self.body_ids={o.name:self.sim.model.body_name2id(o.root_body) for o in self.parts}
    def pose(self,name):
        bid=self.body_ids[name]
        return self.sim.data.body_xpos[bid].copy(),self.sim.data.body_xmat[bid].reshape(3,3).copy()
    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            self.sim.data.set_joint_qpos('lunchbox_hinge',OPEN)
            if self.design.get('version')=='lunchbox_cleanup_design_v6':
                # Permute distinct food identities across four separated reachable
                # tray slots. Geometry and destinations remain category-specific.
                slots=np.array([[-.050,.050],[.050,.050],[-.050,-.050],[.050,-.050]])
                assignment=self.rng.permutation(4)
                self.tray_assignment={}
                for name,index in zip(FRESH,assignment):
                    xy=slots[index]+self.rng.uniform(-.006,.006,2)
                    yaw=float(self.rng.uniform(-.16,.16))
                    self.put(name,PLATE+np.r_[xy,.008],[np.cos(yaw/2),0,0,np.sin(yaw/2)])
                    self.tray_assignment[name]=int(index)
            self.active_scraps=list(SCRAPS) if 'leftovers' in self.condition else []
            if self.active_scraps and self.randomize_waste:
                self.active_scraps=[str(n) for n in self.rng.choice(SCRAPS,size=int(self.rng.integers(2,len(SCRAPS)+1)),replace=False)]
            # Absent condition props stay in a collision-disabled off-scene pool.
            m=self.sim.model._model
            for name in SCRAPS:
                active=name in self.active_scraps
                for g in range(m.ngeom):
                    if (m.geom(g).name or '').startswith(name+'_'):
                        visual=m.geom_group[g]==1
                        m.geom_contype[g]=int(active and not visual);m.geom_conaffinity[g]=int(active and not visual)
                        m.geom_rgba[g,3]=float(active)
                if not active:self.put(name,[0,0,-2])
            for i in range(30):
                gid=self.sim.model.geom_name2id('lunchbox_stain'+str(i))
                m.geom_rgba[gid,3]=.88 if 'stains' in self.condition else 0
            self.sim.forward()
            self.reset_manifest={name:dict(position=self.pose(name)[0].tolist(),rotation=self.pose(name)[1].tolist()) for name in self.body_ids if name not in SCRAPS or name in self.active_scraps}
    def reset(self):
        self.history=None
        result=super().reset()
        from .metrics import LunchboxHistory
        self.history=LunchboxHistory(self)
        return result
    def step(self,action):
        result=super().step(action)
        if self.history is not None:self.history.update()
        return result
    def _check_success(self):
        return bool(self.history is not None and self.history.status()['success'])
    def status(self):
        return self.history.status() if self.history is not None else dict(success=False)
