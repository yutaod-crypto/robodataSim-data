"""Memory scene prototype; no claim of task success before a history verifier exists."""
from pathlib import Path
import numpy as np
from custom_tasks.ordering_scene import OrderingDesignScene
from custom_tasks.lerobot_pipeline.cameras import augment_xml
from .metrics import FridgeHistory
from ..assets.build import ORIGIN,SHELF,LOWER,OPEN,GROCERY,TABLE_HEIGHT

ROOT=Path(__file__).resolve().parents[1]

class FridgeMemoryScene(OrderingDesignScene):
    def __init__(self,**kwargs):
        kwargs.pop('robots',None)
        self.control_mode='joint'
        kwargs.setdefault('horizon',24000)
        kwargs.setdefault('table_full_size',(.9,1.2,.05))
        kwargs.setdefault('table_offset',(0,0,TABLE_HEIGHT))
        super().__init__(root_override=ROOT,**kwargs)

    def edit_model_xml(self,xml): return augment_xml(super().edit_model_xml(xml))

    def _setup_references(self):
        super()._setup_references()
        for obj in self.parts:
            setattr(self,obj.name,obj)
            setattr(self,obj.name+'_id',self.sim.model.body_name2id(obj.root_body))

    def pose(self,name):
        bid=getattr(self,name+'_id')
        return self.sim.data.body_xpos[bid].copy(),self.sim.data.body_xmat[bid].reshape(3,3).copy()

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            # Three groceries occupy three of four possible places, ensuring both
            # upper shelf and lower drawer are used on every reset (24 mappings).
            assignment=self.rng.permutation(4)[:3]
            self.original_slots={}
            for name,slot in zip(GROCERY,assignment):
                level='shelf' if slot<2 else 'drawer'
                height=SHELF if level=='shelf' else LOWER+.003
                p=ORIGIN+[(-.080 if level=='shelf' else -.060)+self.rng.uniform(-.003,.003),[-.085,.085][slot%2]+self.rng.uniform(-.004,.004),height+.001]
                yaw=self.rng.uniform(-.12,.12)
                self.put(name,p,[np.cos(yaw/2),0,0,np.sin(yaw/2)])
                self.original_slots[name]=dict(level=level,side='left' if slot%2 else 'right',slot=int(slot))
            self.sim.data.set_joint_qpos('fridge_door_hinge',OPEN)
            self.sim.data.set_joint_qpos('fridge_drawer_slide',0)
        self.sim.forward()
        self.reset_manifest={n:dict(position=self.pose(n)[0].tolist(),rotation=self.pose(n)[1].tolist(),
                                   **getattr(self,'original_slots',{}).get(n,{})) for n in (*GROCERY,'sponge','shelf')}
        # Evaluation-only memory targets; never added to policy observations.
        self.original_positions={n:self.pose(n)[0].copy() for n in GROCERY}

    def reset(self):
        self.history=None
        result=super().reset()
        self.history=FridgeHistory(self)
        return result

    def step(self,action):
        result=super().step(action)
        if getattr(self,'history',None) is not None:self.history.update()
        return result

    def _check_success(self):
        return bool(getattr(self,'history',None) is not None and self.history.status()['success'])

    def status(self):
        return self.history.status() if getattr(self,'history',None) is not None else dict(success=False)
