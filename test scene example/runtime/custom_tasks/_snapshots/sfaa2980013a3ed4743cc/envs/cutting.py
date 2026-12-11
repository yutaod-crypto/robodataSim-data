"""Cutting pilot: a contact-triggered presegmented fracture proxy, not soft tissue."""
import xml.etree.ElementTree as E
import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from .scene import BurgerAllocationScene,Placement
from ..assets.objects import Prop
from ..assets.cutting import HEIGHT
NAMES=('patty_left','patty_right','knife','board','stand')
class BurgerCuttingPrototype(BurgerAllocationScene):
 def __init__(self,ingredient='meat',**kwargs):
  if ingredient not in ('meat','vegetable'):raise ValueError(ingredient)
  self.ingredient=ingredient
  super().__init__(**kwargs)
 def _create_task_objects(self):
  for n in NAMES:
   asset={'board':'cutting_board','stand':'knife_stand'}.get(n,n)
   if self.ingredient=='vegetable' and n.startswith('patty_'):asset=n.replace('patty_','vegetable_strip_')
   setattr(self,n,Prop(asset,n,n in ('board','stand')))
  return [getattr(self,n) for n in NAMES]
 def _load_model(self):
  super()._load_model()
  E.SubElement(self.model.equality,'weld',name='patty_bond',body1=self.patty_left.root_body,body2=self.patty_right.root_body,relpose='0 0 0 1 0 0 0',solref='.004 1')
 def _setup_references(self):
  # Bypass burger assembly's twelve-piece references.
  from custom_tasks.base_env import CustomTaskEnv
  CustomTaskEnv._setup_references(self)
  self.ids={n:self.sim.model.body_name2id(getattr(self,n).root_body) for n in NAMES}
  for n,i in self.ids.items():setattr(self,n+'_id',i)
  self.bond=self.sim.model._model.equality('patty_bond').id
  self.seam=self.sim.model.geom_name2id('patty_left_seam');self.blade=self.sim.model.geom_name2id('knife_blade')
 def _reset_internal(self):
  ManipulationEnv._reset_internal(self)
  if not self.deterministic_reset:
   z=self.table_offset[2];xy=np.array([-.17,.02])+self.rng.uniform(-.008,.008,2)
   self.sim.model.body_pos[self.ids['board']]=np.r_[xy,z]
   self.sim.model.body_pos[self.ids['stand']]=[-.12,.29,z]
   for n in ('patty_left','patty_right'):self.put(n,np.r_[xy,z+.0165])
   self.put('knife',[-.12,.29,z+.0065])
  self.sim.data._data.eq_active[self.bond]=1
  self.sim.model.geom_contype[self.seam]=1;self.sim.model.geom_conaffinity[self.seam]=1;self.sim.model.geom_rgba[self.seam,3]=1
  self.started=False;self.cut_complete=False;self.events=[];self.previous_edge=None
  self.instruction=f'Cut the whole {self.ingredient} strip into two sandwich portions on the cutting board.'
  self.sim.forward()
 def cutting_update(self):
  kp,kr=self.pose('knife');p,r=self.pose('patty_left');edge=kp+kr@np.array([0,.004,0]);local=r.T@(edge-p)
  aligned=abs(np.dot(kr[:,0],r[:,0]))>.985 and abs(np.dot(kr[:,2],r[:,2]))>.95 and abs(local[0])<.004 and abs(local[1])<.015
  descending=self.previous_edge is not None and edge[2]<self.previous_edge[2]-.0001
  contact=any(set((int(c.geom1),int(c.geom2)))=={self.seam,self.blade} for c in self.sim.data.contact)
  if not self.started and aligned and descending and contact:
   self.started=True;self.sim.data._data.eq_active[self.bond]=0
   self.sim.model.geom_contype[self.seam]=0;self.sim.model.geom_conaffinity[self.seam]=0;self.sim.model.geom_rgba[self.seam,3]=0
   self.events.append(dict(event='cut_entered',time=float(self.sim.data.time)))
  if self.started and not self.cut_complete and aligned and local[2]<.003:
   self.cut_complete=True;self.events.append(dict(event='cut_through',time=float(self.sim.data.time)))
  for g in range(self.sim.model.ngeom):
   if (self.sim.model.geom_id2name(g) or '').startswith('patty_left_seam'):self.sim.model.geom_rgba[g,3]=0 if self.started else 1
  self.previous_edge=edge.copy()
 def _post_action(self,action):
  self.cutting_update();return super(BurgerAllocationScene,self)._post_action(action)
 def evaluator_status(self):return dict(success=bool(self.cut_complete),cut_entered=self.started,cut_through=self.cut_complete,connection_active=bool(self.sim.data._data.eq_active[self.bond]),scope='Cutting mechanism only, not burger allocation success.')
 def _check_success(self):return self.cut_complete
