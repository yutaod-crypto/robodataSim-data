"""Rectangular whole-ingredient sandwich design. Full controller still pending."""
import xml.etree.ElementTree as E
import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from custom_tasks.base_env import CustomTaskEnv
from .scene import BurgerAllocationScene
from ..assets.objects import Prop
from ..assets.cutting import GAP
FOODS=('meat_left','meat_right','vegetable_left','vegetable_right','bread0','bread1','bread2','bread3')
FIXTURES=('meat_board','vegetable_board','bread_board','plate0','plate1','stand')
NAMES=FOODS+FIXTURES+('knife',)
class SandwichAllocationDesign(BurgerAllocationScene):
 def _create_task_objects(self):
  for name in NAMES:
   asset=('patty_'+name.split('_')[-1] if name.startswith('meat_') and name in FOODS else
          'vegetable_strip_'+name.split('_')[-1] if name.startswith('vegetable_') and name in FOODS else
          'sandwich_bread' if name.startswith('bread') and name in FOODS else
          'sandwich_board' if name=='bread_board' else 'cutting_board' if name.endswith('_board') else
          'knife_stand' if name=='stand' else 'plate' if name.startswith('plate') else name)
   setattr(self,name,Prop(asset,name,name in FIXTURES))
  return [getattr(self,n) for n in NAMES]
 def _load_model(self):
  super()._load_model()
  for food in ('meat','vegetable'):E.SubElement(self.model.equality,'weld',name=food+'_bond',body1=getattr(self,food+'_left').root_body,body2=getattr(self,food+'_right').root_body,relpose='0 0 0 1 0 0 0',solref='.004 1')
 def _setup_references(self):
  CustomTaskEnv._setup_references(self);self.ids={n:self.sim.model.body_name2id(getattr(self,n).root_body) for n in NAMES}
 def _reset_internal(self):
  ManipulationEnv._reset_internal(self)
  if not self.deterministic_reset:
   layout=dict(meat_board=[-.10,0.],vegetable_board=[-.10,.235],bread_board=[-.09,-.29],plate0=[-.30,-.25],plate1=[-.30,-.075],stand=[-.31,.205])
   for name,xy in layout.items():self.sim.model.body_pos[self.ids[name]]=np.r_[np.array(xy)+self.rng.uniform(-.005,.005,2),self.table_offset[2]]
   self.sim.forward()
   for food in ('meat','vegetable'):
    for side in ('left','right'):self.put(food+'_'+side,self.pose(food+'_board')[0]+[0,0,.0165])
   order=self.rng.permutation(4)
   for index,(x,y) in zip(order,[(x,y) for x in (-.050,.050) for y in (-.055,.055)]):self.put('bread'+str(index),self.pose('bread_board')[0]+[x,y,.0065],self.rng.uniform(-.06,.06))
   self.put('knife',self.pose('stand')[0]+[0,0,.0065])
  for food in ('meat','vegetable'):self.sim.data._data.eq_active[self.sim.model._model.equality(food+'_bond').id]=1
  self.sim.forward();self.instruction='Cut the meat and folded lettuce into two similar portions. Make two sandwiches, each with meat and lettuce between two bread slices, and serve one on each plate.'
 def _check_success(self):return False # A design illustration cannot claim executed task success.
 def reference_assembly(self):
  for food in ('meat','vegetable'):
   self.sim.data._data.eq_active[self.sim.model._model.equality(food+'_bond').id]=0
   for g in range(self.sim.model.ngeom):
    if (self.sim.model.geom_id2name(g) or '').startswith(food+'_left_seam'):
     self.sim.model.geom_contype[g]=0;self.sim.model.geom_conaffinity[g]=0;self.sim.model.geom_rgba[g,3]=0
  center=(.060+GAP/2)/2
  for i,side in enumerate(('left','right')):
   p=self.pose('plate'+str(i))[0]+[0,0,.0065];self.put('bread'+str(2*i),p)
   offset=center if side=='left' else -center
   self.put('meat_'+side,p+[offset,0,.0152]);self.put('vegetable_'+side,p+[offset,0,.0334]);self.put('bread'+str(2*i+1),p+[0,0,.0458])
  self.sim.data.qvel[:]=0;self.sim.forward()
