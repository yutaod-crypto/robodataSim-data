"""Size-dependent sandwich resource prototype; full manipulation controller pending."""
import xml.etree.ElementTree as E
import numpy as np
from scipy.spatial.transform import Rotation as R
from .sandwich import SandwichAllocationDesign,FOODS
from .portions import SauceInventory,targets
from ..assets.objects import Prop
from ..assets.build import v
CASES={'equal':(1.,1.),'large_small':(1.4,.6),'small_large':(.6,1.4)}
class SandwichResourceDesign(SandwichAllocationDesign):
 def __init__(self,size_case=None,**kwargs):
  if size_case is not None and size_case not in CASES:raise ValueError(size_case)
  self.requested_size_case=size_case
  super().__init__(**kwargs)
 def _create_task_objects(self):
  objects=super()._create_task_objects()
  self.size_case=self.requested_size_case or str(self.rng.choice(list(CASES)))
  self.scales=CASES[self.size_case]
  for name in FOODS:
   index=int(name[-1])//2 if name.startswith('bread') else 0 if name.endswith('left') else 1
   scale=self.scales[index]
   if scale==1:continue
   suffix='_large' if scale>1 else '_small'
   asset='sandwich_bread' if name.startswith('bread') else name.replace('meat_','patty_').replace('vegetable_','vegetable_strip_')
   new=Prop(asset+suffix,name);objects[objects.index(getattr(self,name))]=new;setattr(self,name,new)
  # Flat collision proxies keep planar food stacks stable; mesh copies stay visual.
  for name in FOODS:
   i=int(name[-1])//2 if name.startswith('bread') else 0 if name.endswith('left') else 1
   scale=self.scales[i]
   if name.startswith('bread'):pos=[0,0,.0075];size=[.035*scale,.033,.0075];mass=.028*scale
   else:
    sign=-1 if name.endswith('left') else 1;h=.018 if name.startswith('meat') else .012;y=.028 if name.startswith('meat') else .027
    pos=[sign*(.0011+.0589*scale/2),0,h/2];size=[.0589*scale/2,y,h/2];mass=(.03774005 if name.startswith('meat') else .009275716)*scale
   for g in getattr(self,name).get_obj().iter('geom'):
    if g.get('group')=='0' and g.get('type')=='mesh':
     g.set('type','box');g.attrib.pop('mesh',None);g.set('pos',v(pos));g.set('size',v(size));g.attrib.pop('density',None);g.set('mass',str(mass))
  self.sauce=Prop('sauce_bottle','sauce');return objects+[self.sauce]
 def _load_model(self):
  super()._load_model()
  for name in ('bread0','bread1','bread2','bread3'):
   body=self.model.worldbody.find(f".//body[@name='{getattr(self,name).root_body}']")
   scale=self.scales[int(name[-1])//2]
   for i in range(8):E.SubElement(body,'geom',name=f'sauce_spot_{name}_{i}',pos=v([((i%4)-1.5)*.014*scale,(-1 if i<4 else 1)*.015,.0158]),type='ellipsoid',size='.007 .010 .0006',rgba='.88 .34 .055 0',contype='0',conaffinity='0',group='1',mass='0')
 def _setup_references(self):
  super()._setup_references();self.ids['sauce']=self.sim.model.body_name2id(self.sauce.root_body)
 def _reset_internal(self):
  super()._reset_internal()
  if not self.deterministic_reset:self.put('sauce',np.r_[np.array([-.26,.395])+self.rng.uniform(-.004,.004,2),self.table_offset[2]+.001])
  if not self.deterministic_reset:
   for n in ('bread0','bread1','bread2','bread3'):
    p,r=self.pose(n);bp=self.pose('bread_board')[0];p[:2]=bp[:2]+(p[:2]-bp[:2])*1.08
    self.put(n,p,float(R.from_matrix(r).as_euler('xyz')[2]))
  self.inventory=SauceInventory(self.rng.uniform(12.4,13.),('bread0','bread1','bread2','bread3'))
  self.bread_areas=[.070*.066*s for s in self.scales];self.recipe=targets(self.bread_areas)
  self.instruction='Make two sandwiches using the shared meat, lettuce and sauce. Give larger bread proportionally more of each ingredient. Add sauce to the bottom slices before the fillings, keep enough for the other sandwich, and finish with matching bread tops.'
  self.sim.forward()
  self.reset_manifest=dict(size_case=self.size_case,bread_areas_m2=self.bread_areas,targets=self.recipe,initial_sauce_ml=self.inventory.initial,poses={n:self.pose(n)[0].tolist() for n in self.ids})
  self.sim.forward();self.update_sauce_visuals()
 def update_sauce_visuals(self):
  height=max(.0001,self.inventory.remaining*1e-6/(np.pi*.012**2))
  g=self.sim.model.geom_name2id('sauce_liquid');self.sim.model.geom_pos[g,2]=.006+height/2;self.sim.model.geom_size[g,1]=height/2
  for name,amount in self.inventory.on_bread.items():
   scale=self.scales[int(name[-1])//2]
   for i in range(8):
    g=self.sim.model.geom_name2id(f'sauce_spot_{name}_{i}')
    self.sim.model.geom_size[g,0]=.0065*scale;self.sim.model.geom_size[g,2]=max(.0001,.0006*amount/(6*scale))
    self.sim.model.geom_rgba[g,3]=min(.95,amount/(6*scale))
  self.sim.forward()
 def sauce_step(self,dt):
  p,r=self.pose('sauce');rate=1.5*np.clip((-r[2,2]-.174)/.5,0,1)
  if rate>0:
   mouth=p+r@np.array([0,0,.094]);dest=None
   for name in self.inventory.on_bread:
    bp,br=self.pose(name);local=br.T@(mouth-bp);scale=self.scales[int(name[-1])//2]
    on_plate=any(np.linalg.norm(bp[:2]-self.pose('plate'+str(i))[0][:2])<.03 and abs(bp[2]-self.pose('plate'+str(i))[0][2]-.006)<.004 for i in (0,1))
    covered=any(np.linalg.norm(self.pose(n)[0][:2]-bp[:2])<.065 and self.pose(n)[0][2]>bp[2]+.006 for n in FOODS if n!=name)
    if on_plate and not covered and br[2,2]>.95 and abs(local[0])<.035*scale and abs(local[1])<.033 and .02<local[2]<.16:dest=name;break
   self.inventory.dispense(float(rate*dt),dest)
  self.update_sauce_visuals()
 def _post_action(self,action):
  self.sauce_step(self.control_timestep);return super()._post_action(action)
 def reference_assembly(self):
  super().reference_assembly()
  for i,side in enumerate(('left','right')):
   center=.0011+(.060-.0011)*self.scales[i]/2
   p=self.pose('plate'+str(i))[0]+[0,0,.0065];offset=center if side=='left' else -center
   self.put('meat_'+side,p+[offset,0,.0152]);self.put('vegetable_'+side,p+[offset,0,.0334])
  self.sim.data.qvel[:]=0;self.sim.forward();self.update_sauce_visuals()
 def reference_sauce(self):
  # Assigned design fixture only; actual runtime volume comes from sauce_step.
  for i in (0,1):
   self.put('bread'+str(2*i),self.pose('plate'+str(i))[0]+[0,0,.0065]);self.inventory.dispense(self.recipe['sauce_ml'][i],'bread'+str(2*i))
  self.sim.data.qvel[:]=0;self.sim.forward();self.update_sauce_visuals()
