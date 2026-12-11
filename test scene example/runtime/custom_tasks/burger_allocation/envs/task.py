"""Complete sandwich task: physical cutting/support and conserved sauce allocation."""
import numpy as np
from .resources import SandwichResourceDesign
from .sandwich import FOODS
from .portions import allocation_metrics
class SandwichAllocationTask(SandwichResourceDesign):
 def _setup_references(self):
  super()._setup_references()
  for n,i in self.ids.items():setattr(self,n+'_id',i)
  self.bonds={n:self.sim.model._model.equality(n+'_bond').id for n in ('meat','vegetable')}
  self.seams={n:self.sim.model.geom_name2id(n+'_left_seam') for n in self.bonds};self.blade=self.sim.model.geom_name2id('knife_blade')
 def _reset_internal(self):
  super()._reset_internal();self.cuts={n:dict(entered=False,complete=False) for n in self.bonds};self.previous_edge=None;self.cut_events=[]
  for n,g in self.seams.items():self.sim.model.geom_contype[g]=1;self.sim.model.geom_conaffinity[g]=1;self.sim.model.geom_rgba[g,3]=1
  self.initial_masses={food:sum(self.sim.model.body_mass[self.ids[food+'_'+s]] for s in ('left','right')) for food in self.bonds}
 def cutting_update(self):
  kp,kr=self.pose('knife');edge=kp+kr@np.array([0,.004,0]);descending=self.previous_edge is not None and edge[2]<self.previous_edge[2]-.0001
  for food,g in self.seams.items():
   p,r=self.pose(food+'_left');local=r.T@(edge-p)
   aligned=abs(kr[:,0]@r[:,0])>.985 and abs(kr[:,2]@r[:,2])>.95 and abs(local[0])<.004 and abs(local[1])<.015
   contact=any({int(c.geom1),int(c.geom2)}=={g,self.blade} for c in self.sim.data.contact)
   if not self.cuts[food]['entered'] and aligned and descending and contact:
    self.cuts[food]['entered']=True;self.sim.data._data.eq_active[self.bonds[food]]=0;self.sim.model.geom_contype[g]=0;self.sim.model.geom_conaffinity[g]=0
    self.cut_events.append(dict(food=food,event='entered',time=float(self.sim.data.time)))
   if self.cuts[food]['entered'] and not self.cuts[food]['complete'] and aligned and local[2]<.003:
    self.cuts[food]['complete']=True;self.cut_events.append(dict(food=food,event='through',time=float(self.sim.data.time)))
   for gid in range(self.sim.model.ngeom):
    if (self.sim.model.geom_id2name(gid) or '').startswith(food+'_left_seam'):self.sim.model.geom_rgba[gid,3]=0 if self.cuts[food]['entered'] else 1
  self.previous_edge=edge.copy()
 def _post_action(self,action):
  self.cutting_update();return super()._post_action(action)
 def context(self):
  return dict(cuts={n:v.copy() for n,v in self.cuts.items()},previous_edge=None if self.previous_edge is None else self.previous_edge.tolist(),inventory=self.inventory.status())
 def restore_context(self,c):
  self.cuts={n:v.copy() for n,v in c['cuts'].items()};self.previous_edge=None if c['previous_edge'] is None else np.array(c['previous_edge']);v=c['inventory'];self.inventory.initial=v['initial_ml'];self.inventory.remaining=v['remaining_ml'];self.inventory.on_bread=v['on_bread_ml'].copy();self.inventory.spilled=v['spill_ml']
  for n,g in self.seams.items():
   active=not self.cuts[n]['entered'];self.sim.data._data.eq_active[self.bonds[n]]=active;self.sim.model.geom_contype[g]=int(active);self.sim.model.geom_conaffinity[g]=int(active)
   for gid in range(self.sim.model.ngeom):
    if (self.sim.model.geom_id2name(gid) or '').startswith(n+'_left_seam'):self.sim.model.geom_rgba[gid,3]=int(active)
  self.update_sauce_visuals()
 def evaluator_status(self):
  graph={n:set() for n in self.ids};reverse={i:n for n,i in self.ids.items()};released=True
  for c in self.sim.data.contact:
   if c.dist>.001:continue
   a,b=[reverse.get(int(self.sim.model.geom_bodyid[g])) for g in (c.geom1,c.geom2)]
   names=[self.sim.model.geom_id2name(int(g)) or '' for g in (c.geom1,c.geom2)]
   if any(n.startswith('gripper0_') for n in names) and (a in FOODS or b in FOODS):released=False
   if a and b:graph[a].add(b);graph[b].add(a)
  if hasattr(self,'add_particle_support'):self.add_particle_support(graph)
  meals=[];masses={n:[] for n in ('meat','vegetable')};sauce=[];assigned=set()
  for i in (0,1):
   plate='plate'+str(i);bottom='bread'+str(2*i);top='bread'+str(2*i+1);pp=self.pose(plate)[0];bp,br=self.pose(bottom)
   valid_bottom=plate in graph[bottom] and np.linalg.norm(bp[:2]-pp[:2])<.025 and br[2,2]>.90
   supported={bottom} if valid_bottom else set();inside=set()
   for n in FOODS:
    p,r=self.pose(n);center=p if n.startswith('bread') else self.sim.data._data.xipos[self.ids[n]]
    if np.linalg.norm(center[:2]-bp[:2])<.024 and r[2,2]>.90:inside.add(n)
   for _ in range(4):
    supported|={n for n in inside if any(p in supported and self.pose(p)[0][2]<self.pose(n)[0][2]-.002 for p in graph[n])}
   fillings=[n for n in supported if n.startswith(('meat','vegetable'))]
   assembled=valid_bottom and top in supported and len(supported)==4 and len(fillings)==2 and all(self.pose(bottom)[0][2]<self.pose(n)[0][2]<self.pose(top)[0][2] for n in fillings)
   for food in masses:masses[food].append(sum(float(self.sim.model.body_mass[self.ids[n]]) for n in supported if n.startswith(food)))
   sauce.append(self.inventory.on_bread[bottom]);assigned|=supported
   meals.append(dict(assembled=bool(assembled),supported=sorted(supported)))
  allocation=allocation_metrics(self.bread_areas,masses['meat'],masses['vegetable'],sauce,self.initial_masses['meat'],self.initial_masses['vegetable']);inventory=self.inventory.status()
  passed=all(c['complete'] for c in self.cuts.values()) and all(m['assembled'] for m in meals) and assigned==set(FOODS) and released and allocation['allocation_pass'] and inventory['inventory_pass']
  return dict(success=bool(passed),cuts=self.cuts,meals=meals,allocation=allocation,inventory=inventory,released=bool(released),all_food_used=assigned==set(FOODS))
 def _check_success(self):
  return hasattr(self,'cuts') and self.evaluator_status()['success']
