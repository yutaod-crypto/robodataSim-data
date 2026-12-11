"""Robot-operable whole-food revision with mutation-aware auxiliary state."""
import copy
import numpy as np
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from .whole_food import WholeFoodPrototype,PARCEL_ML,POOL,RADIUS
from .task import SandwichAllocationTask


class WholeFoodTask(WholeFoodPrototype):
    planner_ignores_unrelated_contacts=True
    def model_xml(self):
        import xml.etree.ElementTree as ET
        root=ET.fromstring(self.sim.model.get_xml())
        # Reserve geoms must participate in compiled BVHs even when dormant in
        # the initial context. Runtime masks are restored immediately afterward.
        for g in root.iter('geom'):
            name=g.get('name','')
            if name in ('meat_left_solid','meat_right_solid','vegetable_left_solid','vegetable_right_solid'):
                g.set('contype','2');g.set('conaffinity','11')
            if name.startswith('parcel') and name.endswith('_collision'):
                g.set('contype','8');g.set('conaffinity','11')
        return ET.tostring(root,encoding='unicode')

    def _reset_internal(self):
        super()._reset_internal()
        self.initial_masses={f:float(np.prod(spec[:3])*spec[3]) for f,spec in self.whole_specs.items()}
        self.last_mechanics_time=float(self.sim.data.time)
        self.last_sauce_time=self.last_mechanics_time
        self.instruction='Cut the whole meat and lettuce into portions matching the two bread sizes. Make two sandwiches, sharing the limited sauce proportionally. Inspect the sauce before adding the fillings and matching bread tops.'

    def _update_observables(self,force=False):
        if hasattr(self,'last_mechanics_time') and self.sim.data.time>self.last_mechanics_time+1e-8:
            self.cutting_update()
            now=float(self.sim.data.time)
            if now-self.last_sauce_time>=.01-1e-8:
                self.sauce_step(now-self.last_sauce_time);self.last_sauce_time=now
            self.last_mechanics_time=now
        return super()._update_observables(force)

    def _post_action(self,action):
        return ManipulationEnv._post_action(self,action)

    def context(self):
        return dict(cuts=copy.deepcopy(self.cuts),events=copy.deepcopy(self.events),
            previous_local={n:x.tolist() for n,x in self.previous_local.items()},
            emitted=self.emitted,emission_credit=self.emission_credit,initial_ml=self.initial_ml,
            on_bread=self.inventory.on_bread.copy(),remaining=self.inventory.remaining,spilled=self.inventory.spilled,
            inflight=getattr(self,'inflight_ml',0),last_mechanics_time=self.last_mechanics_time,last_sauce_time=self.last_sauce_time,
            whole_specs=copy.deepcopy(self.whole_specs),bread_scales=list(self.scales),size_case=self.size_case,bread_areas=list(self.bread_areas),recipe=copy.deepcopy(self.recipe))

    def restore_context(self,c):
        m=self.sim.model._model
        self.whole_specs=copy.deepcopy(c['whole_specs'])
        self.initial_masses={f:float(np.prod(spec[:3])*spec[3]) for f,spec in self.whole_specs.items()}
        if 'bread_scales' in c:
            self.scales=tuple(c['bread_scales']);self.size_case=c['size_case'];self.bread_areas=list(c['bread_areas']);self.recipe=copy.deepcopy(c['recipe'])
        changed=(getattr(self,'_restored_cuts',None)!=c['cuts']
                 or self.cuts!=c['cuts']
                 or getattr(self,'_restored_specs',None)!=self.whole_specs
                 or getattr(self,'_restored_model',None) is not m)
        # Saved poses change every video frame, but mesh topology only changes
        # at a cut. Avoid repeatedly rebuilding identical food geometry.
        if changed:
            for food,state in c['cuts'].items():
                total=self.whole_specs[food][0]
                if state['complete']:
                    x=state['cut_x']
                    self.configure_piece(food+'_left',total/2+x,(-total/2+x)/2,True)
                    self.configure_piece(food+'_right',total/2-x,(total/2+x)/2,True)
                else:
                    self.configure_piece(food+'_left',total,0,True);self.configure_piece(food+'_right',total,0,False)
        self._restored_cuts=copy.deepcopy(c['cuts'])
        self._restored_specs=copy.deepcopy(self.whole_specs);self._restored_model=m
        if changed:self.refresh_constants()
        self.cuts=copy.deepcopy(c['cuts']);self.events=copy.deepcopy(c['events']);self.previous_local={n:np.array(x) for n,x in c['previous_local'].items()}
        self.emitted=c['emitted'];self.emission_credit=c['emission_credit'];self.initial_ml=c['initial_ml']
        self.inventory.initial=self.initial_ml;self.inventory.remaining=c['remaining'];self.inventory.on_bread=c['on_bread'].copy();self.inventory.spilled=c['spilled'];self.inflight_ml=c['inflight']
        self.last_mechanics_time=c['last_mechanics_time'];self.last_sauce_time=c['last_sauce_time']
        for i in range(POOL):
            active=i<self.emitted;g=self.parcel_geoms[i];vg=self.parcel_visuals[i];bid=self.parcel_bids[i]
            m.geom_contype[g]=m.body_contype[bid]=8 if active else 0
            m.geom_conaffinity[g]=m.body_conaffinity[bid]=11 if active else 0
            m.body_gravcomp[bid]=0 if active else 1;m.geom_rgba[vg,3]=int(active)
            m.geom_size[vg]=[RADIUS]*3;m.geom_pos[vg]=0;m.geom_quat[vg]=[1,0,0,0]
        self.update_sauce_visuals();self.sim.forward()
        # Rebuild droplet visuals from physical contacts; emission is zero at dt0.
        self.sauce_step(0)

    def add_particle_support(self,graph):
        # Collapse only actual particle contact components. This preserves the
        # support-chain criterion when sauce lies between bread and a filling.
        m,d=self.sim.model._model,self.sim.data._data
        parcels=set(map(int,self.parcel_bids[:self.emitted]));adj={b:set() for b in parcels};touch={b:set() for b in parcels}
        names={bid:name for name,bid in self.ids.items()}
        for c in d.contact:
            if c.dist>.001:continue
            a,b=(int(m.geom_bodyid[g]) for g in (c.geom1,c.geom2))
            for u,w in ((a,b),(b,a)):
                if u not in parcels:continue
                if w in parcels:adj[u].add(w)
                elif w in names:touch[u].add(names[w])
        seen=set()
        for b in parcels:
            if b in seen:continue
            pending=[b];ends=set()
            while pending:
                u=pending.pop()
                if u in seen:continue
                seen.add(u);ends.update(touch[u]);pending.extend(adj[u]-seen)
            for a in ends:graph[a].update(ends-{a})

    def evaluator_status(self):
        result=SandwichAllocationTask.evaluator_status(self)
        inv=result['inventory'];inv['inflight_ml']=getattr(self,'inflight_ml',0)
        inv['conservation_error_ml']-=inv['inflight_ml']
        inv['inventory_pass']=abs(inv['conservation_error_ml'])<1e-8 and inv['remaining_ml']>=-1e-9 and inv['spill_ml']<=.6
        result['success']=bool(all(c['complete'] for c in self.cuts.values()) and all(m['assembled'] for m in result['meals']) and result['all_food_used'] and result['released'] and result['allocation']['allocation_pass'] and inv['inventory_pass'])
        result['version']='whole_food_particles_v3.1'
        return result

    def _check_success(self):
        return hasattr(self,'initial_masses') and self.evaluator_status()['success']
