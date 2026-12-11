from pathlib import Path
import copy,json
import numpy as np
from custom_tasks.discrete_allocation import DiscreteAllocation
from custom_tasks.allocation_assets import Prop
from .sauce import SauceFilm
from .cheese import CheesePour

class PizzaAllocation(CheesePour,SauceFilm,DiscreteAllocation):
    ROOT=Path(__file__).resolve().parents[1]
    KIND='pizza_allocation'
    action_budget=22000
    def _create_task_objects(self):
        self.geometry=json.loads((self.asset_root/'geometry.json').read_text());self.radii=self.geometry['radii']
        self.items={};self.movable={'sauce','brush','cheese'}
        self.objects={k:Prop(self.asset_root,'pizza_'+k,k,True) for k in self.radii}
        for t in sorted(self.movable):self.objects[t]=Prop(self.asset_root,t,t)
        return list(self.objects.values())
    def _load_model(self):
        super()._load_model();self.add_sauce_model();self.add_cheese_model()
    def _reset_internal(self):
        super()._reset_internal();self.reset_sauce();self.reset_cheese()
    def _post_action(self,action):
        self.sauce_step(self.control_timestep);self.cheese_step(self.control_timestep);return super()._post_action(action)
    def sample_layout(self):
        rng=self.rng;swap=bool(rng.integers(2));jitter=rng.uniform(-.008,.008,2)
        for k,y in zip(['small','large'],([-.155,.155] if swap else [.155,-.155])):
            self.put_reset(k,[-.010+jitter[0],y+jitter[1],.8],rng.uniform(-.15,.15))
        side=int(rng.choice([-1,1]))
        self.put_reset('cheese',[-.31+rng.uniform(-.005,.005),side*.34,.8],rng.uniform(-.08,.08))
        self.put_reset('sauce',[-.235,0,.8],rng.uniform(-.05,.05));self.put_reset('brush',[-.10,0,.8],rng.uniform(-.05,.05))
        self.reset_manifest=dict(seed=getattr(self,'seed',None),swap=swap,cheese_side=side,layout_revision='stock_clear_of_brush_forearm_v1',version=self.geometry['version'],placement_phase=float(rng.uniform(0,2*np.pi)),targets={k:{} for k in self.radii},allocation_basis='usable pizza area; same layer density on both bases')
        self.instruction='Pour the shared tomato sauce onto both pizza bases and spread it with the brush. Pour cheddar flakes from the shared clear container and distribute it over both pizzas in proportion to their usable areas, giving the larger pizza more. Leave the jug, brush and cheese container on the table.'
    def status(self):
        sauce=self.sauce_status() if hasattr(self,'film') else dict(success=False)
        cheese=self.cheese_status() if hasattr(self,'cheese_owner') else dict(success=False)
        table_id=self.sim.model.geom_name2id('table_collision')
        def supported(n):
            return any(c.dist<.001 and ((c.geom1 in self.geoms[n] and c.geom2==table_id) or (c.geom2 in self.geoms[n] and c.geom1==table_id)) for c in self.sim.data.contact[:self.sim.data.ncon])
        tools_parked=all(self.released(n) and supported(n) and self.pose(n)[1][2,2]>.9 for n in ['sauce','brush','cheese'])
        score=float(np.mean([sauce.get('allocation',{}).get('score',0),cheese.get('allocation',{}).get('score',0)]))
        valid=bool(sauce.get('physical_checks',False) and cheese.get('physical_checks',False) and tools_parked)
        return dict(success=bool(sauce['success'] and cheese['success'] and tools_parked),sauce=sauce,cheese=cheese,tools_parked=bool(tools_parked),allocation_score=score,benchmark_score=score if valid else 0.,metric_version='pizza-v5-proportional',geometry_version=self.geometry['version'])
    def placement_goals(self):return {k:[] for k in self.radii}
    def export_episode_context(self):
        c=super().export_episode_context();c['sauce_state']=self.sauce_context();c['cheese_state']=self.cheese_context();return copy.deepcopy(c)
    def restore_episode_context(self,c):
        super().restore_episode_context(c);self.restore_sauce(c['sauce_state']);self.restore_cheese(c['cheese_state'])
