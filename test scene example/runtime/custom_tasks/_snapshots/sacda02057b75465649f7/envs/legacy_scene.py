from pathlib import Path
import numpy as np
from custom_tasks.discrete_allocation import DiscreteAllocation
from custom_tasks.allocation_assets import Prop
TYPES=('mushroom','pepper','mozzarella')
RADII={'small':.072,'large':.102}
EXTENT={'mushroom':.019,'pepper':.021,'mozzarella':.019}

class LegacyPizzaAllocation(DiscreteAllocation):
    ROOT=Path(__file__).resolve().parents[1]
    KIND='pizza_allocation'
    def _create_task_objects(self):
        self.items={f'{t}{i}':t for t in TYPES for i in range(3)}
        self.objects={n:Prop(self.asset_root,t,n) for n,t in self.items.items()}
        self.objects.update({k:Prop(self.asset_root,'pizza_'+k,k,True) for k in RADII})
        self.objects['source']=Prop(self.asset_root,'source','source',True)
        return list(self.objects.values())
    def sample_layout(self):
        rng=self.rng;swap=bool(rng.integers(2));jitter=rng.uniform(-.010,.010,2)
        for k,y in zip(['small','large'],([-.15,.15] if swap else [.15,-.15])):
            self.put_reset(k,[-.015+jitter[0],y+jitter[1],.8],rng.uniform(-.3,.3))
        self.put_reset('source',[-.29,0,.8])
        slots=np.array([[-.35,y] for y in [-.32,-.16,0,.16,.32]]+[[-.235,y] for y in [-.24,-.08,.08,.24]])
        permutation=rng.permutation(9).tolist()
        for i,n in enumerate(self.items):
            xy=slots[permutation[i]]+rng.uniform(-.007,.007,2)
            self.put_reset(n,[*xy,.806],rng.uniform(-np.pi,np.pi))
        self.reset_manifest=dict(seed=getattr(self,'seed',None),swap=swap,permutation=permutation,version='pizza-v1',placement_phase=float(rng.uniform(0,2*np.pi)),targets={'small':{t:1 for t in TYPES},'large':{t:2 for t in TYPES}})
        self.instruction='Use all nine toppings on the two pizzas. Give the small pizza one mushroom, one pepper and one mozzarella piece, and the large pizza two of each. Spread the toppings across each base.'
    def status(self):
        counts={k:{t:0 for t in TYPES} for k in RADII};details={};positions={k:[] for k in RADII}
        for n,t in self.items.items():
            p,r=self.pose(n);owner=None
            for k,radius in RADII.items():
                pp,pr=self.pose(k);local=pr.T@(p-pp)
                if np.linalg.norm(local[:2])+EXTENT[t]<radius-.006 and .010<local[2]<.028 and r[2,2]>.85 and self.contact(n,k) and self.released(n):owner=k;positions[k].append(local[:2]);break
            if owner:counts[owner][t]+=1
            details[n]=dict(pizza=owner,released=bool(self.released(n)))
        coverage={}
        for k,points in positions.items():
            separation=min((np.linalg.norm(a-b) for i,a in enumerate(points) for b in points[i+1:]),default=0.)
            sectors=len({int((np.arctan2(p[1],p[0])+np.pi)/(np.pi/2))%4 for p in points})
            coverage[k]=dict(min_center_distance_m=float(separation),occupied_quadrants=sectors,pass_spread=bool(separation>.028 and sectors>=(2 if k=='small' else 3)))
        target=self.reset_manifest['targets']
        return dict(success=counts==target and all(v['pass_spread'] for v in coverage.values()),counts=counts,targets=target,coverage=coverage,objects=details,inventory_total=len(self.items),metric_version='pizza-v1')
    def placement_goals(self):
        phase=self.reset_manifest['placement_phase'];goals={}
        for k,num,radius in [('small',3,.035),('large',6,.064)]:
            pp,pr=self.pose(k)
            goals[k]=[pp+pr@np.array([radius*np.cos(a),radius*np.sin(a),.017]) for a in np.linspace(phase,phase+2*np.pi,num,endpoint=False)]
        return goals
