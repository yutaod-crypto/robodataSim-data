from pathlib import Path
import numpy as np
from custom_tasks.discrete_allocation import DiscreteAllocation
from custom_tasks.allocation_assets import Prop
TYPES=('sunflower','tulip')
RADII={'small':.052,'large':.075}
SLOTS={'small':[[-.022,0],[.022,0]],'large':[[-.03,-.03],[-.03,.03],[.03,-.03],[.03,.03]]}

class LegacyFlowerVaseAllocation(DiscreteAllocation):
    ROOT=Path(__file__).resolve().parents[1]
    KIND='flower_vase_allocation'
    def _create_task_objects(self):
        self.items={f'{t}{i}':t for t in TYPES for i in range(3)}
        self.objects={n:Prop(self.asset_root,t,n) for n,t in self.items.items()}
        self.objects.update({k:Prop(self.asset_root,'vase_'+k,k,True) for k in RADII})
        self.objects.update({f'source{i}':Prop(self.asset_root,'source',f'source{i}',True) for i in range(6)})
        return list(self.objects.values())
    def sample_layout(self):
        rng=self.rng;swap=bool(rng.integers(2));jitter=rng.uniform(-.012,.012,2)
        for k,y in zip(['small','large'],([-.155,.155] if swap else [.155,-.155])):
            self.put_reset(k,[-.055+jitter[0],y+jitter[1],.8],rng.uniform(-.18,.18))
        slots=np.array([[-.205,y] for y in [-.30,-.18,-.06,.06,.18,.30]])
        permutation=rng.permutation(6).tolist()
        for i,n in enumerate(self.items):
            xy=slots[permutation[i]]+rng.uniform(-.006,.006,2)
            self.put_reset('source'+str(i),[*xy,.8]);self.put_reset(n,[*xy,.808],rng.uniform(-.3,.3))
        self.reset_manifest=dict(seed=getattr(self,'seed',None),swap=swap,permutation=permutation,version='flowers-v1',targets={'small':{t:1 for t in TYPES},'large':{t:2 for t in TYPES}})
        self.instruction='Arrange the six flowers: put one yellow sunflower and one pink tulip in the small vase, and two of each in the large vase. Use all flowers and leave both arrangements supported.'
    def status(self):
        counts={k:{t:0 for t in TYPES} for k in RADII};details={}
        for n,t in self.items.items():
            p,r=self.pose(n);tip=p;head=p+r@[0,0,.19];owner=None
            for k,radius in RADII.items():
                vp,vr=self.pose(k);local=vr.T@(tip-vp)
                if np.linalg.norm(local[:2])<radius-.008 and .002<local[2]<.034 and head[2]>vp[2]+.105 and r[2,2]>.65 and self.contact(n,k) and self.released(n):owner=k;break
            if owner:counts[owner][t]+=1
            details[n]=dict(vase=owner,released=bool(self.released(n)),upright_cos=float(r[2,2]))
        target=self.reset_manifest['targets']
        return dict(success=counts==target,counts=counts,targets=target,objects=details,inventory_total=len(self.items),metric_version='flowers-v1')
    def placement_goals(self):
        return {k:[self.pose(k)[0]+self.pose(k)[1]@np.r_[xy,.011] for xy in SLOTS[k]] for k in SLOTS}
