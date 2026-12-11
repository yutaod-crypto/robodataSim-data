from pathlib import Path
import copy,json
import numpy as np
from scipy.spatial.transform import Rotation as R
from custom_tasks.discrete_allocation import DiscreteAllocation
from custom_tasks.allocation_assets import Prop
from ..assets.shape import radii,volume_table
from ..metrics import integer_targets, discrete_allocation
from .water import VaseWater
TYPES=('sunflower','tulip')

class FlowerVaseAllocation(VaseWater,DiscreteAllocation):
    ROOT=Path(__file__).resolve().parents[1]
    KIND='flower_vase_allocation'
    action_budget=18000
    def _create_task_objects(self):
        self.geometry=json.loads((self.asset_root/'geometry.json').read_text());self.profiles=self.geometry['profiles']
        self.items={f'{t}{i}':t for t in TYPES for i in range(self.geometry['flowers_per_type'])};self.movable=set(self.items)|{'water'}
        self.objects={n:Prop(self.asset_root,t,n) for n,t in self.items.items()}
        for k in self.profiles:
            obj=Prop(self.asset_root,'vase_'+k,k,True)
            # Smooth continuous shell supplies the visual; collision pieces are invisible.
            for g in obj.get_obj().iter('geom'):
                if 'wall_' in g.get('name','') and g.get('group')=='1':g.set('rgba','0 0 0 0')
            self.objects[k]=obj
        self.objects['flower_tray']=Prop(self.asset_root,'flower_tray','flower_tray',True)
        self.objects['water']=Prop(self.asset_root,'water','water')
        for g in self.objects['water'].get_obj().iter('geom'):
            if 'wall_' in g.get('name','') and g.get('group')=='1':g.set('rgba','0 0 0 0')
        return list(self.objects.values())
    def _load_model(self):
        super()._load_model();self.add_water_model()
    def _reset_internal(self):
        super()._reset_internal();self.reset_water()
    def _post_action(self,action):
        self.water_step(self.control_timestep);return super()._post_action(action)
    def sample_layout(self):
        rng=self.rng;swap=bool(rng.integers(2));jitter=rng.uniform(-.010,.010,2)
        for k,y in zip(['small','large'],([-.155,.155] if swap else [.155,-.155])):
            self.put_reset(k,[.015+jitter[0],y+jitter[1],.8],rng.uniform(-.24,.24))
        # Stems all in one tray on one side; water on the opposite side.
        side=int(rng.choice([-1,1]));tray=np.array([-.235,side*.235,.8])
        tray[:2]+=rng.uniform(-.006,.006,2)
        self.put_reset('flower_tray',tray)
        permutation=rng.permutation(len(self.items)).tolist()
        rows=np.linspace(-.140,.140,len(self.items))
        for i,n in enumerate(self.items):
            # Local +Z stem becomes world +X, raised on broad support rails.
            rot=R.from_euler('z',rng.uniform(-.012,.012)).as_matrix()@R.from_euler('y',np.pi/2).as_matrix()
            pos=tray+[-.096+rng.uniform(-.002,.002),rows[permutation[i]],.041]
            self.sim.data.set_joint_qpos(self.objects[n].joints[0],np.r_[pos,R.from_matrix(rot).as_quat()[[3,0,1,2]]])
        self.put_reset('water',[-.230,-side*.270,.8],rng.uniform(-.04,.04))
        capacities={k:float(volume_table(v)[1][-1]) for k,v in self.profiles.items()}
        quotas=integer_targets(capacities,self.geometry['flowers_per_type'])
        self.reset_manifest=dict(seed=getattr(self,'seed',None),swap=swap,source_side=side,source_layout='one tray; horizontal stems; opposite water jug',permutation=permutation,version=self.geometry['version'],profiles=copy.deepcopy(self.profiles),arrangement_yaw=float(rng.uniform(-np.pi,np.pi)),targets={k:{t:quotas[k] for t in TYPES} for k in self.profiles},allocation_basis='integrated cavity volume; whole-flower rounding')
        self.instruction=f'Pour water from the shared jug into both vases to about their marked levels. Pick the flowers from the shared tray and give the larger vase proportionally more: {quotas["small"]} of each type in the narrow vase and {quotas["large"]} of each type in the wide vase. Leave the flowers supported and the jug upright on the table.'
    def stem_membership(self,name,vase):
        vp,vr=self.pose(vase);p,r=self.pose(name);profile=self.profiles[vase];floor=profile['floor'];rim=profile['levels'][-1][0]
        tip=vr.T@(p-vp);axis=vr.T@r[:,2];head=tip+axis*.19
        shaft=tip[None,:]+np.linspace(0,.18,37)[:,None]*axis
        below=shaft[(shaft[:,2]>=floor-.002)&(shaft[:,2]<=rim)]
        inside=True;worst=0.
        for q in below:
            rr=radii(profile,q[2]);radius=.008 if .103<(q[2]-tip[2])/max(axis[2],1e-6)<.151 else .006
            measure=float(np.linalg.norm(q[:2]/np.maximum(rr-radius,.001)));worst=max(worst,measure)
            inside &= measure<=1.06 # accommodates convex tessellation/contact solver tolerance
        crossing=None
        if axis[2]>.1:
            t=(rim-tip[2])/axis[2]
            if 0<t<.18:
                q=tip+t*axis;crossing=float(np.linalg.norm(q[:2]/(radii(profile,rim)-.006)))
        depth=(rim-tip[2])/(rim-floor)
        valid=bool(len(below)>3 and inside and crossing is not None and crossing<=1.04 and floor-.003<=tip[2]<rim and depth>=.45 and head[2]>rim+.008 and self.contact(name,vase) and self.released(name))
        return dict(inside=valid,depth_fraction=float(depth),shaft_boundary_ratio=worst,mouth_boundary_ratio=crossing,head_above_rim_m=float(head[2]-rim),supported=bool(self.contact(name,vase)),released=bool(self.released(name)))
    def status(self):
        counts={k:{t:0 for t in TYPES} for k in self.profiles};details={}
        for n,t in self.items.items():
            checks={k:self.stem_membership(n,k) for k in self.profiles};owners=[k for k,v in checks.items() if v['inside']];owner=owners[0] if len(owners)==1 else None
            if owner:counts[owner][t]+=1
            details[n]=dict(vase=owner,checks=checks)
        targets=self.reset_manifest['targets']
        water=self.water_status() if hasattr(self,'water_volumes') else dict(success=False)
        capacities={k:float(volume_table(v)[1][-1]) for k,v in self.profiles.items()}
        flower_scores={t:discrete_allocation({k:counts[k][t] for k in counts},capacities,self.geometry['flowers_per_type']) for t in TYPES}
        flowers_ok=all(v['success'] for v in flower_scores.values())
        score=float(np.mean([water.get('allocation',{}).get('score',0),*[v['score'] for v in flower_scores.values()]]))
        all_supported=sum(sum(v.values()) for v in counts.values())==len(self.items)
        physical=all_supported and water.get('physical_checks',False)
        return dict(success=bool(flowers_ok and water['success']),flower_allocation_success=flowers_ok,flower_scores=flower_scores,allocation_score=score,benchmark_score=score if physical else 0.,water=water,counts=counts,targets=targets,objects=details,inventory_total=len(self.items),metric_version='flowers-v4-proportional',geometry_version=self.geometry['version'])

    def placement_goals(self):
        goals={};phase=self.reset_manifest['arrangement_yaw']
        for k,profile in self.profiles.items():
            rim=profile['levels'][-1][0];mouth=radii(profile,rim);count=sum(self.reset_manifest['targets'][k].values());p,r=self.pose(k)
            # Broad continuous sampling at the opening; no per-stem fixtures or score slots.
            goals[k]=[p+r@np.array([.55*mouth[0]*np.cos(a),.55*mouth[1]*np.sin(a),profile['floor']+.003]) for a in np.linspace(phase,phase+2*np.pi,count,endpoint=False)]
        return goals
    def export_episode_context(self):
        c=super().export_episode_context();c['profiles']=copy.deepcopy(self.profiles);c['water_state']=self.water_context();return c
    def restore_episode_context(self,c):
        super().restore_episode_context(c);self.profiles=copy.deepcopy(c['profiles']);self.restore_water(c['water_state'])
