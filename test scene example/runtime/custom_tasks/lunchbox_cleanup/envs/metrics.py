"""State/contact-derived branching metrics. No solver phase is used for scoring."""
import numpy as np
from ..assets.build import BOX,BIN,FRESH,SCRAPS,SPONGE

class LunchboxHistory:
    def __init__(self,e,context=None):
        self.e=e;self.m=e.sim.model._model;self.d=e.sim.data._data
        self.active=list(e.active_scraps if context is None else context['active_scraps'])
        self.stain_ids=np.array([self.m.geom('lunchbox_stain'+str(i)).id for i in range(30)])
        self.initial_alpha=self.m.geom_rgba[self.stain_ids,3].copy() if context is None else np.array(context['initial_alpha'])
        xy=np.array(np.meshgrid(np.arange(-.14,.141,.002),np.arange(-.12,.121,.002))).reshape(2,-1).T
        masks=[]
        for gid,alpha in zip(self.stain_ids,self.initial_alpha):
            masks.append((np.sum(((xy-self.m.geom_pos[gid,:2])/self.m.geom_size[gid,:2])**2,axis=1)<=1)&(alpha>0))
        masks=np.array(masks);inside=masks.any(axis=0);self.points=np.c_[xy[inside],np.full(inside.sum(),.0133)]+BOX
        self.patch_masks=masks[:,inside];self.cleaned=np.zeros(len(self.points),bool)
        self.order_violation=False;self.first_entry={};self.sponge_used=False;self.wipe_contact_steps=0;self.events=[];self.steps=0
        self.wipe_before_disposal=False
        self.metric_version='lunchbox_branch_v3' if context is None else context.get('metric_version','lunchbox_branch_v1')
        self.geoms={n:[] for n in (*SCRAPS,*FRESH,'sponge')}
        for i in range(self.m.ngeom):
            if self.m.geom_group[i]!=0:continue
            name=self.m.geom(i).name or ''
            for n in self.geoms:
                if name.startswith(n+'_'):self.geoms[n].append(i)
        self.local={}
        for ids in self.geoms.values():
            for i in ids:
                size=self.m.geom_size[i]
                if self.m.geom_type[i]==7:
                    mid=self.m.geom_dataid[i];a=self.m.mesh_vertadr[mid];num=self.m.mesh_vertnum[mid];v=self.m.mesh_vert[a:a+num].copy()
                else:
                    import itertools
                    if self.m.geom_type[i]==5:size=np.array([size[0],size[0],size[1]])
                    elif self.m.geom_type[i]==2:size=np.repeat(size[0],3)
                    v=np.array(list(itertools.product([-1,1],repeat=3)))*size
                self.local[i]=v
        self.context={'active_scraps':self.active,'initial_alpha':self.initial_alpha.tolist(),'metric_version':self.metric_version}
    def points_for(self,n):
        return np.concatenate([self.local[i]@self.d.geom_xmat[i].reshape(3,3).T+self.d.geom_xpos[i] for i in self.geoms[n]])
    def pairs(self):
        return [(self.m.geom(int(c.geom1)).name or '',self.m.geom(int(c.geom2)).name or '') for c in self.d.contact if c.dist<.001]
    @staticmethod
    def touches(pairs,n,other):return any((a.startswith(n+'_') and b.startswith(other)) or (b.startswith(n+'_') and a.startswith(other)) for a,b in pairs)
    def disposed(self,n,pairs):
        def contained(name):
            v=self.points_for(name)-BIN
            return bool(np.all(abs(v[:,:2])<np.array([.070,.075])) and v[:,2].min()>.020 and v[:,2].max()<.139 and not self.touches(pairs,name,'gripper'))
        if not contained(n):return False
        if self.touches(pairs,n,'trash_can_'):return True
        if self.metric_version!='lunchbox_branch_v3':return False
        # Released trash may rest on other contained trash. Require a real
        # contact chain to the bin; hovering pieces and outside bridges fail.
        eligible=[k for k in self.active if k!=n and contained(k)]
        seen={n};pending=[n]
        while pending:
            current=pending.pop()
            if self.touches(pairs,current,'trash_can_'):return True
            for other in eligible:
                if other not in seen and self.touches(pairs,current,other+'_'):
                    seen.add(other);pending.append(other)
        return False
    def packed(self,n,pairs):
        v=self.points_for(n)-BOX
        xlo,xhi=(-.144,.017) if n in ('fresh_sandwich','milk_carton') else (.023,.144)
        ylo,yhi=(.003,.124) if n in ('fresh_sandwich','fresh_fruit') else (-.124,-.003)
        return bool(np.all(v>np.array([xlo-.002,ylo-.002,.010])) and np.all(v<np.array([xhi+.002,yhi+.002,.058])) and self.touches(pairs,n,'lunchbox_liner_floor') and not self.touches(pairs,n,'gripper'))
    def coverage(self):return float(self.cleaned.mean()) if len(self.cleaned) else 1.
    def update(self):
        self.steps+=1;pairs=self.pairs();p,r=self.e.pose('sponge')
        if p[2]>SPONGE[2]+.025:self.sponge_used=True
        contact=self.touches(pairs,'sponge','lunchbox_liner_floor')
        if contact and r[2,2]>.90:
            if not self.wipe_before_disposal and not all(self.disposed(n,pairs) for n in self.active):
                self.wipe_before_disposal=True
                self.events.append(dict(step=self.steps,event='wiped_before_disposal'))
            local=(self.points-p)@r
            covered=(abs(local[:,0])<.0275)&(abs(local[:,1])<.020)&(abs(local[:,2])<.0045)
            self.cleaned|=covered;self.wipe_contact_steps+=1
            for j,gid in enumerate(self.stain_ids):
                mask=self.patch_masks[j];remaining=1-float(self.cleaned[mask].mean()) if mask.any() else 0
                self.m.geom_rgba[gid,3]=self.initial_alpha[j]*remaining
        ready=all(self.disposed(n,pairs) for n in self.active) and self.coverage()>=.90
        for n in FRESH:
            v=self.points_for(n)-BOX
            entered=abs(v[:,0].mean())<.15 and abs(v[:,1].mean())<.13 and v[:,2].min()<.059
            if entered and n not in self.first_entry:
                self.first_entry[n]=self.steps
                if not ready:self.order_violation=True
                self.events.append(dict(step=self.steps,event='fresh_entered',object=n,preparation_complete=ready))
    def status(self):
        pairs=self.pairs();disposed={n:self.disposed(n,pairs) for n in self.active};packed={n:self.packed(n,pairs) for n in FRESH}
        closed=float(self.e.sim.data.get_joint_qpos('lunchbox_hinge'))<.10
        returned=bool(np.linalg.norm(self.e.pose('sponge')[0][:2]-SPONGE[:2])<.040 and self.touches(pairs,'sponge','sponge_tray') and not self.touches(pairs,'sponge','gripper'))
        success=bool(all(disposed.values()) and all(packed.values()) and self.coverage()>=.90 and not self.order_violation and closed and (not self.sponge_used or returned))
        if self.metric_version in ('lunchbox_branch_v2','lunchbox_branch_v3'):success=success and not self.wipe_before_disposal
        return dict(success=success,disposed=disposed,packed=packed,cleaned_fraction=self.coverage(),order_violation=self.order_violation,wipe_before_disposal=self.wipe_before_disposal,lid_closed=closed,lid_angle=float(self.e.sim.data.get_joint_qpos('lunchbox_hinge')),sponge_returned=returned,sponge_used=self.sponge_used,wipe_contact_steps=self.wipe_contact_steps,branch_efficiency=float(not (self.sponge_used and not len(self.points))),human_review='pending',metric_version=self.metric_version)
