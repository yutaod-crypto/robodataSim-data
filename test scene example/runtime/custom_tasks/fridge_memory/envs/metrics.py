"""State/contact-derived memory history. Targets never enter policy observations."""
import numpy as np
from ..assets.build import GROCERY

class FridgeHistory:
    def __init__(self,e,context=None):
        self.e=e
        self.targets={n:e.pose(n)[0].copy() for n in GROCERY}
        self.shelf_target=e.pose('shelf')[0].copy();self.sponge_target=e.pose('sponge')[0].copy()
        self.grid=np.array([[x,y] for x in np.linspace(-.095,.075,7) for y in np.linspace(-.14,.14,11)])
        self.covered=np.zeros(len(self.grid),bool);self.all_staged=False;self.shelf_removed=False
        self.events=[];self.staged={n:False for n in GROCERY};self.steps=0
        if context:
            self.targets={n:np.array(p) for n,p in context['targets'].items()}
            self.shelf_target=np.array(context['shelf_target']);self.sponge_target=np.array(context['sponge_target'])
    def contacts(self):
        e=self.e
        return [(e.sim.model.geom_id2name(int(c.geom1)) or '',e.sim.model.geom_id2name(int(c.geom2)) or '') for c in e.sim.data.contact if c.dist<.001]
    @staticmethod
    def touches(pairs,a,b):
        return any((x.startswith(a) and y.startswith(b)) or (y.startswith(a) and x.startswith(b)) for x,y in pairs)
    def update(self):
        e=self.e;self.steps+=1;pairs=self.contacts();tray=e.pose('tray')[0];sp,sr=e.pose('shelf');pad=e.pose('cleaning_pad')[0]
        current={n:bool(self.touches(pairs,n+'_','tray_') and np.max(abs(e.pose(n)[0][:2]-tray[:2])/[.072,.155])<1 and e.pose(n)[1][2,2]>.96) for n in GROCERY}
        self.staged={n:self.staged[n] or current[n] for n in GROCERY}
        if all(current.values()) and not self.all_staged:
            self.all_staged=True;self.events.append(dict(event='all_groceries_staged',step=self.steps))
        if self.all_staged and sp[0]<self.shelf_target[0]-.20 and not self.shelf_removed:
            self.shelf_removed=True;self.events.append(dict(event='shelf_removed',step=self.steps))
        onpad=self.touches(pairs,'shelf_','cleaning_pad_') and np.linalg.norm(sp[:2]-pad[:2])<.04 and sr[2,2]>.97
        empty=not any(self.touches(pairs,n+'_','shelf_') for n in GROCERY)
        sponge_contact=any((a.startswith(('sponge_foam','sponge_scrub')) and b.startswith('shelf_glass')) or (b.startswith(('sponge_foam','sponge_scrub')) and a.startswith('shelf_glass')) for a,b in pairs)
        if self.all_staged and self.shelf_removed and onpad and empty and sponge_contact:
            sponge_pos,sponge_rot=e.pose('sponge')
            world=sp+np.column_stack((self.grid,np.full(len(self.grid),.006)))@sr.T
            local=(world-sponge_pos)@sponge_rot
            self.covered|=np.all(abs(local[:,:2])<np.array([.032,.024]),axis=1)&(abs(local[:,2])<.008)
    def status(self):
        e=self.e;pairs=self.contacts();sp,sr=e.pose('shelf');items={}
        for n in GROCERY:
            p,r=e.pose(n);target=self.targets[n];upper=target[2]>self.shelf_target[2]
            support=self.touches(pairs,n+'_','shelf_' if upper else 'fridge_drawer_floor')
            delta=p[:2]-target[:2];err=float(np.linalg.norm(delta));zerr=float(abs(p[2]-target[2]))
            in_region=bool(abs(delta[0])<=.040 and abs(delta[1])<=.050)
            items[n]=dict(xy_error_m=err,z_error_m=zerr,upright=float(r[2,2]),supported=bool(support),in_return_region=in_region,xy_offset_m=delta.tolist(),correct=bool(in_region and zerr<.025 and r[2,2]>np.cos(np.deg2rad(15)) and support))
        released=not any(('finger' in a and b.startswith(('shelf_','sponge_','milk_','juice_','yogurt_','fridge_drawer'))) or ('finger' in b and a.startswith(('shelf_','sponge_','milk_','juice_','yogurt_','fridge_drawer'))) for a,b in pairs)
        shelf_returned=bool(np.linalg.norm(sp-self.shelf_target)<.030 and sr[2,2]>.98 and sr[0,0]>.96 and self.touches(pairs,'shelf_','fridge_shelf_ledge'))
        sponge_returned=bool(np.linalg.norm(e.pose('sponge')[0]-self.sponge_target)<.06 and e.pose('sponge')[1][2,2]>.96)
        drawer_closed=bool(abs(float(e.sim.data.get_joint_qpos('fridge_drawer_slide')))<.012)
        coverage=float(self.covered.mean())
        success=bool(self.all_staged and self.shelf_removed and coverage>=.8 and shelf_returned and sponge_returned and drawer_closed and released and all(v['correct'] for v in items.values()))
        return dict(success=success,metric_version='fridge_memory_v2_region_return',all_staged=self.all_staged,shelf_removed=self.shelf_removed,cleaning_coverage=coverage,shelf_returned=shelf_returned,sponge_returned=sponge_returned,drawer_closed=drawer_closed,released=released,items=items,human_review='pending')
    def export(self):
        return dict(targets={n:p.tolist() for n,p in self.targets.items()},shelf_target=self.shelf_target.tolist(),sponge_target=self.sponge_target.tolist(),covered=self.covered.tolist(),all_staged=self.all_staged,shelf_removed=self.shelf_removed,staged=self.staged,steps=self.steps,events=self.events)
