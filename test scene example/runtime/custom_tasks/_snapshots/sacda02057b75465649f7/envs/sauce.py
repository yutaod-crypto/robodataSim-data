"""Conserved thin-film sauce proxy, driven by jug tilt and real brush contact.
No CFD: streams are visual, and liquid mass lives in surface cells.
"""
import copy
from ..metrics import allocation
import numpy as np
import xml.etree.ElementTree as E
from scipy.spatial.transform import Rotation as R
from custom_tasks.allocation_assets import words
MOUTH=np.array([.040,0,.106])

class SauceFilm:
    def add_sauce_model(self):
        self.cells={};dx=.010
        for k,r in self.radii.items():
            axis=np.arange(-r,r+dx/2,dx)
            self.cells[k]=np.array([[x,y] for x in axis for y in axis if x*x+y*y<(r-.011)**2])
            for i,xy in enumerate(self.cells[k]):
                E.SubElement(self.model.worldbody,'geom',name=f'film_{k}_{i}',type='box',size=words([dx/2,dx/2,.0001]),pos='0 0 -1',rgba='.66 .10 .045 0',contype='0',conaffinity='0',group='1',mass='0')
        for i in range(12):E.SubElement(self.model.worldbody,'geom',name=f'sauce_stream{i}',type='capsule',size='.002 .001',pos='0 0 -1',rgba='0 0 0 0',group='1',contype='0',conaffinity='0',mass='0')
    def reset_sauce(self):
        self.sauce_targets={k:len(c)*.010**2*.00065*1e6 for k,c in self.cells.items()}
        self.initial_sauce=sum(self.sauce_targets.values())*self.geometry.get('sauce_reserve_factor',1.12)
        self.sauce=self.initial_sauce;self.spill=0.;self.film={k:np.zeros(len(c)) for k,c in self.cells.items()};self.spread_contact_steps={k:0 for k in self.cells}
        self.update_sauce_visuals()
    def sauce_flow(self):
        p,r=self.pose('sauce');mouth=p+r@MOUTH;angle=np.arccos(np.clip(r[2,2],-1,1));fill=self.sauce*1e-6/(np.pi*.023**2)
        threshold=np.arctan2(max(.005,.106-.008-fill),.040)
        rate=4.*float(np.clip((angle-threshold)/.30,0,1)) if r[2,0]<-.5 and self.sauce>0 else 0.
        return mouth,r[:,0]*.025,rate
    def impact(self,mouth,velocity):
        for k in self.cells:
            p,r=self.pose(k);dz=mouth[2]-p[2]-.017
            if not .005<dz<.25:continue
            t=(velocity[2]+np.sqrt(velocity[2]**2+19.62*dz))/9.81
            point=mouth+velocity*t-[0,0,4.905*t*t];xy=(r.T@(point-p))[:2]
            if np.linalg.norm(xy)<self.radii[k]-.010:return k,xy
        return None,None
    def sauce_step(self,dt):
        mouth,velocity,rate=self.sauce_flow();amount=min(self.sauce,rate*dt)
        if amount>0:
            self.sauce-=amount;k,xy=self.impact(mouth,velocity)
            if k is None:self.spill+=amount
            else:
                weights=np.exp(-np.sum((self.cells[k]-xy)**2,axis=1)/(2*.009**2));weights[weights<.015]=0;weights/=weights.sum();self.film[k]+=amount*weights
        # Only real bristle/base contact can redistribute film. No commanded-stage flags.
        bp,br=self.pose('brush')
        for k,cells in self.cells.items():
            if not self.contact('brush',k):continue
            pp,pr=self.pose(k);local=(bp-pp)@pr
            if br[2,2]<.9 or abs(local[2]-.017)>.012:continue
            relative=(np.c_[cells,np.full(len(cells),.017)]-(bp-pp)@pr)@(pr.T@br)
            mask=(abs(relative[:,0])<.029)&(abs(relative[:,1])<.023)
            if mask.sum()>1 and self.film[k][mask].sum()>1e-8:
                v=self.film[k][mask];self.film[k][mask]=v*.45+v.mean()*.55;self.spread_contact_steps[k]+=1
        self.update_sauce_visuals()
    def update_sauce_visuals(self):
        if not hasattr(self,'film'):return
        m=self.sim.model
        for k,cells in self.cells.items():
            ids=[m.geom_name2id(f'film_{k}_{i}') for i in range(len(cells))];p,r=self.pose(k);thick=self.film[k]/100.
            m.geom_pos[ids]=np.c_[cells,.0172+np.minimum(thick,.005)/2]@r.T+p
            m.geom_quat[ids]=R.from_matrix(r).as_quat()[[3,0,1,2]]
            m.geom_size[ids,2]=np.maximum(.00002,np.minimum(thick,.005)/2)
            m.geom_rgba[ids,3]=np.clip(self.film[k]/.018,0,1)
        g=m.geom_name2id('sauce_liquid');height=max(.00005,self.sauce*1e-6/(np.pi*.023**2));m.geom_pos[g,2]=.008+height/2;m.geom_size[g,1]=height/2
        ids=[m.geom_name2id(f'sauce_stream{i}') for i in range(12)];m.geom_rgba[ids,3]=0
        mouth,vel,rate=self.sauce_flow()
        if rate>1e-5:
            k,_=self.impact(mouth,vel);end=self.pose(k)[0][2]+.020 if k else .803;dz=max(.001,mouth[2]-end);t=(vel[2]+np.sqrt(vel[2]**2+19.62*dz))/9.81
            times=np.linspace(0,t,13);points=mouth+times[:,None]*vel;points[:,2]-=4.905*times**2
            for g,a,b in zip(ids,points[:-1],points[1:]):
                z=b-a;length=np.linalg.norm(z);z/=max(length,1e-8);x=np.cross([0,1,0],z);x/=np.linalg.norm(x);y=np.cross(z,x)
                m.geom_pos[g]=(a+b)/2;m.geom_size[g,:2]=[.002,length/2];m.geom_quat[g]=R.from_matrix(np.column_stack([x,y,z])).as_quat()[[3,0,1,2]];m.geom_rgba[g]=[.68,.10,.045,.98]
        self.sim.forward()
    def sauce_status(self):
        applied={k:float(v.sum()) for k,v in self.film.items()};coverage={k:float(np.mean(v>=.018)) for k,v in self.film.items()}
        conservation=abs(self.initial_sauce-self.sauce-self.spill-sum(applied.values()))
        grading=allocation(applied,self.sauce_targets,.25,.08)
        nonnegative=bool(np.isfinite([self.sauce,self.spill,*applied.values()]).all() and min(self.sauce,self.spill,*[float(v.min()) for v in self.film.values()])>=-1e-8)
        valid=bool(nonnegative and all(coverage[k]>=.65 for k in applied) and self.spill<=.05*self.initial_sauce and conservation<1e-7)
        return dict(applied_ml=applied,target_ml=self.sauce_targets,allocation=grading,physical_checks=valid,coverage=coverage,remaining_ml=float(self.sauce),spill_ml=float(self.spill),conservation_error_ml=conservation,brush_contact_steps=self.spread_contact_steps.copy(),success=bool(grading['success'] and valid))

    def sauce_context(self):
        return copy.deepcopy(dict(film={k:v.tolist() for k,v in self.film.items()},sauce=self.sauce,spill=self.spill,initial_sauce=self.initial_sauce,sauce_targets=self.sauce_targets,spread_contact_steps=self.spread_contact_steps))
    def restore_sauce(self,c):
        for k,v in c.items():setattr(self,k,{n:np.array(x) for n,x in v.items()} if k=='film' else copy.deepcopy(v))
        self.update_sauce_visuals()
