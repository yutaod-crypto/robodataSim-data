"""Conserved water volumes with cavity-calibrated marks; not CFD."""
import copy
from ..metrics import allocation
import numpy as np
import xml.etree.ElementTree as E
from scipy.spatial.transform import Rotation as R
from ..assets.shape import radii,volume_table

class VaseWater:
    def add_water_model(self):
        for k in self.profiles:
            for i in range(24):
                E.SubElement(self.model.worldbody,'geom',name=f'water_{k}_{i}',type='ellipsoid',size='.01 .01 .001',pos='0 0 -1',rgba='.06 .40 .82 0',contype='0',conaffinity='0',group='1',mass='0')
        for i in range(12):
            E.SubElement(self.model.worldbody,'geom',name=f'water_stream{i}',type='capsule',size='.002 .001',pos='0 0 -1',rgba='0 0 0 0',contype='0',conaffinity='0',group='1',mass='0')
    def reset_water(self):
        self.volume_tables={k:volume_table(p) for k,p in self.profiles.items()}
        self.water_targets={k:float(v[-1]*self.geometry['water_target_fraction']) for k,(z,v) in self.volume_tables.items()}
        self.water_initial=sum(self.water_targets.values())*self.geometry['water_reserve_factor']
        capacity=volume_table(self.geometry['jug_profile'])[1][-1]
        assert self.water_initial<=capacity,'Water source capacity is insufficient'
        self.water_remaining=self.water_initial;self.water_spill=0.;self.water_volumes={k:0. for k in self.profiles};self.update_water_visuals()
    def water_flow(self):
        p,r=self.pose('water');mouth=p+r@self.geometry['jug_mouth'];angle=np.arccos(np.clip(r[2,2],-1,1))
        profile=self.geometry['jug_profile'];z,v=volume_table(profile);fill=float(np.interp(self.water_remaining,v,z))-profile['floor']
        threshold=np.arctan2(max(.003,self.geometry['jug_mouth'][2]-profile['floor']-fill),self.geometry['jug_mouth'][0])
        rate=32.*float(np.clip((angle-threshold)/.30,0,1)) if r[2,0]<-.2 and self.water_remaining>0 else 0.
        return mouth,r[:,0]*.025,rate
    def water_impact(self,mouth,vel):
        for k,profile in self.profiles.items():
            p,r=self.pose(k);rim=profile['levels'][-1][0];dz=mouth[2]-p[2]-rim
            if not .003<dz<.30:continue
            t=(vel[2]+np.sqrt(vel[2]**2+19.62*dz))/9.81;hit=mouth+vel*t-[0,0,4.905*t*t];q=r.T@(hit-p)
            if np.linalg.norm(q[:2]/(radii(profile,rim)-.003))<1:return k
        return None
    def water_step(self,dt):
        mouth,vel,rate=self.water_flow();amount=min(self.water_remaining,rate*dt)
        self.water_remaining-=amount;k=self.water_impact(mouth,vel)
        if k is None:self.water_spill+=amount
        else:
            capacity=self.volume_tables[k][1][-1];stored=min(amount,capacity-self.water_volumes[k]);self.water_volumes[k]+=stored;self.water_spill+=amount-stored
        self.update_water_visuals()
    def update_water_visuals(self):
        if not hasattr(self,'water_volumes'):return
        m=self.sim.model
        for k,profile in self.profiles.items():
            z,v=self.volume_tables[k];height=float(np.interp(self.water_volumes[k],v,z));floor=profile['floor'];p,r=self.pose(k);dz=max(.00001,(height-floor)/24)
            for i in range(24):
                g=m.geom_name2id(f'water_{k}_{i}');h=floor+(i+.5)*dz;rx,ry=radii(profile,h)
                m.geom_pos[g]=p+r@[0,0,h];m.geom_quat[g]=R.from_matrix(r).as_quat()[[3,0,1,2]];m.geom_size[g]=[rx-.0005,ry-.0005,dz*.75];m.geom_rgba[g,3]=.55 if self.water_volumes[k]>.1 else 0
        profile=self.geometry['jug_profile'];zs,vs=volume_table(profile);h=max(.00001,float(np.interp(self.water_remaining,vs,zs))-profile['floor']);dz=h/24
        for i in range(24):
            g=m.geom_name2id('water_fill'+str(i));height=profile['floor']+(i+.5)*dz;rx,ry=radii(profile,height);m.geom_pos[g,2]=height;m.geom_size[g,:2]=[rx-.001,dz/2];m.geom_rgba[g,3]=.55 if self.water_remaining>.1 else 0
        ids=[m.geom_name2id(f'water_stream{i}') for i in range(12)];m.geom_rgba[ids,3]=0
        mouth,vel,rate=self.water_flow()
        if rate>0:
            k=self.water_impact(mouth,vel);end=self.pose(k)[0][2]+self.profiles[k]['levels'][-1][0] if k else .8
            dz=max(.001,mouth[2]-end);t=(vel[2]+np.sqrt(vel[2]**2+19.62*dz))/9.81;ts=np.linspace(0,t,13);points=mouth+ts[:,None]*vel;points[:,2]-=4.905*ts**2
            for g,a,b in zip(ids,points[:-1],points[1:]):
                axis=b-a;length=np.linalg.norm(axis);axis/=max(length,1e-9);x=np.cross([0,1,0],axis);x/=np.linalg.norm(x);y=np.cross(axis,x)
                m.geom_pos[g]=(a+b)/2;m.geom_size[g,:2]=[.002,length/2];m.geom_quat[g]=R.from_matrix(np.column_stack([x,y,axis])).as_quat()[[3,0,1,2]];m.geom_rgba[g]=[.08,.43,.92,.8]
        self.sim.forward()
    def water_status(self):
        error=abs(self.water_initial-self.water_remaining-self.water_spill-sum(self.water_volumes.values()))
        nonnegative=min(self.water_remaining,self.water_spill,*self.water_volumes.values())>=-1e-8
        grading=allocation(self.water_volumes,self.water_targets,.20,.08)
        parked=self.released('water') and abs(self.pose('water')[0][2]-.8)<.015 and self.pose('water')[1][2,2]>.90
        valid=bool(nonnegative and self.water_spill<=.05*self.water_initial and error<1e-6 and parked)
        return dict(allocation=grading,physical_checks=valid,success=bool(grading['success'] and valid),volumes_ml=self.water_volumes.copy(),targets_ml=self.water_targets,remaining_ml=float(self.water_remaining),initial_ml=float(self.water_initial),spill_ml=float(self.water_spill),conservation_error_ml=float(error),jug_parked=bool(parked))
    def water_context(self):
        return copy.deepcopy({k:getattr(self,k) for k in ['water_targets','water_initial','water_remaining','water_spill','water_volumes']})
    def restore_water(self,c):
        self.volume_tables={k:volume_table(p) for k,p in self.profiles.items()}
        for k,v in c.items():setattr(self,k,copy.deepcopy(v))
        self.update_water_visuals()
