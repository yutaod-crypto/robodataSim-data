"""Finite cheddar flakes in a transparent pourer; coarse transfer/landing proxy.
The container has physical collision walls. Flakes have conserved identity/mass
and ballistic flight, but no mutual granular contacts or variable tool inertia.
"""
import copy
import xml.etree.ElementTree as E
import numpy as np
from scipy.spatial.transform import Rotation as R
from custom_tasks.allocation_assets import words
from ..metrics import allocation

class CheesePour:
    def add_cheese_model(self):
        self.shred_mass=float(self.geometry['cheese_shred_g'])
        self.cheese_targets={k:len(c)*self.geometry['cheese_g_per_cm2'] for k,c in self.cells.items()}
        self.cheese_count=int(np.ceil(sum(self.cheese_targets.values())*self.geometry['cheese_reserve_factor']/self.shred_mass))
        hx,hy,hz=self.geometry['cheese_flake_halfsize']
        outline=np.array([[-1,-.7],[.65,-1],[1,-.4],[.85,.75],[-.5,1],[-1,.5]])*[hx,hy]
        vertices=[[x,y,z] for z in [-hz,hz] for x,y in outline]
        E.SubElement(self.model.asset,'mesh',name='cheddar_flake_mesh',vertex=words(np.ravel(vertices)))
        for i in range(self.cheese_count):
            E.SubElement(self.model.worldbody,'geom',name=f'cheese_shred{i}',type='mesh',mesh='cheddar_flake_mesh',pos='0 0 -1',rgba='1 .60 .08 1',group='1',contype='0',conaffinity='0',mass='0')
    def reset_cheese(self):
        self.cheese_owner=['container']*self.cheese_count
        self.cheese_pos=np.zeros((self.cheese_count,3));self.cheese_vel=np.zeros_like(self.cheese_pos)
        self.cheese_yaw=self.rng.uniform(-np.pi,np.pi,self.cheese_count)
        self.cheese_source=self.rng.uniform(-1,1,(self.cheese_count,3))
        self.dispense_credit=0.;self.update_cheese_visuals()
    def cheese_flow(self):
        p,r=self.pose('cheese');mouth=p+r@self.geometry['cheese_mouth']
        angle=float(np.arccos(np.clip(r[2,2],-1,1)))
        remaining=self.cheese_owner.count('container')
        # Assumed bulk packing and repose; this is not a calibrated granular model.
        fill=.010+np.ceil(remaining/6)*.0026
        threshold=max(.65,np.arctan2(max(.005,self.geometry['cheese_mouth'][2]-fill),self.geometry['cheese_mouth'][0]))
        rate=self.geometry['cheese_flow_g_s']*float(np.clip((angle-threshold)/.20,0,1)) if r[2,0]<-.4 and remaining else 0.
        return mouth,r[:,0]*.025,rate
    def cheese_step(self,dt):
        p,r=self.pose('cheese');mouth,velocity,rate=self.cheese_flow()
        if rate>0:
            self.dispense_credit+=dt*rate/self.shred_mass
            ids=[i for i,v in enumerate(self.cheese_owner) if v=='container'][:int(self.dispense_credit)]
            self.dispense_credit-=len(ids)
            for i in ids:
                self.cheese_owner[i]='air';self.cheese_pos[i]=mouth+r@[0,.010*np.sin(i*2.39996),0]
                self.cheese_vel[i]=velocity+r@[0,.020*np.sin(i*1.7),0]
        else:self.dispense_credit=0.
        margin=float(np.linalg.norm(self.geometry['cheese_flake_halfsize'][:2]))
        for i,owner in enumerate(self.cheese_owner):
            if owner!='air':continue
            old=self.cheese_pos[i].copy();self.cheese_pos[i]+=self.cheese_vel[i]*dt-[0,0,4.905*dt*dt];self.cheese_vel[i,2]-=9.81*dt
            for k in self.radii:
                pp,pr=self.pose(k);z=pp[2]+.021
                if old[2]>=z>=self.cheese_pos[i,2]:
                    fraction=(old[2]-z)/max(1e-12,old[2]-self.cheese_pos[i,2]);hit=old+fraction*(self.cheese_pos[i]-old);q=pr.T@(hit-pp)
                    if np.linalg.norm(q[:2])+margin<self.radii[k]-.008:
                        self.cheese_owner[i]=k;self.cheese_pos[i]=q;break
            if self.cheese_owner[i]=='air' and self.cheese_pos[i,2]<=.803:
                self.cheese_owner[i]='spill';self.cheese_pos[i,2]=.803
        self.update_cheese_visuals()
    def update_cheese_visuals(self):
        if not hasattr(self,'cheese_owner'):return
        m=self.sim.model;p,r=self.pose('cheese');remaining=[i for i,v in enumerate(self.cheese_owner) if v=='container'];ranks={i:j for j,i in enumerate(remaining)}
        mesh=m._model.mesh('cheddar_flake_mesh').id
        mesh_rotation=R.from_quat(m._model.mesh_quat[mesh][[1,2,3,0]]).as_matrix()
        mesh_offset=m._model.mesh_pos[mesh]
        for i,owner in enumerate(self.cheese_owner):
            rot=np.eye(3);yaw=self.cheese_yaw[i]
            if owner=='container':
                j=ranks[i];x=(-.020+(j%3)*.020);y=(-.012+(j//3%2)*.024);z=.010+(j//6)*.0026
                point=p+r@(np.array([x,y,z])+self.cheese_source[i]*[.0007,.0007,.0003]);rot=r;yaw*=.15
            elif owner in self.radii:
                pp,rot=self.pose(owner);point=pp+rot@self.cheese_pos[i]
            else:point=self.cheese_pos[i]
            g=m.geom_name2id(f'cheese_shred{i}');orientation=rot@R.from_euler('z',yaw).as_matrix()
            # Preserve MuJoCo's principal-axis transform for the compiled mesh.
            m.geom_pos[g]=point+orientation@mesh_offset
            m.geom_quat[g]=R.from_matrix(orientation@mesh_rotation).as_quat()[[3,0,1,2]]
            m.geom_rgba[g]=[1.,.53+.17*((i*.618)%1),.07+.08*((i*.414)%1),1.]
        self.sim.forward()
    def cheese_status(self):
        amounts={k:self.cheese_owner.count(k)*self.shred_mass for k in self.radii}
        grading=allocation(amounts,self.cheese_targets,.25,.08);coverage={};sectors={}
        hx,hy,_=self.geometry['cheese_flake_halfsize']
        for k,cells in self.cells.items():
            ids=[i for i,v in enumerate(self.cheese_owner) if v==k];mask=np.zeros(len(cells),bool)
            for i in ids:
                # Sample the visible footprint, not one cell per (now larger) piece.
                a=self.cheese_yaw[i];rot=np.array([[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]])
                q=(cells-self.cheese_pos[i,:2])@rot
                mask|=(abs(q[:,0])<hx+.002)&(abs(q[:,1])<hy+.002)
            coverage[k]=float(mask.mean());sectors[k]=len({int((np.arctan2(self.cheese_pos[i,1],self.cheese_pos[i,0])+np.pi)/(np.pi/2))%4 for i in ids})
        spill=self.cheese_owner.count('spill')*self.shred_mass;initial=self.cheese_count*self.shred_mass
        remaining=self.cheese_owner.count('container')*self.shred_mass;air=self.cheese_owner.count('air')*self.shred_mass
        conservation=abs(initial-remaining-air-spill-sum(amounts.values()))
        valid=bool(conservation<1e-8 and spill<=.05*initial and air==0 and all(coverage[k]>=.15 and sectors[k]>=3 for k in self.radii))
        return dict(success=grading['success'] and valid,allocation=grading,applied_g=amounts,target_g=self.cheese_targets,remaining_g=remaining,airborne_g=air,spill_g=spill,initial_g=initial,coverage=coverage,occupied_quadrants=sectors,conservation_error_g=conservation,physical_checks=valid)
    def cheese_context(self):
        return copy.deepcopy({k:(getattr(self,k).tolist() if isinstance(getattr(self,k),np.ndarray) else getattr(self,k)) for k in ['cheese_owner','cheese_pos','cheese_vel','cheese_source','cheese_yaw','dispense_credit']})
    def restore_cheese(self,c):
        for k,v in c.items():setattr(self,k,np.array(v) if k in ['cheese_pos','cheese_vel','cheese_source','cheese_yaw'] else copy.deepcopy(v))
        self.update_cheese_visuals()
