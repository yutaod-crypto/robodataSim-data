"""Render conserved reduced-model water surfaces and ballistic spill parcels."""
from pathlib import Path
import numpy as np
import mujoco


def axes(normal):
    z=np.asarray(normal);z=z/np.linalg.norm(z)
    x=np.cross([0,1,0],z);x/=np.linalg.norm(x)
    return np.column_stack((x,np.cross(z,x),z))


class WaterVisual:
    def __init__(self,folder):
        self.z=dict(np.load(Path(folder)/'water.npz'));self.packets=[]
        for a in (0,1):
            raw=self.z[f'parcels{a}']
            if not len(raw):continue
            bins=np.floor(raw[:,0]/.025).astype(int)
            for b in np.unique(bins):
                rows=raw[bins==b];v=rows[:,1];total=v.sum()
                center=np.average(rows,axis=0,weights=v);center[1]=total
                self.packets.append(center)
        self.packets=np.asarray(self.packets).reshape(-1,8)
        self._cache_key=None
        self._descriptors=[]

    def geometry(self,data,k):
        # Main and inset share one physical state. Build the same conserved
        # geometry once; cameras never enter this calculation.
        key=(k,float(data.time))
        if self._cache_key==key:return self._descriptors
        descriptors=[];now=data.time
        def geom(kind,size,pos,mat,rgba):
            descriptors.append((kind,np.asarray(size,float),np.asarray(pos,float),np.asarray(mat,float).ravel(),np.asarray(rgba,np.float32)))
        for a,v in enumerate(self.z['states'][k]):
            if v[0]<=0:continue
            cup=data.body(f'cup{a}');center=cup.xpos+cup.xmat.reshape(3,3)@np.array([0,0,v[5]])
            geom(mujoco.mjtGeom.mjGEOM_CYLINDER,[.0264,.00025,0],center,axes(v[2:5]),[.12,.44,.62,.88])
        table=data.body('breakfast_table');R=table.xmat.reshape(3,3);top=table.xpos+R@np.array([0,0,.0094]);normal=R[:,2]
        packets=self.packets[self.packets[:,0]<=now]
        def puddles(xy,vol,origin,rotation,rgba):
            if not len(vol):return
            _,ids=np.unique(np.floor(xy/.012).astype(int),axis=0,return_inverse=True)
            sums=np.bincount(ids,weights=vol)
            centers=np.column_stack([np.bincount(ids,weights=vol*xy[:,j])/sums for j in (0,1)])
            for center,total in zip(centers,sums):
                radius=np.sqrt(total/(np.pi*.0006))
                geom(mujoco.mjtGeom.mjGEOM_CYLINDER,[radius,.00015,0],origin+rotation@np.r_[center,.00015],rotation,rgba)
        if len(packets):
            dt=now-packets[:,0];volume=packets[:,1];p=packets[:,2:5];vel=packets[:,5:8]
            aa=-4.905*normal[2];bb=vel@normal;cc=(p-top)@normal
            hit=np.where(cc>0,(-bb-np.sqrt(np.maximum(0,bb*bb-4*aa*cc)))/(2*aa),0)
            hit=np.maximum(0,hit)
            landing=p+vel*hit[:,None];landing[:,2]-=4.905*hit*hit
            local=(landing-top)@R
            on_table=(np.abs(local[:,0])<.235)&(np.abs(local[:,1])<.155)
            airborne=dt<hit;wet=(~airborne)&on_table;outside=(~airborne)&(~on_table)
            xyz=p+vel*dt[:,None];xyz[:,2]-=4.905*dt*dt
            for i in np.flatnonzero(airborne):
                radius=(3*volume[i]/(4*np.pi))**(1/3)
                geom(mujoco.mjtGeom.mjGEOM_ELLIPSOID,[radius,radius,radius*1.4],xyz[i],np.eye(3),[.10,.42,.67,.85])
            puddles(local[wet,:2],volume[wet],top,R,[.12,.31,.37,.85])
            bench_hit=(vel[:,2]+np.sqrt(np.maximum(0,vel[:,2]**2+19.62*(p[:,2]-.8004))))/9.81
            for i in np.flatnonzero(outside&(dt<bench_hit)):
                radius=(3*volume[i]/(4*np.pi))**(1/3)
                geom(mujoco.mjtGeom.mjGEOM_SPHERE,[radius,0,0],xyz[i],np.eye(3),[.10,.42,.67,.85])
            bench=outside&(dt>=bench_hit)
            bench_xy=(p+vel*bench_hit[:,None])[bench,:2]
            # Group landed bench parcels with the same 12 mm rule as the
            # tabletop. Preserve every parcel's volume, including microspill.
            puddles(bench_xy,volume[bench],np.array([0,0,.80025]),np.eye(3),[.10,.31,.43,.7])
            self.visible_parcel_volume=float(volume.sum())
        else:self.visible_parcel_volume=0.
        self._cache_key=key;self._descriptors=descriptors
        return descriptors

    def add(self,renderer,data,k):
        scene=renderer.scene
        for args in self.geometry(data,k):
            if scene.ngeom>=scene.maxgeom:raise RuntimeError('Water renderer geom capacity')
            g=scene.geoms[scene.ngeom];mujoco.mjv_initGeom(g,*args)
            g.specular=.8;g.shininess=.9;scene.ngeom+=1
