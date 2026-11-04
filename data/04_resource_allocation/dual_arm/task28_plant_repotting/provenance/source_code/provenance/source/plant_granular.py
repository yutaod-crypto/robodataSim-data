"""Local deterministic granular approximation and two-way body force coupling."""
import ctypes
import subprocess
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent


class Granular:
    def __init__(self,n=8500,radius=.003):
        src=HERE/'plant_granular.cpp';lib=Path('/tmp/plant_granular.so')
        if not lib.exists() or lib.stat().st_mtime<src.stat().st_mtime:
            subprocess.run(['g++','-O3','-std=c++17','-shared','-fPIC',str(src),'-o',str(lib)],check=True)
        self.lib=ctypes.CDLL(str(lib));self.fn=self.lib.granular_step
        self.lib.granular_reset()
        arr=np.ctypeslib.ndpointer(dtype=np.float64,flags='C_CONTIGUOUS')
        self.fn.argtypes=[ctypes.c_int,arr,arr,ctypes.c_double,ctypes.c_double,ctypes.c_double,
                         ctypes.c_int,arr,arr,ctypes.c_int]
        self.fn.restype=None
        self.lib.granular_set_previous.argtypes=[ctypes.c_int,arr]
        self.n=n;self.radius=radius;self.mass=.0000875
        i=np.arange(n)
        # Low stock bed, with a clear approach strip at the open rear lip.
        self.p=np.column_stack([(i%46)*.00625-.140625-.10,
                               ((i//46)%30)*.00625+.131,
                               .814+(i//(46*30))*.0063]).astype(float)
        self.p+=np.random.default_rng(12).uniform(-.0008,.0008,self.p.shape)
        self.v=np.zeros_like(self.p)
        self.collision_rows=[];self.collision_bodies=[]

    def colliders(self,e):
        rows=[];bids=[]
        def add(kind,pos,rot,size,bid):
            rows.append(np.r_[kind,pos,np.asarray(rot).ravel(),size]);bids.append(bid)
        I=np.eye(3)
        # Stock tray and scoop are composed of their actual box collision geoms.
        if not hasattr(self,'geom_cache'):
            self.geom_cache=[]
            for gid in range(e.m.ngeom):
                name=e.m.geom(gid).name
                if (((name.startswith('tray_') or name.startswith('scoop_')) and e.m.geom_type[gid]==6)
                        or name.startswith('soil_cup_')
                        or (name.startswith('plant_') and name.endswith('_grip'))
                        or ('finger' in name and name.endswith(('pad_collision','extension')))):self.geom_cache.append(gid)
        for gid in self.geom_cache:
            kind=3 if e.m.geom(gid).name.startswith(('scoop_','soil_cup_')) else 0
            if e.m.geom_type[gid]==5:kind=1
            add(kind,e.d.geom_xpos[gid],e.d.geom_xmat[gid].reshape(3,3),e.m.geom_size[gid],e.m.geom_bodyid[gid])
        for i,r in enumerate((.046,.0535,.066)):
            name=f'pot_{i}';R=e.rotation(name);p=e.position(name);bid=e.objects[name]
            add(2,p+R@[0,0,.048],R,[r,.048,.004],bid)
            add(1,p+R@[0,0,.0005],R,[r,.0045,0],bid)
            name=f'plant_{i}';R=e.rotation(name);p=e.position(name);bid=e.objects[name]
            from benchmark.environments.plant_transplant import ROOT_HEIGHT, ACCEPTANCE
            if ACCEPTANCE:
                for z,rad,half in ((.003,.007,.003),(.0105,.014,.0045),(.020,.022,.005)):
                    add(1,p+R@[0,0,z],R,[rad,half,0],bid)
            else:add(1,p+R@[0,0,ROOT_HEIGHT/2],R,[.022,ROOT_HEIGHT/2,0],bid)
            add(1,p+R@[0,0,.074],R,[.0022,.0332,0],bid)
        return np.ascontiguousarray(rows,dtype=float),np.array(bids,dtype=int)

    def step(self,e,dt=.004):
        rows,bids=self.colliders(e);forces=np.zeros((len(rows),6))
        if self.n:self.fn(self.n,self.p,self.v,self.radius,self.mass,dt,len(rows),rows,forces,5)
        self.last_rows=rows.copy()
        e.d.xfrc_applied[:]=0
        # Convert each collider-center moment to the inertial COM convention.
        torque=forces[:,3:]+np.cross(rows[:,1:4]-e.d.xipos[bids],forces[:,:3])
        active=bids!=0
        np.add.at(e.d.xfrc_applied,bids[active],np.column_stack([forces[:,:3],torque])[active])
        # Planning preset: a sufficiently buried plug receives the compliant
        # rotational resistance of packed soil. This is a force model, not a
        # pose reset or post-release weld; translation and yaw remain free.
        if e.tool_name=='soil_cup':
            for i,active in enumerate(e.soil_support_active):
                if not active:continue
                bid=e.objects[f'plant_{i}'];up=e.rotation(f'plant_{i}')[:,2]
                normal=e.rotation(f'pot_{i}')[:,2];omega=e.d.cvel[bid,:3]
                from benchmark.environments.plant_transplant import ACCEPTANCE
                stiffness,damping=(.12,.010) if ACCEPTANCE else (.03,.003)
                e.d.xfrc_applied[bid,3:]+=stiffness*np.cross(up,normal)-damping*(omega-normal*np.dot(omega,normal))
                if ACCEPTANCE:
                    delta=e.position(f'plant_{i}')-e.position(f'pot_{i}')
                    tangent=delta-normal*np.dot(delta,normal)
                    velocity=e.d.cvel[bid,3:];velocity=velocity-normal*np.dot(velocity,normal)
                    lateral=-40.*tangent-1.5*velocity
                    e.d.xfrc_applied[bid,:3]+=lateral
                    center=e.position(f'plant_{i}')+e.rotation(f'plant_{i}')@[0,0,.0125]
                    e.d.xfrc_applied[bid,3:]+=np.cross(center-e.d.xipos[bid],lateral)
        return forces
