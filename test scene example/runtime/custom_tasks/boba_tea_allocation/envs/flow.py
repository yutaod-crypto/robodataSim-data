"""Conserved ingredient proxies and co-located visible streams (not CFD)."""
import xml.etree.ElementTree as E
import numpy as np
from scipy.spatial.transform import Rotation
from ..assets.build import CUP_H,FLOOR

INGREDIENTS=('toppings','milk','tea')
MOUTHS={'toppings':np.array([-.048,0,.158]),'milk':np.array([-.045,0,.142]),'tea':np.array([-.047,0,.164])}
COLORS={'toppings':[.055,.016,.006,1.], 'milk':[.99,.96,.85,.96], 'tea':[.51,.23,.045,.9]}
SEGMENTS=16

def add_streams(worldbody):
    for name in INGREDIENTS:
        for i in range(SEGMENTS):
            E.SubElement(worldbody,'geom',name=f'{name}_stream{i}',type='sphere' if name=='toppings' else 'capsule',
                         size='.004' if name=='toppings' else '.002 .001',pos='0 0 -1',rgba='0 0 0 0',group='1',contype='0',conaffinity='0',mass='0')

def source_flow(env,name):
    p,r=env.pose(name);mouth=p+r@MOUTHS[name];outward=r@np.array([-1.,0.,0.])
    angle=np.arccos(np.clip(r[2,2],-1,1));amount=env.supply[name]
    if name=='toppings':threshold=np.deg2rad(48);maxrate=2.0
    else:
        radius=.0268 if name=='milk' else .0288
        fill=amount*1e-6/(np.pi*radius**2)
        threshold=np.arctan2(max(.005,MOUTHS[name][2]-.004-fill),-MOUTHS[name][0]);maxrate=14.
    # Flow only over the physical spout, not through an arbitrary side wall.
    aligned=outward[2]<-.7*np.sin(angle)
    rate=maxrate*float(np.clip((angle-threshold)/.30,0,1)) if aligned and amount>1e-9 else 0.
    return mouth,.04*outward,rate

def receiver(env,mouth,velocity):
    for name in ('cup0','cup1'):
        p,r=env.pose(name);height=mouth[2]-(p[2]+FLOOR+CUP_H)
        if r[2,2]<.965 or not .003<height<.24:continue
        t=(velocity[2]+np.sqrt(velocity[2]**2+2*9.81*height))/9.81
        impact=mouth[:2]+velocity[:2]*t
        if np.linalg.norm(impact-p[:2])<.027:return name
    return None

def update_streams(env):
    m=env.sim.model
    for name in INGREDIENTS:
        ids=[m.geom_name2id(f'{name}_stream{i}') for i in range(SEGMENTS)]
        m.geom_rgba[ids,3]=0
        mouth,velocity,rate=source_flow(env,name)
        if rate<=.001:continue
        dest=receiver(env,mouth,velocity)
        end=env.table_offset[2]+.004
        if dest:
            from ..assets.build import height_for_ml
            end=env.pose(dest)[0][2]+FLOOR+height_for_ml(sum(env.cups[dest].values()))
        height=max(.002,mouth[2]-end)
        t=(velocity[2]+np.sqrt(velocity[2]**2+2*9.81*height))/9.81
        times=np.linspace(0,t,SEGMENTS+1)
        if name=='toppings':
            # Moving dotted stream; its location follows the accounting trajectory.
            phase=(env.sim.data.time*2.)%1
            times=((np.arange(SEGMENTS)+phase)/SEGMENTS)*t
            points=mouth+times[:,None]*velocity;points[:,2]-=4.905*times**2
            for i,g in enumerate(ids):
                m.geom_pos[g]=points[i];m.geom_rgba[g]=COLORS[name] if i%3==0 else [0,0,0,0]
        else:
            points=mouth+times[:,None]*velocity;points[:,2]-=4.905*times**2
            for g,a,b in zip(ids,points[:-1],points[1:]):
                delta=b-a;z=delta/np.linalg.norm(delta);x=np.cross([0,1.,0],z);x/=np.linalg.norm(x);y=np.cross(z,x)
                m.geom_pos[g]=(a+b)/2;m.geom_size[g,:2]=[.0015,np.linalg.norm(delta)/2]
                m.geom_quat[g]=Rotation.from_matrix(np.column_stack([x,y,z])).as_quat()[[3,0,1,2]]
                m.geom_rgba[g]=COLORS[name]
