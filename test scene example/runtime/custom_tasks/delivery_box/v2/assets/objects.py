from pathlib import Path
import mujoco
import numpy as np
from robosuite.models.objects import MujocoXMLObject
from scipy.spatial.transform import Rotation
from .build import SPECS
HERE=Path(__file__).resolve().parent


def bounds(model,data,gids,origin=None,frame=None):
    origin=np.zeros(3) if origin is None else origin
    frame=np.eye(3) if frame is None else frame
    lows=[];highs=[]
    for gid in gids:
        r=frame.T@data.geom_xmat[gid].reshape(3,3)
        p=frame.T@(data.geom_xpos[gid]-origin)
        s=model.geom_size[gid];kind=int(model.geom_type[gid])
        if kind==int(mujoco.mjtGeom.mjGEOM_BOX):extent=abs(r)@s
        elif kind==int(mujoco.mjtGeom.mjGEOM_CYLINDER):extent=s[0]*np.sqrt(np.maximum(0,1-r[:,2]**2))+s[1]*abs(r[:,2])
        elif kind==int(mujoco.mjtGeom.mjGEOM_CAPSULE):extent=s[0]+s[1]*abs(r[:,2])
        elif kind==int(mujoco.mjtGeom.mjGEOM_ELLIPSOID):extent=np.sqrt((r*r)@(s*s))
        elif kind==int(mujoco.mjtGeom.mjGEOM_MESH):
            mesh=int(model.geom_dataid[gid]);start=int(model.mesh_vertadr[mesh]);count=int(model.mesh_vertnum[mesh])
            vertices=model.mesh_vert[start:start+count]@r.T+p
            lows.append(vertices.min(0));highs.append(vertices.max(0));continue
        else:raise ValueError('Unsupported collision geometry')
        lows.append(p-extent);highs.append(p+extent)
    return np.min(lows,axis=0),np.max(highs,axis=0)


class PackingProp(MujocoXMLObject):
    def __init__(self,name):
        super().__init__(str(HERE/(name+'.xml')),name=name,obj_type='all',duplicate_collision_geoms=True)
        self.full_dimensions=np.array(SPECS[name])
        self.bound_model=mujoco.MjModel.from_xml_path(str(HERE/(name+'.xml')))
        self.bound_data=mujoco.MjData(self.bound_model);mujoco.mj_forward(self.bound_model,self.bound_data)
    def local_bounds(self,rotation):
        return bounds(self.bound_model,self.bound_data,range(self.bound_model.ngeom),frame=rotation.T)


class ShallowBox(MujocoXMLObject):
    def __init__(self):
        super().__init__(str(HERE/'box.xml'),name='packing_box',joints=None,obj_type='all',duplicate_collision_geoms=True)
    @property
    def lid_joint(self):return self.naming_prefix+'lid_hinge'


class PoseSampler:
    def __init__(self,objects,rng,offset):self.objects=objects;self.rng=rng;self.offset=offset;self.last_samples=[]
    def sample(self):
        from .workspace import XY,contains,PROP_GAP,BOX_XY
        # Spread objects out and reserve room for the gripper, not just the props.
        # Reject whole layouts if sequential placement leaves no room for an item.
        for restart in range(1000):
            result={};placed=[];rows={}
            for index in self.rng.permutation(len(self.objects)):
                obj=self.objects[index]
                for attempt in range(600):
                    yaw=self.rng.uniform(-np.pi/8,np.pi/8) if obj.name=='spoon' else self.rng.uniform(-np.pi,np.pi)
                    r=Rotation.from_euler('z',yaw).as_matrix();low,high=obj.local_bounds(r)
                    xy=np.array([self.rng.uniform(XY[0]+.004,XY[1]-.004),self.rng.uniform(XY[2]+.004,XY[3]-.004)])
                    grip=xy+(r@[-.020,0,0])[:2] if obj.name=='spoon' else xy
                    if not contains(grip,.003):continue
                    a,b=xy+low[:2],xy+high[:2]
                    if np.any(a<-.55) or np.any(b>.55):continue
                    if any(np.all(b+PROP_GAP>c) and np.all(d+PROP_GAP>a) for c,d in placed):continue
                    # Keep prop footprints away from the relocated fixture.
                    box_low=np.array(BOX_XY)-[.1085,.131]
                    box_high=np.array(BOX_XY)+[.1085,.131]
                    if np.all(b+.09>box_low) and np.all(box_high+.09>a):continue
                    pos=self.offset+np.r_[xy,-low[2]+.002]
                    q=Rotation.from_matrix(r).as_quat()[[3,0,1,2]]
                    result[obj.name]=(pos,q,obj);placed.append((a,b))
                    rows[obj.name]=dict(name=obj.name,mode='flat' if obj.name=='spoon' else 'upright',
                        position=pos.tolist(),quaternion_wxyz=q.tolist(),grasp_xy=grip.tolist(),area='spread_pickup_zone')
                    break
                else:break
            if len(result)==len(self.objects):
                # Reserve the robot-side cup and bottle entry corridors. Reject a
                # whole layout when another prop blocks the horizontal grasp.
                blocked=False
                for tall_name in ('bottle','cup'):
                    bp,bq,_=result[tall_name];br=Rotation.from_quat(bq[[1,2,3,0]]).as_matrix()
                    normals=[br@np.array([np.cos(k*np.pi/4),np.sin(k*np.pi/4),0.]) for k in range(8)]
                    close=max(normals,key=lambda n:n[1]);entry=np.cross(close,[0.,0.,1.])
                    corners=np.array([bp[:2]+a*entry[:2]+b*close[:2] for a in [-.20,.015] for b in [-.05,.05]])
                    corridor_low,corridor_high=corners.min(0),corners.max(0)
                    for name,(op,oq,other) in result.items():
                        if name==tall_name:continue
                        low,high=other.local_bounds(Rotation.from_quat(oq[[1,2,3,0]]).as_matrix())
                        if np.all(op[:2]+high[:2]>corridor_low) and np.all(corridor_high>op[:2]+low[:2]):
                            blocked=True;break
                if blocked:continue
                self.last_samples=[rows[obj.name] for obj in self.objects];return result
        raise RuntimeError('Could not place all props within the spread pickup region')
