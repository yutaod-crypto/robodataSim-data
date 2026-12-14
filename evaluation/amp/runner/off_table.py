"""Trusted native-memory failure and collision-bounds object-loss termination."""
import numpy as np
import mujoco
PROFILE='label_memory_native_and_off_table_v1'
PUBLIC_RULE=('The episode ends on any irreversible memory-rule failure described above, or if a required package falls completely off the table and at least 5 cm below its surface. Valid pad/scale/tray placement, overhangs, and objects held above the table do not trigger the off-table rule.')
def bounds(model,data,gids,origin=None,frame=None):
    origin=np.zeros(3) if origin is None else origin
    frame=np.eye(3) if frame is None else frame
    lows=[];highs=[]
    for gid in gids:
        r=frame.T@data.geom_xmat[gid].reshape(3,3)
        p=frame.T@(data.geom_xpos[gid]-origin)
        s=model.geom_size[gid];kind=int(model.geom_type[gid])
        if kind==int(mujoco.mjtGeom.mjGEOM_SPHERE):extent=np.full(3,s[0])
        elif kind==int(mujoco.mjtGeom.mjGEOM_BOX):extent=abs(r)@s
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

def required_parts(env):return env.packages
def detect(env,step):
    if env.history.violations:
        return dict(profile=PROFILE,reason='native_irreversible_memory_failure',native_reason=list(env.history.violations),step=int(step))
    m,d=env.sim.model,env.sim.data
    table=m.geom_name2id('table_collision');assert int(m.geom_type[table])==6
    origin=d.geom_xpos[table];rotation=d.geom_xmat[table].reshape(3,3);half=m.geom_size[table]
    if not hasattr(env,'_label_loss_geoms'):
        env._label_loss_geoms=[(o.name,[m.geom_name2id(n) for n in o.contact_geoms]) for o in required_parts(env)]
    for name,gids in env._label_loss_geoms:
        low,high=bounds(m,d,gids,origin,rotation)
        outside=np.any(high[:2]<-half[:2]) or np.any(low[:2]>half[:2])
        if outside and high[2]<half[2]-.05:
            return dict(profile=PROFILE,reason='required_object_fell_off_table',object=name,step=int(step),bounds_in_table_frame=[low.tolist(),high.tolist()],table_half_size=half.tolist(),height_margin_m=.05)
    return None
