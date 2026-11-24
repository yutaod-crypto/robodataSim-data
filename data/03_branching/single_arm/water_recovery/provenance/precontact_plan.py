"""Find redundant pre-close waits using the recorded end-effector pose."""
import numpy as np
import mujoco

def tool_poses(env, states):
    model=env.sim.model._model;data=mujoco.MjData(model)
    site=model.site(env.robots[0].part_controllers['right'].ref_name).id
    positions=[];rotations=[]
    for state in states:
        data.qpos[:]=state[1:1+model.nq];mujoco.mj_kinematics(model,data)
        positions.append(data.site_xpos[site].copy());rotations.append(data.site_xmat[site].reshape(3,3).copy())
    return np.asarray(positions),np.asarray(rotations)

def scene_coordinates(env,states):
    model=env.sim.model._model;positions=[];quaternions=[];fixtures=[]
    for j in range(model.njnt):
        name=model.joint(j).name or ''
        if name.startswith('robot0_'):continue
        adr=int(model.jnt_qposadr[j]);typ=int(model.jnt_type[j])
        if typ==0:
            positions.append(states[:,1+adr:1+adr+3]);quaternions.append(states[:,1+adr+3:1+adr+7])
        elif typ in (2,3):fixtures.append(states[:,1+adr])
    n=len(states)
    return (np.stack(positions,axis=1) if positions else np.empty((n,0,3)),
            np.stack(quaternions,axis=1) if quaternions else np.empty((n,0,4)),
            np.stack(fixtures,axis=1) if fixtures else np.empty((n,0)))

def precontact_plan(actions, phases, positions, rotations, contacts, scene=None):
    names=np.array([p.decode() if isinstance(p,bytes) else str(p) for p in phases])
    protected=np.array([any(word in p.lower() for word in ('observe','inspect','conceal','memor','pour','cut','wipe','spread')) or p in ('0','1','2','3') for p in names])
    keep=np.ones(len(actions),bool);edits=[]
    for boundary in np.flatnonzero((actions[:-1,-1]<0)&(actions[1:,-1]>0))+1:
        lower=max(20,boundary-60)
        distance=np.linalg.norm(positions[lower:boundary]-positions[boundary],axis=1)
        relative=rotations[lower:boundary]@rotations[boundary].T
        angle=np.arccos(np.clip((np.trace(relative,axis1=1,axis2=2)-1)/2,-1,1))
        stationary_scene=np.zeros(boundary-lower,bool)
        if scene is not None:
            xyz,quat,fixture=scene;stationary_scene[:]=True
            if xyz.shape[1]:stationary_scene &= np.max(np.linalg.norm(xyz[lower:boundary]-xyz[boundary],axis=2),axis=1)<.0005
            if quat.shape[1]:
                dot=np.abs(np.sum(quat[lower:boundary]*quat[boundary],axis=2))
                stationary_scene &= np.max(2*np.arccos(np.clip(dot,-1,1)),axis=1)<.0175
            if fixture.shape[1]:stationary_scene &= np.max(np.abs(fixture[lower:boundary]-fixture[boundary]),axis=1)<.0001
        ready=(distance<.001)&(angle<.01)&(~contacts[lower:boundary]|stationary_scene)&~protected[lower:boundary]&(actions[lower:boundary,-1]<0)
        start=boundary
        while start>lower and ready[start-lower-1]:start-=1
        if boundary-start<13:continue
        lo=start+3;hi=boundary-6
        if hi-lo<4:continue
        keep[lo:hi]=False
        edits.append(dict(start=int(lo),end=int(hi),phase=str(names[start]),kind='precontact_pose_reached_wait',
            seconds_removed=float((hi-lo)/20),closure_source_frame=int(boundary),
            max_position_difference_m=float(distance[start-lower:].max()),
            max_orientation_difference_rad=float(angle[start-lower:].max()),
            includes_settled_contact=bool(contacts[lo:hi].any()),
            final_settling_frames_preserved=6))
    return np.flatnonzero(keep),edits

def self_test():
    a=np.zeros((100,8));a[:,-1]=-1;a[80:,-1]=1
    p=np.zeros((100,3));r=np.tile(np.eye(3),(100,1,1));ph=np.full(100,'pregrasp')
    idx,edits=precontact_plan(a,ph,p,r,np.zeros(100,bool));assert edits
    assert np.all(np.isin(np.arange(74,100),idx))
    _,edits=precontact_plan(a,ph,p,r,np.ones(100,bool));assert not edits
    p[:,0]=np.arange(100)*.001
    _,edits=precontact_plan(a,ph,p,r,np.zeros(100,bool));assert not edits
    print('PASS: precontact endpoint tolerance, retained settling/closure, contact and moving-tool protection')

if __name__=='__main__':self_test()
