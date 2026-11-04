"""Compiled reciprocal passive screw coupling for independent free bodies."""
import numpy as np
from numba import njit


@njit(cache=True)
def settle_parcels(p,old,pairs,breads,r,landed):
    for _ in range(4):
        for a,b in pairs:
            delta=p[a]-p[b];distance=np.linalg.norm(delta)
            if distance>1e-9:
                amount=max(-.0004,min(.002,2*r-distance))*.24
                correction=amount*delta/distance
                p[a]+=correction;p[b]-=correction
        for k in range(len(p)):
            p[k,2]=max(p[k,2],.8+r)
            for j in range(len(breads)):
                b=breads[j]
                if abs(p[k,0]-b[0])<.045 and abs(p[k,1]-b[1])<.044 and p[k,2]<b[2]+r:
                    p[k,2]=b[2]+r;landed[k]=j
                    p[k,0]=.7*old[k,0]+.3*p[k,0];p[k,1]=.7*old[k,1]+.3*p[k,1]


@njit(cache=True)
def coupling(xpos,xmat,qvel,qfrc,body_ids,dof_ids,engaged,angles,yaws,separated,captured,dt,detent,width,lateral_stiffness=950.,axial_stiffness=950.,damping=3.,tilt_stiffness=1.5,closed_stiffness=1.5):
    events=np.zeros(4,np.int64)
    for i in range(4):
        jb,cb=body_ids[i];jv,cv=dof_ids[i]
        rj=xmat[jb].reshape(3,3);rc=xmat[cb].reshape(3,3)
        rel=rj.T@rc;yaw=np.arctan2(rel[1,0],rel[0,0]);delta=np.arctan2(np.sin(yaw-yaws[i]),np.cos(yaw-yaws[i]));yaws[i]=yaw
        if engaged[i]:angles[i]+=delta
        p=xpos[cb];local=rj.T@(p-xpos[jb]);axis=rj[:,2].copy()
        wj=rj@qvel[jv+3:jv+6];wc=rc@qvel[cv+3:cv+6];omega=wc-wj;spin=np.dot(omega,axis)
        if not engaged[i]:
            sep=local.copy();sep[2]-=.124
            if np.linalg.norm(sep)>.04:separated[i]=True
            phase=yaw%(2*np.pi)
            if (separated[i] and np.linalg.norm(local[:2])<.005 and rel[2,2]>.992
                and abs(local[2]-(.124+.004*1.85))<.004 and abs(phase-1.85)<.30 and spin<-.025):
                engaged[i]=True;angles[i]=phase;captured[i]=True;events[i]=2
            else:continue
        angle=angles[i]
        if angle>=1.85 and local[2]>=.124+.004*1.85-.002 and spin>0:
            engaged[i]=False;events[i]=1;continue
        target=xpos[jb]+axis*(.124+.004*angle)
        jar_v=qvel[jv:jv+3]+np.cross(wj,p-xpos[jb])
        v=qvel[cv:cv+3]-jar_v-axis*.004*spin
        error_p=target-p;along=np.dot(error_p,axis)
        force=lateral_stiffness*(error_p-axis*along)+axial_stiffness*axis*along-damping*v
        c,s=np.cos(yaw),np.sin(yaw)
        rz=np.array([[c,-s,0.],[s,c,0.],[0.,0.,1.]])
        error=rj@rz@rc.T
        tilt=.5*np.array([error[2,1]-error[1,2],error[0,2]-error[2,0],error[1,0]-error[0,1]])
        # Implicit dissipative spin friction avoids the explicit low-inertia
        # chatter that otherwise requires a very small physics timestep.
        effective_inertia=.000035
        lo,hi=0.,abs(spin)
        for _ in range(14):
            mid=(lo+hi)*.5
            residual=mid+dt/effective_inertia*(.045*np.tanh(mid/.15)+.003*mid)-abs(spin)
            if residual>0:hi=mid
            else:lo=mid
        next_spin=np.sign(spin)*(lo+hi)*.5
        friction=effective_inertia*(next_spin-spin)/dt
        torque=tilt_stiffness*tilt-.018*(omega-axis*spin)+axis*(friction-.004*np.dot(force,axis))
        # Conservative breakaway barrier: fixed at initialization, naturally
        # disappears beyond its angular extent and assists reverse closure.
        if 0<angle<width:torque-=axis*detent[i]*np.sin(np.pi*angle/width)
        if angle<0:torque+=axis*(-closed_stiffness*angle-.015*min(0.,spin))
        qfrc[cv:cv+3]+=force;qfrc[cv+3:cv+6]+=rc.T@torque
        qfrc[jv:jv+3]-=force;qfrc[jv+3:jv+6]+=rj.T@(-torque-np.cross(p-xpos[jb],force))
    return events
