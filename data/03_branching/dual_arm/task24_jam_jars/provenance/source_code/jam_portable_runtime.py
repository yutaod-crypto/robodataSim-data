"""Standalone runtime matching the approved silicone-pad four-jar model.

Passive helical guides and reduced viscous flow are uncalibrated simulation
approximations. Only pad backing bonds change after measured pressure contact.
"""
from pathlib import Path
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from scipy.spatial import cKDTree
from jam_physics import coupling, settle_parcels
TABLE=.8
LID_HEIGHT=.124
PARCEL_ML=.20
PARCEL_RADIUS=(PARCEL_ML*1e-6*3/(4*np.pi))**(1/3)
MAX_PARCELS=1000
BREADS=np.array([[-.21,.12,.819],[-.21,-.12,.819],[-.39,.12,.819],[-.39,-.12,.819]])
FINISHED=np.array([[.3475,.1843,.801],[.48,.16,.801],[.48,.34,.801],[.30,.34,.801]])

class JamFlow:
    def __init__(self):
        self.stock=np.full(4,120.);self.pending=np.zeros(4)
        self.p=np.empty((0,3));self.v=np.empty((0,3));self.owner=np.empty(0,dtype=int)
        self.landed=np.empty(0,dtype=int);self.emitted=np.zeros(4)
        # Equal-volume quadrature of the cavity for retained volume at any tilt.
        k=np.arange(320);theta=k*2.399963229728653
        radius=.027*np.sqrt((k+.5)/len(k))
        xy=np.column_stack([radius*np.cos(theta),radius*np.sin(theta)])
        self.cells=np.vstack([np.column_stack([xy,np.full(len(k),z)]) for z in np.linspace(.008,.111,25)])
        self.capacity=np.pi*.027**2*(.111-.008)*1e6
    def step(self,dt,e):
        for i in range(4):
            r=e.rotation(f'jar{i}');p=e.position(f'jar{i}');up=r[2,:]
            if e.engaged_all[i] or up[2]>.8:continue
            radial=np.linalg.norm(up[:2]);edge=-.029*up[:2]/max(radial,1e-9)
            lip=np.r_[edge,.117]
            cutoff=float(lip@up)+.016  # effective yield head of the viscous prototype
            retained=self.capacity*np.mean(self.cells@up<cutoff)
            gap=np.linalg.norm(e.position(f'lid{i}')-(p+r@np.array([0,0,LID_HEIGHT])))
            excess=max(0.,self.stock[i]-retained)
            flow=min(1.6,excess*.07) if gap>.045 and radial>.2 and not e.engaged_all[i] else 0.
            volume=min(self.stock[i],flow*dt);self.stock[i]-=volume;self.pending[i]+=volume
            n=int((self.pending[i]+1e-10)/PARCEL_ML)
            if n:
                if len(self.p)+n>MAX_PARCELS:raise RuntimeError('Material parcel capacity exceeded')
                self.pending[i]-=n*PARCEL_ML;self.emitted[i]+=n*PARCEL_ML
                mouth=p+r@lip
                outward=r@np.r_[edge/.029,0.]
                points=np.tile(mouth,(n,1))+np.arange(n)[:,None]*outward[None,:]*.001
                vel=np.tile(outward*.018,(n,1))
                self.p=np.vstack([self.p,points]);self.v=np.vstack([self.v,vel])
                self.owner=np.r_[self.owner,np.full(n,i)];self.landed=np.r_[self.landed,np.full(n,-1)]
        if not len(self.p):return
        old=self.p.copy();self.v[:,2]-=9.81*dt;self.v*=np.exp(-4.5*dt);self.p+=self.v*dt
        r=PARCEL_RADIUS
        pairs=cKDTree(self.p).query_pairs(r*2.5,output_type='ndarray')
        settle_parcels(self.p,old,pairs,BREADS,r,self.landed)
        self.v=(self.p-old)/dt
        resting=(self.p[:,2]<TABLE+r+.001)|(self.landed>=0)
        self.v[resting]*=.12
    def report(self):
        deposit=np.array([np.sum((self.landed==i)&(self.owner==i))*PARCEL_ML for i in range(4)])
        return {'remaining_ml':self.stock.tolist(),'emitted_ml':self.emitted.tolist(),
                'on_corresponding_bread_ml':deposit.tolist(),
                'conservation_error_ml':float(abs(480-self.stock.sum()-self.pending.sum()-len(self.p)*PARCEL_ML)),
                'external_parcels':len(self.p)}

class JamRuntime:
    def __init__(self, scene, initial_state, omitted_objects=()):
        self.m=mujoco.MjModel.from_xml_path(str(scene));self.d=mujoco.MjData(self.m)
        names=[f'{kind}{i}' for i in range(4) for kind in ('jar','lid')]+['base_mat','grip_pad','opener']+[f'silicone_{a}_{j}' for a in range(2) for j in range(2)]
        names=[n for n in names if n not in omitted_objects]
        self.objects={n:self.id('body',n) for n in names}
        self.objgeom={n:set(np.flatnonzero(self.m.geom_bodyid==b)) for n,b in self.objects.items()}
        self.robot_q=[];self.robot_v=[];self.robot_act=[];self.grip_act=[];self.eef=[];self.fingers=[];self.finger_q=[]
        for a in range(2):
            js=[self.id('joint',f'robot{a}_joint{i}') for i in range(1,8)]
            self.robot_q.append(self.m.jnt_qposadr[js]);self.robot_v.append(self.m.jnt_dofadr[js])
            self.robot_act.append([self.id('actuator',f'robot{a}_torq_j{i}') for i in range(1,8)])
            self.grip_act.append([self.id('actuator',f'gripper{a}_right_gripper_finger_joint{i}') for i in (1,2)])
            self.finger_q.append([self.m.jnt_qposadr[self.id('joint',f'gripper{a}_right_finger_joint{i}')] for i in (1,2)])
            self.eef.append(self.id('site',f'gripper{a}_right_grip_site'))
            self.fingers.append([{self.id('geom',f'gripper{a}_right_finger{i}_{s}') for s in ('collision','pad_collision')} for i in (1,2)])
        self.d.time=initial_state[0];self.d.qpos[:]=initial_state[1:1+self.m.nq];self.d.qvel[:]=initial_state[1+self.m.nq:1+self.m.nq+self.m.nv]
        if self.m.na:self.d.act[:]=initial_state[1+self.m.nq+self.m.nv:]
        mujoco.mj_forward(self.m,self.d)
        self.engaged_all=np.ones(4,dtype=bool);self.angle_all=np.zeros(4);self.yaw_all=np.zeros(4)
        self.separated=np.zeros(4,dtype=bool);self.captured=np.zeros(4,dtype=bool)
        self.release_events=[];self.closure_events=[];self.flow=JamFlow();self.active=0;self.select(0)
        self.detent=np.array([0.,.12,.12,.65]);self.detent_width=.40
        self.thread_bodies=np.array([[self.objects[f'jar{i}'],self.objects[f'lid{i}']] for i in range(4)])
        self.thread_dofs=np.array([[self.m.jnt_dofadr[self.m.body_jntadr[b]] for b in pair] for pair in self.thread_bodies])
        self.axis_guides=np.array([[self.id('equality',f'screw_axis_{i}_{j}') for j in (0,1)] for i in range(4)])
        self.pad_installed=np.zeros((2,2),dtype=bool);self.pad_contacts=np.zeros((2,2,2));self.pad_events=[]
        self.original_fingers=[[set(f) for f in fs] for fs in self.fingers]
        self.steps=0;self.minimum_contact=0.;self.contact_worst=None;self.substep_audit=None
    def snapshot(self):return np.r_[self.d.time,self.d.qpos,self.d.qvel,self.d.act].copy()
    def proprio(self):
        return np.concatenate([np.r_[self.d.qpos[self.robot_q[a]],self.eef_position(a),Rotation.from_matrix(self.eef_rotation(a)).as_quat(),self.d.qpos[self.finger_q[a]]] for a in range(2)])
    def report(self):
        return dict(engaged_all=self.engaged_all.tolist(),angles=self.angle_all.tolist(),material=self.flow.report(),silicone_installed=self.pad_installed.tolist())

    def id(self,kind,name):
        result=mujoco.mj_name2id(self.m,getattr(mujoco.mjtObj,'mjOBJ_'+kind.upper()),name)
        if result<0:raise KeyError((kind,name))
        return result

    def position(self,n):return self.d.xpos[self.objects[n]].copy()

    def rotation(self,n):return self.d.xmat[self.objects[n]].reshape(3,3).copy()

    def eef_position(self,a):return self.d.site_xpos[self.eef[a]].copy()

    def eef_rotation(self,a):return self.d.site_xmat[self.eef[a]].reshape(3,3).copy()

    def bilateral(self,a,n):
        pairs=self.d.contact.geom[:self.d.ncon]
        return all(any((x in f and y in self.objgeom[n]) or (y in f and x in self.objgeom[n]) for x,y in pairs) for f in self.fingers[a])

    def touching(self,n,other):
        ids=self.objgeom[n];otherids=self.objgeom[other] if other in self.objects else {self.id('geom',other)}
        return any((a in ids and b in otherids) or (b in ids and a in otherids) for a,b in self.d.contact.geom[:self.d.ncon])
    def select(self,i):
        self.active=i
        for n in ('jar','lid'):
            self.objects[n]=self.objects[f'{n}{i}'];self.objgeom[n]=self.objgeom[f'{n}{i}']
        self.sync_active()

    def sync_active(self):
        self.engaged=bool(self.engaged_all[self.active]);self.angle=float(self.angle_all[self.active]);self.last_yaw=float(self.yaw_all[self.active])

    def step_control(self,control):
        self.d.ctrl[:]=control
        for k in range(round(.05/self.m.opt.timestep)):
            self.apply_thread();mujoco.mj_step(self.m,self.d)
            if self.substep_audit is not None:self.substep_audit(self)
            if (k+1)%round(.01/self.m.opt.timestep)==0:self.flow.step(.01,self)
        self.sync_active();self.steps+=1
        self.update_adhesive_contacts()
        if not np.isfinite(self.d.qpos).all():raise RuntimeError('Nonfinite physics')
        if self.d.ncon:
            k=int(np.argmin(self.d.contact.dist[:self.d.ncon]));c=self.d.contact[k]
            if c.dist<self.minimum_contact:
                self.minimum_contact=float(c.dist);self.contact_worst={'time':float(self.d.time),'distance':float(c.dist),'geoms':[self.m.geom(g).name if g>=0 else 'deformable_cloth' for g in (c.geom1,c.geom2)]}
    def apply_thread(self):
        self.d.qfrc_applied[:]=0
        codes=coupling(self.d.xpos,self.d.xmat,self.d.qvel,self.d.qfrc_applied,
            self.thread_bodies,self.thread_dofs,self.engaged_all,self.angle_all,self.yaw_all,
            self.separated,self.captured,self.m.opt.timestep,self.detent,self.detent_width,
            950.,950.,3.,1.5,20.)
        for i,pair in enumerate(self.axis_guides):
            self.d.eq_active[pair]=self.engaged_all[i]
            self.m.eq_data[pair,5]=.124+.004*self.angle_all[i]+np.array([-.02,.02])
        for i,code in enumerate(codes):
            if code==1:self.release_events.append({'jar':i,'time':float(self.d.time),'angle':float(self.angle_all[i])})
            elif code==2:self.closure_events.append({'jar':i,'event':'thread_reengaged','time':float(self.d.time),'angle':float(self.angle_all[i])})
    def update_adhesive_contacts(self):
        for arm in range(2):
            for j in range(2):
                if self.pad_installed[arm, j]:
                    continue
                name = f'silicone_{arm}_{j}'
                gid = self.id('geom', name + '_contact')
                for finger in range(2):
                    force = 0.
                    for k, c in enumerate(self.d.contact):
                        if gid in c.geom and any(g in self.original_fingers[arm][finger] for g in c.geom):
                            wrench = np.zeros(6)
                            mujoco.mj_contactForce(self.m, self.d, k, wrench)
                            force += max(0., wrench[0])
                    self.pad_contacts[arm, j, finger] = (self.pad_contacts[arm, j, finger] + .05
                                                         if force > .8 else 0.)
                    if self.pad_contacts[arm, j, finger] >= .30:
                        self.attach_backing(arm, j, finger, force)
                        break

    def attach_backing(self, arm, j, finger, force):
        name = f'silicone_{arm}_{j}'
        pad = self.objects[name]
        tip = self.id('body', f'gripper{arm}_right_finger_joint{finger + 1}_tip')
        eq = self.id('equality', f'{name}_backing{finger}')
        r = self.d.xmat[pad].reshape(3, 3)
        relative = r.T @ self.d.xmat[tip].reshape(3, 3)
        q = Rotation.from_matrix(relative).as_quat()
        self.m.eq_data[eq, 3:6] = r.T @ (self.d.xpos[tip] - self.d.xpos[pad])
        self.m.eq_data[eq, 6:10] = q[[3, 0, 1, 2]]
        self.d.eq_active[self.id('equality', name + '_carrier')] = False
        self.d.eq_active[eq] = True
        self.pad_installed[arm, j] = True
        self.fingers[arm][finger].add(self.id('geom', name + '_contact'))
        event = dict(phase='silicone_backing_bond_from_pressure', arm=arm, pad=name,
                     finger=finger, normal_force_n=float(force), time=float(self.d.time))
        self.pad_events.append(event)
        print('PAD_ATTACHED', event, flush=True)
