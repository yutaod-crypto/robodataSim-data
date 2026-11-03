"""Independent vacuum trajectory, contact, dependency and continuous replay QA.

This module uses only MuJoCo / NumPy and is included in the portable package.
"""
import hashlib
import json
import ctypes
from pathlib import Path
import mujoco
import numpy as np

OBJECTS=('vacuum','cup','bin','top','bottom','mount_clip')+tuple(f'debris{i}' for i in range(16))
CATEGORIES=('all','inter_arm','self_collision','robot_fixture','arm_object','unintended_gripper','grasp_contact','mechanism')
CONTACT_VERSION='vacuum-contacts-v4-filter-free-continuous-return'
# Existing contact-based acceptance distinguishes numerical contact compliance
# from arm collisions. Passive lid detents and table settling are reported
# separately; their compliant mechanism envelope is 3 mm.
LIMITS=dict(all=.003,inter_arm=.0005,self_collision=.0005,robot_fixture=.0005,
            arm_object=.0005,unintended_gripper=.0005,grasp_contact=.0015,mechanism=.003)

def snapshot(d):return np.r_[d.time,d.qpos,d.qvel,d.act]

def restore(m,d,s):
    d.time=s[0];d.qpos[:]=s[1:1+m.nq];d.qvel[:]=s[1+m.nq:1+m.nq+m.nv]
    if m.na:d.act[:]=s[1+m.nq+m.nv:]
    mujoco.mj_forward(m,d)

def geom_owners(m):
    roots={m.body(n).id:i for i,n in enumerate(OBJECTS)};owners=np.full(m.ngeom,-1,int)
    for g in range(m.ngeom):
        b=int(m.geom_bodyid[g])
        while b and b not in roots:b=int(m.body_parentid[b])
        if b in roots:owners[g]=roots[b]
    return owners

def expected(phase):
    right={'cup'};left=set()
    if 'mount_clip' in phase or 'mount_retaining_clip' in phase:right.add('mount_clip')
    if phase.startswith('left_') and ('bottom' in phase):left.add('bottom')
    initial=('left_supports_vacuum','right_releases_mount_clip','right_grasps_dustcup','right_aligns_tongue',
             'right_withdraws_lower_tongue','right_lifts_detached','left_releases_supported_motor')
    final=('right_returns_cup','right_raises_empty_hand','left_regrips_motor','right_aligns_cup_with_mount','right_aligns_lower_tongue',
           'right_approaches_mount','right_inserts_lower_tongue','right_settles_lower_tongue','right_releases_mechanically',
           'right_closes_mount','left_releases_completed_vacuum')
    if phase.startswith(initial+final):left.add('vacuum')
    if phase.startswith(('initial','left_supports_vacuum','right_releases_mount_clip',
                         'right_closes_mount_retaining_clip','left_releases_completed_vacuum',
                         'right_raises_empty_hand','arm0_clears_complete','arm1_clears_complete')):
        right.discard('cup')
    empty_approach=phase.endswith(('_wrist_clearance_route','_clearance_route','_approach','_align_with_supported_shell'))
    if empty_approach:
        if phase.startswith('left_'):left.clear()
        elif phase.startswith('right_'):right.clear()
    if phase.endswith('_clears_supported_cup'):right.discard('cup')
    return right,left

class ContactAudit:
    def __init__(self,m,use_native=True):
        self.m=m;self.owners=geom_owners(m);self.arm=np.full(m.ngeom,-1,int)
        self.gripper=np.zeros(m.ngeom,bool);self.fixture=np.zeros(m.ngeom,bool)
        for g in range(m.ngeom):
            name=m.geom(g).name or ''
            for a in (0,1):
                if name.startswith((f'robot{a}_',f'gripper{a}_')):self.arm[g]=a
            self.gripper[g]=name.startswith('gripper') or '_right_hand_' in name
            self.fixture[g]=name in ('table_collision','floor')
        self.rows=[];self.worst={};self.count=0
        self.native=None;library=Path(__file__).with_name('vacuum_contact_scan.so')
        certified=library.with_suffix('.certified.json')
        if use_native and library.exists() and (use_native=='verify' or certified.exists()):
            self.library=ctypes.CDLL(str(library));self.native=self.library.vacuum_contact_scan
            self.native.argtypes=[ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,
                                  *([ctypes.c_void_p]*5),ctypes.c_int,*([ctypes.c_void_p]*5),ctypes.c_int64,ctypes.c_double]
            self.native.restype=None
            self.native_worst=np.zeros(8);self.native_frames=np.full(8,-1,np.int64);self.native_times=np.zeros(8);self.native_pairs=np.zeros((8,2),np.int64)
            self.native_fixed=(self.arm.ctypes.data,self.owners.ctypes.data,self.gripper.ctypes.data,self.fixture.ctypes.data)
            self.native_results=(self.native_worst.ctypes.data,self.native_frames.ctypes.data,self.native_times.ctypes.data,self.native_pairs.ctypes.data)

    def begin(self,phase,step):
        self.phase=phase;self.step=step;self.minimum=np.zeros(len(CATEGORIES));self.allowed=np.zeros((2,len(OBJECTS)),bool)
        for a,names in enumerate(expected(phase)):
            for n in names:self.allowed[a,OBJECTS.index(n)]=True
        if self.native:self.native_frame=(*self.native_fixed,self.allowed.ctypes.data,len(OBJECTS),self.minimum.ctypes.data,*self.native_results,self.step)

    def inspect(self,d):
        self.count+=1
        if self.native:
            geom=d.contact.geom;dist=d.contact.dist
            self.native(geom.ctypes.data,dist.ctypes.data,d.ncon,geom.strides[0],dist.strides[0],*self.native_frame,d.time)
            return
        pairs=d.contact.geom[:d.ncon]
        if not len(pairs):return
        x,y=pairs.T;dist=d.contact.dist[:d.ncon];ax,ay=self.arm[x],self.arm[y];ox,oy=self.owners[x],self.owners[y]
        xo=(ax>=0)&(oy>=0);yo=(ay>=0)&(ox>=0);intent=np.zeros(len(x),bool)
        intent[xo]=self.gripper[x[xo]]&self.allowed[ax[xo],oy[xo]]
        intent[yo]=self.gripper[y[yo]]&self.allowed[ay[yo],ox[yo]]
        armobj=(xo&~self.gripper[x])|(yo&~self.gripper[y])
        masks=(np.ones(len(x),bool),(ax>=0)&(ay>=0)&(ax!=ay),(ax>=0)&(ax==ay),
               ((ax>=0)&self.fixture[y])|((ay>=0)&self.fixture[x]),armobj,
               (xo|yo)&~armobj&~intent,intent,(ox>=0)&(oy>=0))
        for j,mask in enumerate(masks):
            if not mask.any():continue
            ids=np.flatnonzero(mask);k=ids[np.argmin(dist[ids])];v=float(dist[k]);self.minimum[j]=min(self.minimum[j],v)
            cat=CATEGORIES[j]
            if v<self.worst.get(cat,{}).get('minimum_m',0.):
                self.worst[cat]=dict(minimum_m=v,frame=self.step,time_s=float(d.time),phase=self.phase,
                                     geoms=[self.m.geom(g).name for g in pairs[k]])

    def end(self):
        if self.native:
            for j,cat in enumerate(CATEGORIES):
                if self.native_frames[j]==self.step:
                    self.worst[cat]=dict(minimum_m=float(self.native_worst[j]),frame=self.step,time_s=float(self.native_times[j]),phase=self.phase,
                                         geoms=[self.m.geom(int(g)).name for g in self.native_pairs[j]])
        self.rows.append(self.minimum.copy())

def features(m,states):
    d=mujoco.MjData(m);count=len(states);bids=[m.body(n).id for n in OBJECTS];owner=geom_owners(m)
    poses=np.empty((count,len(OBJECTS),7));rotations=np.empty((count,3,3,3));eef=np.empty((count,2,3))
    proprio=np.empty((count,32));bilateral=np.zeros((count,2,len(OBJECTS)),bool)
    joints=np.empty((count,3));fingers=np.empty((count,2,2));supports=np.zeros((count,2),bool)
    fid=np.full(m.ngeom,-1,int);qcols=[];fcols=[]
    for a in (0,1):
        qcols.append([m.joint(f'robot{a}_joint{i}').qposadr[0] for i in range(1,8)])
        fcols.append([m.joint(f'gripper{a}_right_finger_joint{i}').qposadr[0] for i in (1,2)])
        for f in (1,2):
            for suffix in ('collision','pad_collision'):fid[m.geom(f'gripper{a}_right_finger{f}_{suffix}').id]=2*a+f-1
    table=m.geom('table_collision').id;tongue=m.geom('mount_tongue_collision').id
    seats={m.geom(n+'_collision').id for n in ('lower_seat','lower_seat_roof')}
    for k,s in enumerate(states):
        restore(m,d,s);poses[k,:,:3]=d.xpos[bids];poses[k,:,3:]=d.xquat[bids];rotations[k]=d.xmat[bids[:3]].reshape(3,3,3)
        joints[k]=[d.joint(n+'_joint').qpos[0] for n in ('top','bottom','mount_clip')];touch=np.zeros((4,len(OBJECTS)),bool)
        for x,y in d.contact.geom[:d.ncon]:
            if fid[x]>=0 and owner[y]>=0:touch[fid[x],owner[y]]=True
            if fid[y]>=0 and owner[x]>=0:touch[fid[y],owner[x]]=True
            if (x==tongue and y in seats) or (y==tongue and x in seats):supports[k,0]=True
            if x==table or y==table:
                obj=owner[y] if x==table else owner[x]
                if obj==1 or obj==4:supports[k,1]=True
        for a in (0,1):
            site=d.site(f'gripper{a}_right_grip_site');eef[k,a]=site.xpos;q=np.empty(4);mujoco.mju_mat2Quat(q,site.xmat)
            fingers[k,a]=d.qpos[fcols[a]];proprio[k,a*16:(a+1)*16]=np.r_[d.qpos[qcols[a]],site.xpos,q[1:],q[0],fingers[k,a]]
            bilateral[k,a]=touch[a*2]&touch[a*2+1]
    return dict(object_poses=poses,rotations=rotations,eef=eef,proprio=proprio,bilateral=bilateral,joints=joints,
                finger_open=fingers,supports=supports)

def endpoint(f):
    p=f['object_poses'][-1,:,:3];r=f['rotations'][-1];j=f['joints'][-1]
    cp=r[0].T@(p[1]-p[0]);bp=(p[6:]-p[2])@r[2]
    angle=lambda a,b:float(np.arccos(np.clip((np.trace(a.T@b)-1)/2,-1,1)))
    me=float(np.linalg.norm(cp-[0,-.16,.046]));ma=angle(r[0],r[1])
    inside=(abs(bp[:,0])<.103)&(abs(bp[:,1])<.098)&(bp[:,2]>.007)&(bp[:,2]<.154)
    checks=dict(all_debris_collected=bool(inside.all()),top_closed=abs(j[0])<.06,
                bottom_closed=abs(j[1])<.06,mount_seated=me<.007 and ma<.08,mount_clip_closed=abs(j[2])<.06,
                hands_released=bool(np.min(abs(f['finger_open'][-1]))>.035))
    return dict(checks=checks,endpoint_pass=all(checks.values()),mount_position_error_m=me,mount_angle_error_rad=ma,
                collected_debris=int(inside.sum()))


def replay(m,z,audit=False):
    if 'physics_initial' not in z:return dict(pass_all=False,reason='full initial integration state missing'),None
    d=mujoco.MjData(m);mujoco.mj_setState(m,d,z['physics_initial'],int(z['physics_state_spec']))
    maximum=np.zeros(3);first=None;contacts=ContactAudit(m) if audit else None
    for k in range(len(z['actions'])+1):
        expected_state=z['states'][k] if k<len(z['actions']) else z['final_state'];err=abs(snapshot(d)-expected_state)
        delta=np.array([err[0],err[1:1+m.nq].max(),err[1+m.nq:].max(initial=0)]);maximum=np.maximum(maximum,delta)
        if delta[1]>1e-6 and first is None:first=k
        if k==len(z['actions']):break
        d.ctrl[:]=z['actions'][k]
        if contacts:
            contacts.begin(str(z['phases'][k]),k)
            if k==0:
                initial_check=mujoco.MjData(m);restore(m,initial_check,z['states'][0]);contacts.inspect(initial_check)
            for _ in range(50):mujoco.mj_step(m,d);contacts.inspect(d)
            contacts.end()
        else:mujoco.mj_step(m,d,nstep=50)
        if k%1000==0:print('REPLAY',k,'/',len(z['actions']),flush=True)
    warnings=[int(v.number) for v in d.warning]
    result=dict(pass_all=bool(maximum[0]<1e-8 and maximum[1]<1e-6 and maximum[2]<1e-4 and not any(warnings)),
                simulation_warning_counts=warnings,
                maximum_error_time_qpos_qvel_act=maximum.tolist(),first_position_error_frame=first,
                mode='continuous 1 ms dynamics from one full integration-state restore; no intermediate resets')
    return result,contacts

def validate(folder,run_replay=True):
    folder=Path(folder);m=mujoco.MjModel.from_xml_path(str(folder/'scene.xml'));z=dict(np.load(folder/'trajectory.npz'))
    ph=np.asarray(z['phases'],str);n=len(ph);f=features(m,np.vstack([z['states'],z['final_state']]));end=endpoint(f)
    start=lambda name:int(np.flatnonzero(ph==name)[0]) if np.any(ph==name) else -1
    mask=lambda *names:np.isin(ph,names)
    ratio=lambda select,value:float(np.mean(value[select])) if np.any(select) else 0.
    b=f['bilateral'][:n];pos=f['object_poses'][:,:,:3];r=f['rotations'];j=f['joints'];support=f['supports']
    release_cup=start('right_releases_mechanically_supported_cup_open')
    dump=start('left_releases_bottom_catch_over_bin_turn');close_bottom=start('left_closes_bottom_cover_turn')
    transfer=start('right_returns_cup_in_one_continuous_curve');insert=start('right_inserts_lower_tongue_into_channel');clip=start('right_closes_mount_retaining_clip_turn')
    cup_hold=(np.arange(n)>=start('right_grasps_dustcup_shell_close')+20)&(np.arange(n)<release_cup)
    dependencies=dict(
        physical_service_order=0<dump<close_bottom<transfer<insert<release_cup<clip,
        top_cover_stays_closed=bool(np.max(abs(j[:,0]))<.06),
        restored_covers_before_mount=bool(insert>=0 and np.max(abs(j[insert,:2]))<.06),
        lower_tongue_supported_before_right_release=bool(release_cup>=0 and support[max(0,release_cup-2):release_cup+1,0].any()),
        left_holds_motor_during_final_install=ratio(np.array([v.startswith(('right_returns_cup','right_approaches_mount','right_inserts_lower_tongue','right_settles_lower_tongue','right_releases_mechanically','right_raises_empty_hand','right_closes_mount_retaining')) for v in ph]),b[:,1,0])>.98,
        right_holds_cup_during_lid_work=ratio(mask('left_releases_bottom_catch_over_bin_turn','left_closes_bottom_cover_turn'),b[:,0,1])>.98,
        right_holds_cup_during_insertion=ratio(mask('right_inserts_lower_tongue_into_channel'),b[:,0,1])>.98,
        same_right_grasp_throughout_emptying_and_return=ratio(cup_hold,b[:,0,1])>.98,
    )
    roles=dict(left_never_grasps_mount_clip=not bool(b[:,1,5].any()),
               left_never_carries_cup=not bool(b[:,1,1].any()),right_never_grasps_motor_handle=not bool(b[:,0,0].any()))
    starts=np.r_[0,np.flatnonzero(ph[1:]!=ph[:-1])+1];sequence=ph[starts]
    roles['single_cup_grasp']=int(np.sum(sequence=='right_grasps_dustcup_shell_close'))==1
    roles['single_continuous_return']=int(np.sum(sequence=='right_returns_cup_in_one_continuous_curve'))==1
    roles['no_filter_model_or_handling']=mujoco.mj_name2id(m,mujoco.mjtObj.mjOBJ_BODY,'filter')<0 and not any('filter' in name for name in sequence)
    roles['single_final_insertion']=int(np.sum(sequence=='right_inserts_lower_tongue_into_channel'))==1
    roles['single_mount_clip_closure']=int(np.sum(sequence=='right_closes_mount_retaining_clip_turn'))==1
    roles['no_rejected_tilt_or_retry_phases']=not any(any(s in name for s in ('battery_edge','tilts_motor','second_clip','retry')) for name in sequence)
    grains=pos[:,6:];binlocal=np.einsum('ntj,njk->ntk',grains-pos[:,None,2],r[:,2]);cuplocal=np.einsum('ntj,njk->ntk',grains-pos[:,None,1],r[:,1])
    incup=(abs(cuplocal[:,:,0])<.041)&(abs(cuplocal[:,:,1])<.058)&(cuplocal[:,:,2]>-.004)&(cuplocal[:,:,2]<.15)
    overbin=(abs(binlocal[:,:,0])<.106)&(abs(binlocal[:,:,1])<.101)&(binlocal[:,:,2]>.005)
    spill=~(incup|overbin);low=grains[:,:,2]<.795
    finalpos=pos[-21:,:3];stability=float(np.max(np.linalg.norm(finalpos-finalpos[0],axis=2)))
    motor_tilt=np.degrees(np.arccos(np.clip(r[:,0,2,2],-1,1)))
    fixed=np.flatnonzero(mask('right_inserts_lower_tongue_into_channel'))
    mount_drift=float(np.max(np.linalg.norm(pos[fixed,0]-pos[fixed[0],0],axis=1))) if len(fixed) else 1.
    task=dict(end['checks'],whole_sequence_present='final_assembled_vacuum_and_collected_debris' in ph,
              no_debris_spill=not bool(spill.any() or low.any()),no_objects_dropped=bool(np.min(pos[:,:3,2])>.79),
              final_stable=stability<.003,motor_stays_supported=bool(np.max(motor_tilt)<10),
              motor_fixed_during_insertion=mount_drift<.003,no_hidden_attachments=m.neq==0,
              robot_actuators_only=all((m.actuator(i).name or '').startswith(('robot','gripper')) for i in range(m.nu)))
    rejected=not all(task.values()) or not all(dependencies.values()) or not all(roles.values())
    if 'contact_minima' in z and str(z.get('contact_version',''))==CONTACT_VERSION:
        rejected|=any(z['contact_minima'][:,i].min() < -LIMITS[cat] for i,cat in enumerate(CATEGORIES))
    rp,contact=replay(m,z,audit='contact_minima' not in z or str(z.get('contact_version',''))!=CONTACT_VERSION) if run_replay and not rejected else (dict(pass_all=False,status='NOT_RUN',reason='Already rejected by physical predicates' if rejected else 'Replay disabled'),None)
    if contact:
        z['contact_minima']=np.asarray(contact.rows);z['contact_version']=CONTACT_VERSION;np.savez_compressed(folder/'trajectory.npz',**z)
        (folder/'substep_contacts.json').write_text(json.dumps(dict(count=contact.count,worst=contact.worst),indent=2))
    detail=json.loads((folder/'substep_contacts.json').read_text()) if (folder/'substep_contacts.json').exists() else {}
    minima=np.asarray(z.get('contact_minima',np.full((n,len(CATEGORIES)),-np.inf)))
    cchecks={cat:bool(minima[:,i].min()>=-LIMITS[cat]) for i,cat in enumerate(CATEGORIES)}
    finite=all(np.isfinite(z[key]).all() for key in ('states','actions','final_state'))
    aligned=len(z['states'])==len(z['actions'])==len(ph) and np.allclose(np.diff(z['states'][:,0]),.05,atol=1e-8)
    failure=[f'{group}:{k}' for group,checks in [('task',task),('dependency',dependencies),('role',roles),('contact',cchecks)] for k,v in checks.items() if not v]
    if not finite:failure.append('finite')
    if not aligned:failure.append('alignment')
    if not rp['pass_all']:failure.append('continuous_replay')
    motion=np.linalg.norm(np.diff(f['eef'],axis=0),axis=2)>.0001
    report=dict(object_names=OBJECTS,support_columns=['mount_seat','cup_table'],pass_all=not failure,failed_checks=failure,full_qa=rp.get('status')!='NOT_RUN',task_success=all(task.values()),task_predicates=task,
                dependency_success=all(dependencies.values()),dependency_checks=dependencies,role_violations=sum(not v for v in roles.values()),role_checks=roles,
                shared_resource_conflicts=int(not cchecks['inter_arm']),contact_checks=cchecks,contact_tolerances_m=LIMITS,
                contact_minima_m=dict(zip(CATEGORIES,minima.min(axis=0).tolist())),contact_substeps=detail.get('count'),worst_contacts=detail.get('worst'),
                endpoint_observations=end,maximum_motor_tilt_deg=float(motor_tilt.max()),mount_motor_drift_m=mount_drift,
                final_motion_m=stability,spill_frames=int(spill.any(axis=1).sum()),actions_finite=finite,pre_action_alignment=bool(aligned),replay=rp,
                trajectory_hash=hashlib.sha256(z['actions'].tobytes()).hexdigest(),initial_state_hash=hashlib.sha256(z['states'][0].tobytes()).hexdigest(),
                coordination=dict(total_steps=n,both_arms_moving_steps=int(motion.all(1).sum()),both_idle_steps=int((~motion.any(1)).sum()),
                                  right_only_steps=int((motion[:,0]&~motion[:,1]).sum()),left_only_steps=int((motion[:,1]&~motion[:,0]).sum()),parallel_motion_ratio=float(motion.all(1).mean())),
                video_qa='separate full decode required',human_reviewed=False)
    (folder/'acceptance_qa.json').write_text(json.dumps(report,ensure_ascii=False,indent=2,default=lambda v:v.item())+'\n')
    np.savez_compressed(folder/'observations.npz',**{k:v for k,v in f.items() if k!='rotations'})
    print('VACUUM_QA',folder,report['pass_all'],failure,flush=True);return report

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args()
    if not validate(a.folder)['pass_all']:raise SystemExit(2)
