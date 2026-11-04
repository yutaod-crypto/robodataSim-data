"""Independent physical acceptance and continuous replay for the tea task.

This module is also copied into the portable delivery folder.
"""
import hashlib
import json
import mujoco
import numpy as np

OBJECTS = ('saucer0','cup0','saucer1','cup1','teapot','lid','tray','door','prop')
TEA = OBJECTS[:6]
CATEGORIES = ('all','inter_arm','self_collision','robot_fixture','unintended_object','grasp_contact','tea_door')
LIMITS = dict(all=.002, inter_arm=.0005, self_collision=.0005,
              robot_fixture=.0005, unintended_object=.0005, grasp_contact=.0015, tea_door=.0005)


def restore(m,d,s):
    d.time=s[0];d.qpos[:]=s[1:1+m.nq];d.qvel[:]=s[1+m.nq:1+m.nq+m.nv]
    if m.na:d.act[:]=s[1+m.nq+m.nv:]
    mujoco.mj_forward(m,d)


def snapshot(d):return np.r_[d.time,d.qpos,d.qvel,d.act]


def expected_objects(phase):
    allowed=[set(),set()]
    if 'saucer' in phase and 'cup' not in phase:allowed=[{'saucer0'},{'saucer1'}]
    elif 'cup' in phase:allowed=[{'cup0','saucer0'},{'cup1','saucer1'}]
    if 'teapot' in phase and 'lid' not in phase:allowed[1].add('teapot')
    if 'lid' in phase:allowed[0].update(('lid','teapot'))
    if 'door' in phase or 'prop' in phase:allowed[1].add('door')
    if 'prop' in phase:allowed[0].add('prop')
    if 'tray' in phase or phase.startswith('carry_'):
        allowed[0].add('tray');allowed[1].add('tray')
    return allowed


class ContactAudit:
    """Every physics substep, without modifying the live simulator."""
    def __init__(self,m):
        self.m=m;self.arm=np.full(m.ngeom,-1,int);self.gripper=np.zeros(m.ngeom,bool)
        self.object=np.full(m.ngeom,-1,int)
        self.fixture=np.zeros(m.ngeom,bool)
        for i in range(m.ngeom):
            name=m.geom(i).name or ''
            for a in (0,1):
                if name.startswith((f'robot{a}_',f'gripper{a}_')):self.arm[i]=a
            self.gripper[i]=name.startswith('gripper') or '_right_hand_' in name
            for j,n in enumerate(OBJECTS):
                if m.geom_bodyid[i]==m.body(n).id:self.object[i]=j
            self.fixture[i]=(name in ('table_collision','floor') or name.startswith('cabinet_') or name.startswith('prop_support_'))
        self.rows=[];self.worst={};self.count=0

    def begin(self,phase,step):
        self.phase=phase;self.step=step;self.minimum=np.zeros(len(CATEGORIES));self.allowed=np.zeros((2,len(OBJECTS)),bool)
        for a,names in enumerate(expected_objects(phase)):
            for n in names:self.allowed[a,OBJECTS.index(n)]=True

    def inspect(self,d):
        self.count+=1
        pairs=d.contact.geom[:d.ncon]
        if not len(pairs):return
        x,y=pairs.T;dist=d.contact.dist[:d.ncon];ax,ay=self.arm[x],self.arm[y]
        ox,oy=self.object[x],self.object[y]
        xo=(ax>=0)&(oy>=0);yo=(ay>=0)&(ox>=0)
        intended=np.zeros(len(x),bool)
        intended[xo]=self.gripper[x[xo]]&self.allowed[ax[xo],oy[xo]]
        intended[yo]=self.gripper[y[yo]]&self.allowed[ay[yo],ox[yo]]
        masks=[np.ones(len(x),bool),(ax>=0)&(ay>=0)&(ax!=ay),
               (ax>=0)&(ay==ax),((ax>=0)&self.fixture[y])|((ay>=0)&self.fixture[x]),
               (xo|yo)&~intended,intended,((ox==7)&(oy>=0)&(oy<6))|((oy==7)&(ox>=0)&(ox<6))]
        for k,mask in enumerate(masks):
            if not mask.any():continue
            indices=np.flatnonzero(mask);j=indices[np.argmin(dist[indices])];value=float(dist[j])
            self.minimum[k]=min(self.minimum[k],value)
            name=CATEGORIES[k]
            if value<self.worst.get(name,{}).get('minimum_m',0.):
                self.worst[name]={'minimum_m':value,'time_s':float(d.time-self.m.opt.timestep),
                    'frame':self.step,'phase':self.phase,'geoms':[self.m.geom(g).name for g in pairs[j]]}

    def end(self):self.rows.append(self.minimum.copy())


def features(m,states):
    d=mujoco.MjData(m);n=len(states)
    poses=np.empty((n,len(OBJECTS),7));eef=np.empty((n,2,3));proprio=np.empty((n,32))
    contact=np.zeros((n,2,len(OBJECTS)),bool);door_prop=np.zeros(n,bool);tray_shelf=np.zeros(n,bool)
    hand=np.empty((n,2,3));door_angle=np.empty(n);finger_open=np.empty((n,2,2))
    obj_geoms=[set(np.flatnonzero(m.geom_bodyid==m.body(o).id)) for o in OBJECTS]
    geom_object=np.full(m.ngeom,-1,int)
    for j,ids in enumerate(obj_geoms):geom_object[list(ids)]=j
    finger_ids=np.full(m.ngeom,-1,int)
    qs=[];fqs=[]
    for a in (0,1):
        qs.append([m.jnt_qposadr[m.joint(f'robot{a}_joint{k}').id] for k in range(1,8)])
        fqs.append([m.jnt_qposadr[m.joint(f'gripper{a}_right_finger_joint{k}').id] for k in (1,2)])
        for f in (1,2):
            for suffix in ('collision','pad_collision'):
                finger_ids[m.geom(f'gripper{a}_right_finger{f}_{suffix}').id]=a*2+f-1
    shelf=m.geom('cabinet_floor_collision').id
    for i,s in enumerate(states):
        restore(m,d,s)
        for j,o in enumerate(OBJECTS):poses[i,j]=np.r_[d.body(o).xpos,d.body(o).xquat]
        door_angle[i]=d.joint('door_hinge').qpos[0]
        touched=np.zeros((4,len(OBJECTS)),bool)
        for x,y in d.contact.geom[:d.ncon]:
            fx,fy=finger_ids[x],finger_ids[y];ox,oy=geom_object[x],geom_object[y]
            if fx>=0 and oy>=0:touched[fx,oy]=True
            if fy>=0 and ox>=0:touched[fy,ox]=True
            if {ox,oy}=={7,8}:door_prop[i]=True
            if (ox==6 and y==shelf) or (oy==6 and x==shelf):tray_shelf[i]=True
        for a in (0,1):
            site=d.site(f'gripper{a}_right_grip_site');eef[i,a]=site.xpos
            q=np.empty(4);mujoco.mju_mat2Quat(q,site.xmat)
            finger_open[i,a]=d.qpos[fqs[a]]
            proprio[i,a*16:(a+1)*16]=np.r_[d.qpos[qs[a]],site.xpos,q[1:],q[0],d.qpos[fqs[a]]]
            hand[i,a]=d.body(f'robot{a}_right_hand').xpos
            contact[i,a]=touched[a*2]&touched[a*2+1]
    return dict(object_poses=poses,eef=eef,hand_positions=hand,proprio=proprio,
                bilateral=contact,door_prop=door_prop,tray_shelf=tray_shelf,
                door_angle=door_angle,finger_open=finger_open)


def continuous_replay(m,z):
    d=mujoco.MjData(m);spec=int(z['physics_state_spec'])
    mujoco.mj_setState(m,d,z['physics_initial'],spec)
    errors=np.zeros(3);first=None
    for i in range(len(z['states'])+1):
        target=z['states'][i] if i<len(z['states']) else z['final_state'];delta=abs(snapshot(d)-target)
        current=np.array([delta[0],delta[1:1+m.nq].max(),delta[1+m.nq:].max(initial=0)])
        errors=np.maximum(errors,current)
        if current[1]>1e-6 and first is None:first=i
        if i<len(z['states']):d.ctrl[:]=z['actions'][i];mujoco.mj_step(m,d,nstep=50)
    return {'pass_all':bool(errors[0]<1e-8 and errors[1]<1e-6 and errors[2]<1e-4),
            'maximum_error_time_qpos_qvel_act':errors.tolist(),'first_position_error_frame':first,
            'mode':'continuous 1 ms integration; initial state restored once; no intermediate resets'}


def validate(m,z,notes,replay=True):
    n=len(z['states']);ph=np.asarray(z['phases'],str);f=features(m,np.vstack([z['states'],z['final_state']]))
    pose=f['object_poses'];xyz=pose[:,:,:3];q=pose[:,:,3:]
    tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,:,1]**2+q[:,:,2]**2),-1,1)))
    def start(name):
        a=np.flatnonzero(ph==name)
        return int(a[0]) if len(a) else -1
    def span(name):return np.flatnonzero(ph==name)
    def ratio(mask,values):return float(np.mean(values[mask])) if np.any(mask) else 0.
    final=xyz[-1];tray=final[6];stable=xyz[-21:]
    predicates={
        'complete_sequence':notes.get('failure') is None and start('finished_tea_service_in_closed_cabinet')>=0,
        'tray_in_cabinet':bool(np.linalg.norm(tray-[.47,0,.825])<.012 and tray[0]-.243>.207),
        'two_cups_on_two_saucers':all(np.linalg.norm(final[c,:2]-final[s,:2])<.010 and abs(final[c,2]-final[s,2]-.026)<.008 for s,c in ((0,1),(2,3))),
        'saucers_on_tray':all(np.linalg.norm(final[j]-tray-[.065,y,.012])<.015 for j,y in ((0,-.08),(2,.08))),
        'teapot_on_tray':bool(np.linalg.norm(final[4]-tray-[-.085,0,.012])<.015),
        'lid_on_teapot':bool(np.linalg.norm(final[5]-final[4]-[0,0,.094])<.008),
        'door_closed':bool(abs(f['door_angle'][-1])<np.deg2rad(2)),
        'prop_returned':bool(np.linalg.norm(final[8]-[-.42,-.46,.8005])<.015),
        'hands_released':bool(np.min(abs(f['finger_open'][-1]))>.038),
        'final_stable':bool(np.max(np.linalg.norm(stable-stable[0],axis=2))<.003),
        'tea_upright_throughout':bool(np.max(tilt[:,:6])<12),
        'tray_level_throughout':bool(np.max(tilt[:,6])<5),
        'no_objects_dropped':bool(np.min(xyz[:,:7,2])>.79 and np.min(xyz[:,8,2])>.79),
        'no_hidden_attachment':m.neq==0,
        'no_simulation_warning':not any(notes.get('warning_counts',[0])),
    }
    handoff=start('left_hands_over_support_to_prop_release');regrasp=start('left_returns_to_door_support_pose')
    load=start('tea_loaded_both_hands_free');lift=start('synchronous_lift_loaded_tray');release=start('release_stably_supported_tray')
    removal=start('right_removes_prop_lift');out=start('right_slides_prop_outside_door')
    b=f['bilateral'][:n]
    carry=np.isin(ph,['synchronous_lift_loaded_tray','carry_level_tray_into_cabinet','synchronous_lower_to_cabinet_shelf'])
    hold_prop=np.isin(ph,['right_picks_rigid_prop_lift','right_aligns_prop_outside_door','right_inserts_prop_below_raised_door','right_lowers_prop_onto_support'])
    reverse=np.isin(ph,['right_removes_prop_grasp','right_removes_prop_lift','right_slides_prop_outside_door'])
    dependencies={
        'load_before_lift':0<load<handoff<lift<release<regrasp<removal<out,
        'prop_contact_before_left_release':bool(handoff>0 and f['door_prop'][max(0,handoff-3):handoff+1].any()),
        'prop_support_while_both_hands_carry':bool(handoff>=0 and regrasp>handoff and np.mean(f['door_prop'][handoff+12:regrasp])>.99),
        'left_holds_door_during_prop_placement':ratio(hold_prop,b[:,1,7])>.98,
        'left_reholds_before_prop_removal':ratio(reverse,b[:,1,7])>.98,
        'both_hands_grasp_during_carry':ratio(carry,b[:,0,6]&b[:,1,6])>.98,
        'shelf_support_before_release':bool(release>=0 and f['tray_shelf'][max(0,release-3):release+2].any()),
        'wrists_outside_cabinet_at_delivery':bool(release>=0 and np.max(f['hand_positions'][release:release+16,:,0])<.22),
    }
    roles={'right_never_grasps_door':not bool(b[:,0,7].any()),'left_never_grasps_prop':not bool(b[:,1,8].any()),
           'correct_cup_and_saucer_ownership':not bool(b[:,0,[2,3]].any() or b[:,1,[0,1]].any()),
           'lid_by_right':not bool(b[:,1,5].any())}
    minima=np.asarray(z['contact_minima']);contact_check={k:bool(minima[:,i].min()>=-LIMITS[k]) for i,k in enumerate(CATEGORIES)}
    finite=all(np.isfinite(z[k]).all() for k in ('states','actions','final_state'))
    alignment=n==len(z['actions'])==len(ph)==len(minima) and np.allclose(np.diff(z['states'][:,0]),.05,atol=1e-8)
    motion=np.linalg.norm(np.diff(f['eef'],axis=0),axis=2)>.0001
    rp=continuous_replay(m,z) if replay else {'pass_all':False,'status':'NOT_RUN'}
    failed=[f'task:{k}' for k,v in predicates.items() if not v]+[f'dependency:{k}' for k,v in dependencies.items() if not v]+[f'role:{k}' for k,v in roles.items() if not v]+[f'contact:{k}' for k,v in contact_check.items() if not v]
    if not finite:failed.append('finite')
    if not alignment:failed.append('alignment')
    if not rp['pass_all']:failed.append('replay')
    report={'pass_all':not failed,'failed_checks':failed,'full_qa':True,'task_success':all(predicates.values()),
            'task_predicates':predicates,'dependency_success':all(dependencies.values()),'dependency_checks':dependencies,
            'role_violations':sum(not v for v in roles.values()),'role_checks':roles,
            'shared_resource_conflicts':int(not contact_check['inter_arm']),'physical_safety_pass':all(contact_check.values()),
            'contact_checks':contact_check,'contact_tolerances_m':LIMITS,'contact_minima_m':dict(zip(CATEGORIES,minima.min(axis=0).tolist())),
            'worst_contacts':notes.get('worst_contacts',{}),'physics_substeps_checked':notes.get('physics_substeps_checked'),
            'maximum_tilt_degrees':dict(zip(OBJECTS,tilt.max(axis=0).tolist())),
            'actions_finite':finite,'pre_action_alignment':bool(alignment),'replay':rp,
            'trajectory_hash':hashlib.sha256(np.ascontiguousarray(z['actions']).tobytes()).hexdigest(),
            'initial_state_hash':hashlib.sha256(z['states'][0].tobytes()).hexdigest(),
            'coordination':{'total_steps':n,'both_arms_moving_steps':int(motion.all(axis=1).sum()),'both_idle_steps':int((~motion.any(axis=1)).sum()),
                'robot0_only_steps':int((motion[:,0]&~motion[:,1]).sum()),'robot1_only_steps':int((motion[:,1]&~motion[:,0]).sum()),'parallel_motion_ratio':float(motion.all(axis=1).mean())},
            'scope':'rigid CAD and compliant MuJoCo contact; numerical tolerances declared in this validator; no policy performance claim'}
    return report,f
