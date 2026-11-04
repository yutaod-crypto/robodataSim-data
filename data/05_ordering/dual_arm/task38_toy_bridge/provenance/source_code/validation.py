"""Independent physical acceptance and continuous replay for the toy bridge task.

This module is also copied into the portable delivery folder.
"""
import hashlib
import json
import mujoco
import numpy as np

OBJECTS = ('pier0','pier1','deck','pin0','pin1','ramp0','ramp1','car')
CATEGORIES = ('all','inter_arm','self_collision','robot_fixture','unintended_object','grasp_contact','car_pin')
LIMITS = dict(all=.0025, inter_arm=.0005, self_collision=.0005,
              robot_fixture=.0005, unintended_object=.0005, grasp_contact=.0015, car_pin=.0005)


def restore(m,d,s):
    d.time=s[0];d.qpos[:]=s[1:1+m.nq];d.qvel[:]=s[1+m.nq:1+m.nq+m.nv]
    if m.na:d.act[:]=s[1+m.nq+m.nv:]
    mujoco.mj_forward(m,d)


def snapshot(d):return np.r_[d.time,d.qpos,d.qvel,d.act]


def expected_objects(phase):
    allowed=[set(),set()]
    if 'pier' in phase and 'deck' not in phase:
        allowed=[{'pier0'},{'pier1'}]
    if any(k in phase for k in ('bridge_handles','bridge_deck','bridge_onto','bridge_support','pinned_bridge')):
        allowed=[{'deck'},{'deck'}]
    if 'pin' in phase:
        allowed=[{'deck'},{'deck'}]
        for a in (0,1):
            if phase.startswith(f'arm{a}_'):allowed[a].add(f'pin{a}')
    if 'ramp' in phase:allowed=[{'ramp0'},{'ramp1'}]
    if 'car' in phase and 'carry' not in phase:
        allowed=[set(),set()]
        if phase.startswith('left_'):allowed[1].add('car')
        if phase.startswith('right_'):allowed[0].add('car')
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
            if m.body(int(m.geom_bodyid[i])).name.startswith('wheel'):self.object[i]=7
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
               (xo|yo)&~intended,intended,((ox==7)&np.isin(oy,[3,4]))|((oy==7)&np.isin(ox,[3,4]))]
        for k,mask in enumerate(masks):
            if not mask.any():continue
            indices=np.flatnonzero(mask);j=indices[np.argmin(dist[indices])];value=float(dist[j])
            self.minimum[k]=min(self.minimum[k],value)
            name=CATEGORIES[k]
            if value<self.worst.get(name,{}).get('minimum_m',0.):
                self.worst[name]={'minimum_m':value,'time_s':float(d.time-self.m.opt.timestep),
                    'frame':self.step,'phase':self.phase,'geoms':[self.m.geom(g).name for g in pairs[j]]}

    def end(self):self.rows.append(self.minimum.copy())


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


def features(m,states,actions=None):
    d=mujoco.MjData(m);n=len(states);poses=np.empty((n,len(OBJECTS),7))
    eef=np.empty((n,2,3));proprio=np.empty((n,32));finger_open=np.empty((n,2,2))
    bilateral=np.zeros((n,2,len(OBJECTS)),bool);contact=np.zeros((n,len(OBJECTS),len(OBJECTS)),bool)
    wheel_q=np.empty((n,4));wheel_contact=np.zeros(n,bool);wheel_load=np.zeros(n)
    classification=ContactAudit(m);objects=classification.object
    finger=np.full(m.ngeom,-1,int);qs=[];fqs=[]
    for a in (0,1):
        qs.append([int(m.joint(f'robot{a}_joint{k}').qposadr[0]) for k in range(1,8)])
        fqs.append([int(m.joint(f'gripper{a}_right_finger_joint{k}').qposadr[0]) for k in (1,2)])
        for f in (1,2):
            for suffix in ('collision','pad_collision'):finger[m.geom(f'gripper{a}_right_finger{f}_{suffix}').id]=a*2+f-1
    wqs=[int(m.joint(f'wheel_joint{x}{y}').qposadr[0]) for x in (0,1) for y in (0,1)]
    wheels=np.array([(m.geom(i).name or '').startswith('wheel') for i in range(m.ngeom)])
    road=np.isin(objects,[2,5,6]);road[m.geom('table_collision').id]=True
    for i,s in enumerate(states):
        if actions is not None:d.ctrl[:]=actions[min(i,len(actions)-1)]
        restore(m,d,s);touched=np.zeros((4,len(OBJECTS)),bool)
        for j,o in enumerate(OBJECTS):poses[i,j]=np.r_[d.body(o).xpos,d.body(o).xquat]
        for j,c in enumerate(d.contact):
            x,y=int(c.geom1),int(c.geom2);ox,oy=objects[x],objects[y];fx,fy=finger[x],finger[y]
            if fx>=0 and oy>=0:touched[fx,oy]=True
            if fy>=0 and ox>=0:touched[fy,ox]=True
            if ox>=0 and oy>=0:contact[i,ox,oy]=contact[i,oy,ox]=True
            if (wheels[x] and road[y]) or (wheels[y] and road[x]):
                f=np.zeros(6);mujoco.mj_contactForce(m,d,j,f);wheel_contact[i]=True
                wheel_load[i]+=max(0,float(f[0]))*abs(float(c.frame[2]))
        wheel_q[i]=d.qpos[wqs]
        for a in (0,1):
            site=d.site(f'gripper{a}_right_grip_site');eef[i,a]=site.xpos
            q=np.empty(4);mujoco.mju_mat2Quat(q,site.xmat);finger_open[i,a]=d.qpos[fqs[a]]
            proprio[i,a*16:(a+1)*16]=np.r_[d.qpos[qs[a]],site.xpos,q[1:],q[0],d.qpos[fqs[a]]]
            bilateral[i,a]=touched[2*a]&touched[2*a+1]
    return dict(object_poses=poses,eef=eef,proprio=proprio,finger_open=finger_open,bilateral=bilateral,
                object_contacts=contact,wheel_q=wheel_q,wheel_contact=wheel_contact,wheel_load=wheel_load)


def validate(m,z,notes,replay=True):
    n=len(z['states']);ph=np.asarray(z['phases'],str);f=features(m,np.vstack([z['states'],z['final_state']]),z['actions'])
    xyz=f['object_poses'][:,:,:3];q=f['object_poses'][:,:,3:]
    tilt=np.degrees(np.arccos(np.clip(1-2*(q[:,:,1]**2+q[:,:,2]**2),-1,1)))
    def start(name):
        ix=np.flatnonzero(ph==name);return int(ix[0]) if len(ix) else -1
    def span(name):return np.flatnonzero(ph==name)
    def ratio(ix,v):return float(v[ix].mean()) if len(ix) else 0.
    def pin_inserted(a,k):
        j=3+a;v=xyz[k,j]-xyz[k,a]
        return bool(np.linalg.norm(v[:2]-[.045,0])<.010 and abs(v[2]-.080)<.005 and tilt[k,j]<5)
    def pin_seated(a,k):
        # A freely fitting shaft is already inserted before the fingers open;
        # head contact is required after release, when it rests on the deck.
        return pin_inserted(a,k) and bool(f['object_contacts'][k,3+a,2])
    lift=start('synchronous_lift_bridge_deck');support=start('release_fully_pinned_bridge_release')
    car0=start('left_roll_car_up_ramp_onto_bridge');car1=start('right_roll_car_down_exit_ramp')
    handoff=start('left_hands_over_car_on_flat_bridge_release');receive=start('right_receive_car_on_bridge_grasp')
    left=span('left_roll_car_up_ramp_onto_bridge');right=span('right_roll_car_down_exit_ramp');b=f['bilateral'][:n]
    # Fixed tolerances are in metres/degrees, chosen for this rigid tabletop toy.
    bridge_shift=np.linalg.norm(xyz[car0:,2]-xyz[car0,2],axis=1) if car0>=0 else np.array([np.inf])
    ramp_shift=max(np.linalg.norm(xyz[car0:,j]-xyz[car0,j],axis=1).max() for j in (5,6)) if car0>=0 else np.inf
    final=xyz[-1]
    predicates={
        'complete_sequence':notes.get('failure') is None and start('finished_bridge_and_car_crossing')>0,
        'piers_in_position':all(np.linalg.norm(final[a]-[.20,(-1 if a==0 else 1)*.19,.8005])<.010 for a in (0,1)),
        'deck_on_both_piers':bool(np.linalg.norm(final[2]-[.20,0,.920])<.010 and all(f['object_contacts'][-1,2,a] for a in (0,1))),
        'both_pins_seated':all(pin_seated(a,-1) for a in (0,1)),
        'ramps_in_position':all(np.linalg.norm(final[5+a]-[.20,(-1 if a==0 else 1)*.415,.8005])<.010 for a in (0,1)),
        'car_at_exit':bool(np.linalg.norm(final[7]-[.168,-.61,.8005])<.015 and tilt[-1,7]<3 and f['wheel_contact'][-1]),
        'car_crosses_in_order':bool(len(left) and len(right) and xyz[left[0],7,1]>.58 and abs(xyz[left[-1],7,1])<.02 and abs(xyz[right[0],7,1])<.025 and xyz[right[-1],7,1]<-.58),
        'car_guided_near_lane':bool(car0>=0 and np.max(abs(xyz[car0:,7,0]-.168))<.015),
        'bridge_stable_during_car':bool(bridge_shift.max()<.003 and np.max(tilt[car0:,2])<3),
        'ramps_stable_during_car':bool(ramp_shift<.005 and np.max(tilt[car0:,5:7])<3),
        'car_wheels_roll_on_both_legs':all(len(ix) and np.max(abs(f['wheel_q'][ix[-1]]-f['wheel_q'][ix[0]]))>2 and ratio(ix,f['wheel_contact'])>.10 for ix in (left,right)),
        'piers_upright':bool(np.max(tilt[:,:2])<5),
        'deck_level':bool(np.max(tilt[:,2])<5),
        'no_objects_dropped':bool(np.min(xyz[:,:,2])>.79),
        'hands_released':bool(np.min(abs(f['finger_open'][-1]))>.038),
        'final_stable':bool(np.max(np.linalg.norm(xyz[-21:]-xyz[-21],axis=2))<.003),
        'no_hidden_attachment':m.neq==0,
        'no_simulation_warning':not any(notes.get('warning_counts',[0])),
    }
    carry=np.flatnonzero(np.isin(ph,['synchronous_lift_bridge_deck','carry_level_bridge_deck_to_piers','lower_bridge_onto_both_piers']))
    insert=[span(f'arm{a}_insert_pin_while_other_holds') for a in (0,1)]
    releases=[start(f'arm{a}_release_seated_pin_release') for a in (0,1)]
    dependencies={
        'both_piers_before_deck':bool(lift>0 and all(np.linalg.norm(xyz[lift,a]-[.2,(-1 if a==0 else 1)*.19,.8005])<.010 for a in (0,1))),
        'both_hands_grasp_deck_during_lift':ratio(carry,b[:,0,2]&b[:,1,2])>.98,
        'left_supports_right_pin':ratio(insert[0],b[:,1,2])>.98,
        'right_supports_left_pin':ratio(insert[1],b[:,0,2])>.98,
        'pins_inserted_before_release':all(k>=0 and pin_inserted(a,k) for a,k in enumerate(releases)),
        'support_transfer_before_left_releases':bool(0<start('arm0_takes_over_bridge_support_grasp')<start('arm1_hands_bridge_support_to_other_arm_release') and b[start('arm1_hands_bridge_support_to_other_arm_release'),0,2]),
        'pinning_before_ramps_before_car':bool(0<releases[0]<releases[1]<support<start('fit_entry_and_exit_ramps_release')<car0<handoff<receive<car1),
        'car_rests_on_bridge_for_handoff':bool(handoff>0 and receive>handoff and abs(xyz[receive,7,1])<.025 and f['object_contacts'][receive,7,2]),
        'left_clears_before_right_receive':bool(start('left_clears_car_handoff')<receive and not b[receive,1,7]),
        'car_grasp_during_guidance':all(ratio(ix,b[:,a,7])>.98 for a,ix in ((1,left),(0,right))),
    }
    roles={
        'own_piers':not bool(b[:,0,1].any() or b[:,1,0].any()),
        'own_pins':not bool(b[:,0,4].any() or b[:,1,3].any()),
        'own_ramps':not bool(b[:,0,6].any() or b[:,1,5].any()),
        'left_entry_right_exit':not bool(b[left,0,7].any() or b[right,1,7].any()),
        'car_handoff_exclusive':not bool((b[:,0,7]&b[:,1,7]).any()),
    }
    minima=np.asarray(z['contact_minima']);contact_check={k:bool(minima[:,i].min()>=-LIMITS[k]) for i,k in enumerate(CATEGORIES)}
    finite=all(np.isfinite(z[k]).all() for k in ('states','actions','final_state'))
    alignment=n==len(z['actions'])==len(ph)==len(minima) and np.allclose(np.diff(z['states'][:,0]),.05,atol=1e-8)
    rp=continuous_replay(m,z) if replay else {'pass_all':False,'status':'NOT_RUN'}
    failed=[f'{group}:{k}' for group,checks in [('task',predicates),('dependency',dependencies),('role',roles),('contact',contact_check)] for k,v in checks.items() if not v]
    if not finite:failed.append('finite')
    if not alignment:failed.append('alignment')
    if not rp['pass_all']:failed.append('replay')
    motion=np.linalg.norm(np.diff(f['eef'],axis=0),axis=2)>.0001
    report={'pass_all':not failed,'failed_checks':failed,'full_qa':True,'task_success':all(predicates.values()),'task_predicates':predicates,
        'dependency_success':all(dependencies.values()),'dependency_checks':dependencies,'role_violations':sum(not v for v in roles.values()),'role_checks':roles,
        'shared_resource_conflicts':int(not contact_check['inter_arm'])+int(not roles['car_handoff_exclusive']),
        'physical_safety_pass':all(contact_check.values()),'contact_checks':contact_check,'contact_tolerances_m':LIMITS,
        'contact_minima_m':dict(zip(CATEGORIES,minima.min(axis=0).tolist())),'worst_contacts':notes.get('worst_contacts',{}),
        'physics_substeps_checked':notes.get('physics_substeps_checked'),'maximum_tilt_degrees':dict(zip(OBJECTS,tilt.max(axis=0).tolist())),
        'car_guidance':{'deck_max_displacement_m':float(bridge_shift.max()),'ramp_max_displacement_m':float(ramp_shift),'wheel_contact_ratios':[ratio(ix,f['wheel_contact']) for ix in (left,right)],'maximum_sampled_wheel_load_N':float(f['wheel_load'][np.r_[left,right]].max(initial=0))},
        'actions_finite':finite,'pre_action_alignment':bool(alignment),'replay':rp,
        'trajectory_hash':hashlib.sha256(np.ascontiguousarray(z['actions']).tobytes()).hexdigest(),'initial_state_hash':hashlib.sha256(z['states'][0].tobytes()).hexdigest(),
        'coordination':{'total_steps':n,'both_arms_moving_steps':int(motion.all(axis=1).sum()),'both_idle_steps':int((~motion.any(axis=1)).sum()),'robot0_only_steps':int((motion[:,0]&~motion[:,1]).sum()),'robot1_only_steps':int((motion[:,1]&~motion[:,0]).sum()),'parallel_motion_ratio':float(motion.all(axis=1).mean())},
        'scope':'Rigid CAD with compliant MuJoCo contact. Gripper-guided car with passive wheels and intermittent road contact; not a free-push task or hardware/policy score.'}
    return report,f
