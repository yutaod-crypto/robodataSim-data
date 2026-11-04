"""Independent physical acceptance and continuous replay for the picture-frame task.

This module is also copied into the portable delivery folder.
"""
import hashlib
import json
import mujoco
import numpy as np

OBJECTS = ('frame','tab0','tab1','backplate','leg',*[f'{kind}{i}' for kind in ('old','new') for i in range(4)])
CATEGORIES = ('all','inter_arm','self_collision','robot_fixture','unintended_object','grasp_contact')
LIMITS = dict(all=.0025, inter_arm=.0005, self_collision=.0005,
              robot_fixture=.0005, unintended_object=.0005, grasp_contact=.0015)


def restore(m,d,s):
    d.time=s[0];d.qpos[:]=s[1:1+m.nq];d.qvel[:]=s[1+m.nq:1+m.nq+m.nv]
    if m.na:d.act[:]=s[1+m.nq+m.nv:]
    mujoco.mj_forward(m,d)


def snapshot(d):return np.r_[d.time,d.qpos,d.qvel,d.act]


def expected_objects(phase):
    allowed=[set(),set()]
    # Rigid frame support persists during tab operations and handoff.
    if any(x in phase for x in ('frame','tab','support','latch','unlock','lock','elbow')):
        allowed=[{'frame'},{'frame'}]
    for a in (0,1):
        if ('tab0' in phase and a==0) or ('tab1' in phase and a==1):allowed[a].add(f'tab{a}')
    if any(x in phase for x in ('backplate','board')):allowed=[{'backplate'},{'backplate'}]
    if 'tiles_row' in phase:
        row=0 if 'row0' in phase else 1
        kind='old' if 'old_tiles' in phase else 'new'
        allowed=[{f'{kind}{2*row}'},{f'{kind}{2*row+1}'}]
    if 'leg' in phase:allowed[0].add('leg');allowed[1].add('frame')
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
               (xo|yo)&~intended,intended]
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
    d=mujoco.MjData(m);n=len(states);poses=np.empty((n,len(OBJECTS),7));eef=np.empty((n,2,3));proprio=np.empty((n,32))
    fingers=np.empty((n,2,2));bilateral=np.zeros((n,2,len(OBJECTS)),bool);finger_contact=np.zeros_like(bilateral);contacts=np.zeros((n,len(OBJECTS),len(OBJECTS)),bool)
    table=np.zeros((n,len(OBJECTS)),bool);hinges=np.empty((n,3));relative=np.empty((n,len(OBJECTS),3));axes=np.empty((n,3,3));tile_bounds=np.empty((n,4,2,3))
    ids=ContactAudit(m).object;fg=np.full(m.ngeom,-1,int);qs=[];fqs=[]
    for a in (0,1):
        qs.append([int(m.joint(f'robot{a}_joint{k}').qposadr[0]) for k in range(1,8)])
        fqs.append([int(m.joint(f'gripper{a}_right_finger_joint{k}').qposadr[0]) for k in (1,2)])
        for k in (1,2):
            for suffix in ('collision','pad_collision'):fg[m.geom(f'gripper{a}_right_finger{k}_{suffix}').id]=2*a+k-1
    hqs=[int(m.joint(x+'_hinge').qposadr[0]) for x in ('tab0','tab1','leg')];tid=m.geom('table_collision').id
    for i,s in enumerate(states):
        restore(m,d,s);touch=np.zeros((4,len(OBJECTS)),bool);R=d.body('frame').xmat.reshape(3,3);axes[i]=R
        for j,name in enumerate(OBJECTS):
            poses[i,j]=np.r_[d.body(name).xpos,d.body(name).xquat];relative[i,j]=R.T@(d.body(name).xpos-d.body('frame').xpos)
        for j in range(4):
            extent=np.abs(R.T@d.body(f'new{j}').xmat.reshape(3,3))@np.array([.068,.079,.008])
            tile_bounds[i,j]=[relative[i,9+j]-extent,relative[i,9+j]+extent]
        for c in d.contact:
            x,y=c.geom1,c.geom2;ox,oy=ids[x],ids[y]
            if fg[x]>=0 and oy>=0:touch[fg[x],oy]=True
            if fg[y]>=0 and ox>=0:touch[fg[y],ox]=True
            if ox>=0 and oy>=0:contacts[i,ox,oy]=contacts[i,oy,ox]=True
            if x==tid and oy>=0:table[i,oy]=True
            if y==tid and ox>=0:table[i,ox]=True
        for a in (0,1):
            site=d.site(f'gripper{a}_right_grip_site');eef[i,a]=site.xpos;q=np.empty(4);mujoco.mju_mat2Quat(q,site.xmat)
            fingers[i,a]=d.qpos[fqs[a]];bilateral[i,a]=touch[2*a]&touch[2*a+1]
            finger_contact[i,a]=touch[2*a]|touch[2*a+1]
            proprio[i,a*16:(a+1)*16]=np.r_[d.qpos[qs[a]],site.xpos,q[1:],q[0],d.qpos[fqs[a]]]
        hinges[i]=d.qpos[hqs]
    return dict(object_poses=poses,eef=eef,proprio=proprio,finger_open=fingers,bilateral=bilateral,finger_contact=finger_contact,object_contacts=contacts,table_contact=table,hinges=hinges,frame_axes=axes,frame_relative_positions=relative,tile_bounds=tile_bounds)


def validate(m,z,notes,replay=True):
    n=len(z['states']);ph=np.asarray(z['phases'],str);f=features(m,np.vstack([z['states'],z['final_state']]))
    b=f['bilateral'];h=f['hinges'];p=f['object_poses'][:,:,:3];rel=f['frame_relative_positions']
    def start(label):
        ix=np.flatnonzero(ph==label);return int(ix[0]) if len(ix) else -1
    def span(label):return np.flatnonzero(ph==label)
    def ratio(ix,mask):return float(mask[ix].mean()) if len(ix) else 0.
    lift=start('synchronous_lift_backplate');raise_frame=start('both_lift_locked_frame');release=start('frame_supported_release_both_hands')
    def tiles_seated(k):
        # Entire rigid wooden tile inside its assigned cavity, not just centre
        # proximity. Rear ribs bound x; the frame and centre rib bound y.
        for i in range(4):
            lo=np.array([-.148 if i<2 else .006,-.194 if i%2==0 else .013,.010])
            hi=np.array([-.006 if i<2 else .148,-.013 if i%2==0 else .194,.080])
            bounds=f['tile_bounds'][k,i]
            if not (np.all(bounds[0]>=lo-.001) and np.all(bounds[1]<=hi+.001)):return False
        return True
    def board_seated(k):return bool(np.max(abs(rel[k,3,:2]))<.013 and .060<rel[k,3,2]<.092)
    final_shift=float(np.linalg.norm(p[-41:]-p[-41],axis=2).max())
    task={
        'complete_sequence':notes.get('failure') is None and start('finished_wooden_picture_display')>0,
        'four_new_tiles_in_assigned_slots':tiles_seated(-1),
        'four_old_tiles_in_storage':all(np.linalg.norm(p[-1,5+i]-[.12+(i//2)*.15,(-1 if i%2==0 else 1)*.4,.808])<.018 for i in range(4)),
        'backplate_seated':board_seated(-1),
        # Each 84 mm turn button still overlaps the backplate edge within 40 deg.
        'tabs_retain_backplate':bool(np.max(abs(h[-1,:2]))<np.deg2rad(40)),
        'frame_stands_upright':bool(abs(f['frame_axes'][-1,2,2])<.30 and abs(f['frame_axes'][-1,2,1])<.08),
        'passive_leg_deployed':bool(-.68<h[-1,2]<-.50),
        'frame_and_leg_on_table':bool(f['table_contact'][-1,0] and f['table_contact'][-1,4]),
        'hands_released_and_clear':bool(np.min(abs(f['finger_open'][-1]))>.038 and not b[-1].any()),
        'no_objects_dropped':bool(np.min(p[:,:,2])>.79),
        'final_stability_2s':final_shift<.003,
        'no_hidden_attachment':m.neq==0,
        'no_simulation_warning':not any(notes.get('warning_counts',[0])),
    }
    dep={'both_tabs_open_before_backplate_lift':bool(lift>0 and np.min(abs(h[lift,:2]))>1.1),
         'new_tiles_before_backplate_closure':tiles_seated(start('both_lower_backplate_into_frame')),
         'backplate_and_both_tabs_closed_before_frame_lift':bool(raise_frame>0 and board_seated(raise_frame) and np.max(abs(h[raise_frame,:2]))<.2),
         'leg_deployed_before_release':bool(release>0 and h[release,2]<-.45 and f['table_contact'][release,0])}
    coordination={}
    for label,a,tab in [('right_unlock_tab0_left_stabilizes_rotate',0,1),('left_unlock_tab1_right_stabilizes_rotate',1,2),('right_lock_tab0_rotate',0,1),('left_lock_tab1_rotate',1,2)]:
        ix=span(label);coordination[label]={'operator_contact_ratio':ratio(ix,b[:,a,tab]),'support_contact_ratio':ratio(ix,b[:,1-a,0])}
        dep[label]=len(ix)>0 and coordination[label]['operator_contact_ratio']>.98 and coordination[label]['support_contact_ratio']>.98
    for label,obj in [('synchronous_lift_backplate',3),('carry_backplate_to_rear',3),('synchronous_lower_backplate',3),('lift_backplate_for_closure',3),('align_backplate_over_new_tiles',3),('both_lower_backplate_into_frame',3),('both_lift_locked_frame',0),('synchronous_rotate_frame_upright',0),('synchronous_lower_frame_onto_feet',0)]:
        r=ratio(span(label),b[:,0,obj]&b[:,1,obj]);coordination[label]=r;dep[label]=r>.98
    # A turning passive hinge can slide along one jaw. Require continuous
    # physical finger contact and bilateral support on the held frame.
    dep['left_supports_leg_deployment']=ratio(span('left_supports_frame_right_unfolds_leg'),b[:,1,0]&f['finger_contact'][:,0,4])>.98
    coordination['support_leg']={'left_frame_bilateral_contact_ratio':ratio(span('left_supports_frame_right_unfolds_leg'),b[:,1,0]),'right_leg_finger_contact_ratio':ratio(span('left_supports_frame_right_unfolds_leg'),f['finger_contact'][:,0,4])}
    for label in ('left_hands_support_to_right_for_unlock_release','left_hands_support_to_right_release'):
        k=start(label);dep[label]=bool(k>0 and b[k,0,0])
    expected=notes.get('approved_phase_sequence',[]);actual=ph[np.r_[True,ph[1:]!=ph[:-1]]].tolist()
    dep['approved_action_logic_unchanged']=bool(expected and actual==expected)
    roles={'right_tab0_left_tab1':not bool(b[:,1,1].any() or b[:,0,2].any()),
           'own_tile_partitions':not bool(b[:,0,[6,8,10,12]].any() or b[:,1,[5,7,9,11]].any()),
           'right_operates_leg':not bool(b[:,1,4].any())}
    minima=np.asarray(z['contact_minima']);cc={k:bool(minima[:,i].min()>=-LIMITS[k]) for i,k in enumerate(CATEGORIES)}
    finite=all(np.isfinite(z[k]).all() for k in ('states','actions','final_state'))
    aligned=n==len(z['actions'])==len(ph)==len(minima) and np.allclose(np.diff(z['states'][:,0]),.05,atol=1e-8)
    rp=continuous_replay(m,z) if replay else {'pass_all':False,'status':'NOT_RUN'}
    failed=[f'{g}:{k}' for g,v in [('task',task),('dependency',dep),('role',roles),('contact',cc)] for k,ok in v.items() if not ok]
    if not finite:failed.append('finite')
    if not aligned:failed.append('alignment')
    if not rp['pass_all']:failed.append('replay')
    motion=np.linalg.norm(np.diff(f['eef'],axis=0),axis=2)>.0001
    report=dict(pass_all=not failed,failed_checks=failed,full_qa=True,task_success=all(task.values()),task_predicates=task,dependency_success=all(dep.values()),dependency_checks=dep,role_checks=roles,role_violations=sum(not x for x in roles.values()),shared_resource_conflicts=int(not cc['inter_arm'])+sum(not x for x in roles.values()),physical_safety_pass=all(cc.values()),contact_checks=cc,contact_tolerances_m=LIMITS,contact_minima_m=dict(zip(CATEGORIES,minima.min(axis=0).tolist())),worst_contacts=notes.get('worst_contacts',{}),physics_substeps_checked=notes.get('physics_substeps_checked'),actions_finite=finite,pre_action_alignment=bool(aligned),replay=rp,trajectory_hash=hashlib.sha256(z['actions'].tobytes()).hexdigest(),initial_state_hash=hashlib.sha256(z['states'][0].tobytes()).hexdigest(),coordination=coordination,final_stability_max_displacement_m=final_shift,final_hinges_deg=np.degrees(h[-1]).tolist(),final_relative_positions=rel[-1].tolist(),coordination_counts=dict(total_steps=n,both_arms_moving_steps=int(motion.all(axis=1).sum()),both_idle_steps=int((~motion.any(axis=1)).sum()),robot0_only_steps=int((motion[:,0]&~motion[:,1]).sum()),robot1_only_steps=int((motion[:,1]&~motion[:,0]).sum()),parallel_motion_ratio=float(motion.all(axis=1).mean())),scope='Rigid CAD and compliant contact with physical gripper friction and passive hinges. No hardware/policy success claim.')
    return report,f
