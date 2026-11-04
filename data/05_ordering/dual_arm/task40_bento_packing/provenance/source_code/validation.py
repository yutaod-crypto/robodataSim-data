"""Bento task predicates, contact review and reproducible action replay.

Numerical tolerances concern compliant contact, not permission to intersect arms.
This file is self-contained for the portable package.
"""
import hashlib
import mujoco
import numpy as np

OBJECTS=('lower','divider','steamed_bun','inner_lid','upper','kiwi','strawberry','mandarin','cake','top_lid','utensils','bag')
PARTS=('cutlery_drawer','bag_flap')
CATEGORIES=('all','inter_arm','self_collision','robot_fixture','unintended_object','grasp_contact','bag_collar')
LIMITS=dict(all=.004,inter_arm=.0005,self_collision=.0005,robot_fixture=.0005,unintended_object=.0005,grasp_contact=.003,bag_collar=.004)

def restore(m,d,s):
    d.time=s[0];d.qpos[:]=s[1:1+m.nq];d.qvel[:]=s[1+m.nq:1+m.nq+m.nv]
    if m.na:d.act[:]=s[1+m.nq+m.nv:]
    mujoco.mj_forward(m,d)

def snapshot(d):return np.r_[d.time,d.qpos,d.qvel,d.act]

def geom_maps(m):
    owner=np.full(m.ngeom,-1,int)
    for g in range(m.ngeom):
        b=int(m.geom_bodyid[g])
        while b:
            name=m.body(b).name
            if name in OBJECTS:owner[g]=OBJECTS.index(name);break
            b=int(m.body_parentid[b])
    return owner

class ContactAudit:
    def __init__(self,m):
        self.m=m;self.owner=geom_maps(m);self.arm=np.full(m.ngeom,-1,int);self.gripper=np.zeros(m.ngeom,bool);self.fixture=np.zeros(m.ngeom,bool);self.collar=np.zeros(m.ngeom,bool)
        for g in range(m.ngeom):
            name=m.geom(g).name or ''
            for a in (0,1):
                if name.startswith((f'robot{a}_',f'gripper{a}_')):self.arm[g]=a
            self.gripper[g]=name.startswith('gripper')
            self.fixture[g]=name in ('table_collision','floor')
            self.collar[g]=name.startswith('bag_collar')
        self.rows=[];self.worst={};self.count=0
    def begin(self,phase,step,grips=None):
        self.phase=phase;self.step=step;self.minimum=np.zeros(len(CATEGORIES))
        self.allowed=np.zeros((2,len(OBJECTS)),bool)
        for a in (0,1):
            # Choreography ownership is separately checked from actual finger contacts.
            names=({'steamed_bun','cake','mandarin','utensils','lower','upper','bag'} if a==0 else {'inner_lid','divider','kiwi','strawberry','top_lid','lower','upper','bag'})
            for n in names:
                if n in phase or (n=='bag' and ('drawer' in phase or 'cutlery' in phase)):self.allowed[a,OBJECTS.index(n)]=True
            # A parallel branch can finish its lift and keep holding the food
            # while its label becomes "hold". Preserve the commanded grasp.
            if grips is not None and isinstance(grips[a],str) and grips[a] in OBJECTS:
                self.allowed[a,OBJECTS.index(grips[a])]=True
    def inspect(self,d):
        self.count+=1;pairs=d.contact.geom[:d.ncon]
        if not len(pairs):return
        x,y=pairs.T;dist=d.contact.dist[:d.ncon];ax,ay=self.arm[x],self.arm[y];ox,oy=self.owner[x],self.owner[y]
        xo=(ax>=0)&(oy>=0);yo=(ay>=0)&(ox>=0);intended=np.zeros(len(x),bool)
        intended[xo]=self.gripper[x[xo]]&self.allowed[ax[xo],oy[xo]]
        intended[yo]=self.gripper[y[yo]]&self.allowed[ay[yo],ox[yo]]
        collar=((ax>=0)&self.collar[y])|((ay>=0)&self.collar[x])
        masks=[np.ones(len(x),bool),(ax>=0)&(ay>=0)&(ax!=ay),(ax>=0)&(ay==ax),((ax>=0)&self.fixture[y])|((ay>=0)&self.fixture[x]),(xo|yo)&~intended&~collar,intended,collar]
        for k,mask in enumerate(masks):
            if not mask.any():continue
            indices=np.flatnonzero(mask);j=indices[np.argmin(dist[indices])];value=float(dist[j]);self.minimum[k]=min(self.minimum[k],value)
            name=CATEGORIES[k]
            if value<self.worst.get(name,{}).get('minimum_m',0):self.worst[name]=dict(minimum_m=value,time_s=float(d.time),frame=self.step,phase=self.phase,geoms=[self.m.geom(g).name for g in pairs[j]])
    def end(self):self.rows.append(self.minimum.copy())

def features(m,states):
    d=mujoco.MjData(m);n=len(states);owner=geom_maps(m)
    poses=np.empty((n,len(OBJECTS),7));eef=np.empty((n,2,3));proprio=np.empty((n,32));bilateral=np.zeros((n,2,len(OBJECTS)),bool);part_contact=np.zeros((n,2,2),bool)
    articulated=np.empty((n,2));support=np.zeros((n,4),bool);finger=np.full(m.ngeom,-1,int)
    qs=[];fqs=[]
    for a in (0,1):
        qs.append([int(m.joint(f'robot{a}_joint{k}').qposadr[0]) for k in range(1,8)])
        fqs.append([int(m.joint(f'gripper{a}_right_finger_joint{k}').qposadr[0]) for k in (1,2)])
        for k in (1,2):
            for s in ('collision','pad_collision'):finger[m.geom(f'gripper{a}_right_finger{k}_{s}').id]=2*a+k-1
    partgeom=[set(np.flatnonzero(m.geom_bodyid==m.body(p).id)) for p in PARTS]
    for i,s in enumerate(states):
        restore(m,d,s);touch=np.zeros((4,len(OBJECTS)),bool);pt=np.zeros((4,2),bool)
        for j,o in enumerate(OBJECTS):poses[i,j]=np.r_[d.body(o).xpos,d.body(o).xquat]
        articulated[i]=[d.joint('cutlery_drawer_slide').qpos[0],d.joint('bag_flap_hinge').qpos[0]]
        for x,y in d.contact.geom[:d.ncon]:
            fx,fy=finger[x],finger[y];ox,oy=owner[x],owner[y]
            if fx>=0 and oy>=0:touch[fx,oy]=True
            if fy>=0 and ox>=0:touch[fy,ox]=True
            for j,ids in enumerate(partgeom):
                if fx>=0 and y in ids:pt[fx,j]=True
                if fy>=0 and x in ids:pt[fy,j]=True
            for j,pair in enumerate(({'lower','inner_lid'},{'upper','inner_lid'},{'upper','top_lid'},{'lower','bag'})):
                if ox>=0 and oy>=0 and {OBJECTS[ox],OBJECTS[oy]}==pair:support[i,j]=True
        for a in (0,1):
            site=d.site(f'gripper{a}_right_grip_site');eef[i,a]=site.xpos;q=np.empty(4);mujoco.mju_mat2Quat(q,site.xmat)
            proprio[i,a*16:(a+1)*16]=np.r_[d.qpos[qs[a]],site.xpos,q[1:],q[0],d.qpos[fqs[a]]]
            bilateral[i,a]=touch[2*a]&touch[2*a+1];part_contact[i,a]=pt[2*a]&pt[2*a+1]
    return dict(object_poses=poses,eef=eef,proprio=proprio,bilateral=bilateral,part_bilateral=part_contact,articulated=articulated,support_contact=support)

def continuous_replay(m,z):
    d=mujoco.MjData(m);mujoco.mj_setState(m,d,z['physics_initial'],int(z['physics_state_spec']));errors=np.zeros(3);first=None
    for i in range(len(z['states'])+1):
        target=z['states'][i] if i<len(z['states']) else z['final_state'];delta=np.abs(snapshot(d)-target)
        e=np.array([delta[0],delta[1:1+m.nq].max(),delta[1+m.nq:].max(initial=0)]);errors=np.maximum(errors,e)
        if e[1]>1e-6 and first is None:first=i
        if i<len(z['states']):d.ctrl[:]=z['actions'][i];mujoco.mj_step(m,d,nstep=50)
    return dict(pass_all=bool(errors[0]<1e-8 and errors[1]<1e-6 and errors[2]<1e-4),maximum_error_time_qpos_qvel_act=errors.tolist(),first_position_error_frame=first,mode='continuous 1 ms integration, initial state restored once, no intermediate resets')

def validate(m,z,notes,replay=True):
    n=len(z['states']);ph=np.asarray(z['phases'],str);f=features(m,np.vstack([z['states'],z['final_state']]))
    xyz=f['object_poses'][:,:,:3];quat=f['object_poses'][:,:,3:];tilt=np.degrees(np.arccos(np.clip(1-2*(quat[:,:,1]**2+quat[:,:,2]**2),-1,1)))
    pos={o:xyz[-1,j] for j,o in enumerate(OBJECTS)}
    def idx(fragment):
        found=np.flatnonzero(np.char.find(ph,fragment)>=0);return int(found[0]) if len(found) else -1
    def end(fragment):
        found=np.flatnonzero(np.char.find(ph,fragment)>=0);return int(found[-1]) if len(found) else -1
    def local(o,parent):
        j=OBJECTS.index(parent);r=np.empty(9);mujoco.mju_quat2Mat(r,quat[-1,j]);return r.reshape(3,3).T@(pos[o]-pos[parent])
    def in_region(v,bounds):return bool(np.all(v>=np.array(bounds)[:,0]) and np.all(v<=np.array(bounds)[:,1]))
    task={
      'complete_sequence':notes['failure'] is None and idx('finished_complete_workflow')>=0,
      'lower_initially_in_assembly':bool(np.linalg.norm(xyz[0,0]-[-.24,0,.801])<1e-6),
      'no_initial_box_relocation':idx('position_lower_box')<0 and idx('both_lift_lower')>idx('close_outer_lid'),
      'bag_at_delivery':bool(np.linalg.norm(pos['bag']-[-.22,0,.801])<.015),
      'lower_inside_bag':in_region(local('lower','bag'),[[-.02,.02],[-.02,.02],[.004,.025]]),
      'bun_inside_lower':in_region(local('steamed_bun','lower'),[[-.075,.075],[-.05,.05],[.005,.02]]),
      'inner_lid_on_lower':bool(np.linalg.norm(local('inner_lid','lower')-[0,0,.058])<.010),
      'upper_on_lower':bool(np.linalg.norm(local('upper','lower')-[0,0,.104])<.012),
      'divider_installed':bool(np.linalg.norm(local('divider','upper')-[0,0,.008])<.012),
      'cake_in_cake_partition':in_region(local('cake','upper'),[[-.06,.07],[-.060,-.025],[.004,.022]]),
      'all_three_fruits_in_fruit_partition':all(in_region(local(o,'upper'),[[-.098,.098],[.030,.065],[.004,.024]]) for o in ('kiwi','strawberry','mandarin')),
      'top_lid_seated':bool(np.linalg.norm(local('top_lid','upper')-[0,0,.112])<.01),
      'utensils_inside_drawer':in_region(local('utensils','bag'),[[-.113,-.077],[-.325,-.283],[.020,.045]]),
      'drawer_closed':bool(abs(f['articulated'][-1,0])<.005),'bag_flap_closed':bool(abs(f['articulated'][-1,1])<.04),
      'hands_released':bool(np.min(np.abs(f['proprio'][-1,[14,15,30,31]]))>.038),
      'final_stable':bool(np.max(np.linalg.norm(xyz[-21:]-xyz[-21],axis=2))<.003),
      'no_object_below_table':bool(xyz[:,:,2].min()>.785),
      'containers_level':bool(tilt[:,[0,3,4,9,11]].max()<10),
      'no_hidden_attachment':m.neq==0,'no_simulation_warning':not any(notes['warning_counts'])}
    seq=[idx('place_steamed_bun_in_lower_layer_release'),idx('seal_lower_layer_release'),idx('stack_upper_layer_release'),idx('install_upper_divider_release'),idx('both_arms_pick_upper_food'),idx('cake_and_kiwi_in_parallel'),idx('place_mandarin_in_fruit_partition_release'),idx('close_outer_lid_release'),idx('lower_complete_bento_into_bag_release'),idx('drawer_handle_approach'),idx('both_lift_bag')]
    deps={'approved_stage_order':all(a>=0 and a<b for a,b in zip(seq,seq[1:])),'food_before_chopsticks':end('place_mandarin_in_fruit_partition')<idx('drawer_handle_approach'),'drawer_loaded_before_closing':end('load_cutlery_drawer')<idx('push_cutlery_drawer_closed')}
    b=f['bilateral'][:n];ratios={}
    for o,arms in [('steamed_bun',[0]),('inner_lid',[1]),('divider',[1]),('cake',[0]),('kiwi',[1]),('strawberry',[1]),('mandarin',[0]),('top_lid',[1]),('utensils',[0]),('upper',[0,1]),('lower',[0,1]),('bag',[0,1])]:
        mask=np.char.find(ph,('both_lift_' if len(arms)==2 else 'lift_')+o)>=0
        ratio=float(np.mean(np.all(b[mask][:,arms,OBJECTS.index(o)],axis=1))) if mask.any() else 0
        ratios[o]=ratio;deps['lift_contact_'+o]=ratio>.90
    roles={}
    for o,a in [('steamed_bun',0),('cake',0),('mandarin',0),('utensils',0),('inner_lid',1),('divider',1),('kiwi',1),('strawberry',1),('top_lid',1)]:roles['owner_'+o]=not bool(b[:,1-a,OBJECTS.index(o)].any())
    roles['drawer_by_right']=not bool(f['part_bilateral'][:,1,0].any());roles['bag_flap_by_left']=not bool(f['part_bilateral'][:,0,1].any())
    # Loaded contents must remain seated relative to the box during bag transport.
    loaded=idx('both_lift_bag');ref=xyz[loaded]-xyz[loaded,11]
    deps['contents_retained_during_delivery']=bool(loaded>=0 and np.max(np.linalg.norm((xyz[loaded:]-xyz[loaded:,11,None])-ref,axis=2))<.012)
    parallel=(np.char.find(ph,'cake_and_kiwi_in_parallel')>=0)
    motion=np.linalg.norm(np.diff(f['eef'],axis=0),axis=2)>.0001
    deps['both_arms_place_food_together']=bool(np.count_nonzero(motion[parallel].all(axis=1))>=20)
    # Verify contents remain within their assigned compartments after settling,
    # including both subsequent box carrying and final bag delivery.
    retention={}
    for o,parent,label,bounds in [
      ('steamed_bun','lower','place_steamed_bun_in_lower_layer_clear',[[-.075,.075],[-.05,.05],[.003,.025]]),
      ('cake','upper','place_cake_in_partition_clear',[[-.07,.075],[-.070,-.022],[.002,.030]]),
      ('kiwi','upper','place_kiwi_in_fruit_partition_clear',[[-.10,.10],[.028,.067],[.002,.032]]),
      ('strawberry','upper','place_strawberry_in_fruit_partition_clear',[[-.10,.10],[.028,.067],[.002,.032]]),
      ('mandarin','upper','place_mandarin_in_fruit_partition_clear',[[-.10,.10],[.028,.067],[.002,.032]])]:
        begin=end(label)+20;values=[];j=OBJECTS.index(parent);k=OBJECTS.index(o)
        for frame in range(max(0,begin),len(xyz)):
            r=np.empty(9);mujoco.mju_quat2Mat(r,quat[frame,j]);values.append(r.reshape(3,3).T@(xyz[frame,k]-xyz[frame,j]))
        values=np.asarray(values);limits=np.asarray(bounds)
        retention[o]=bool(begin>=20 and len(values) and np.all(values>=limits[:,0]) and np.all(values<=limits[:,1]))
        deps['retained_after_loading_'+o]=retention[o]
    for o,arms,label in [('steamed_bun',[0],'place_steamed_bun_in_lower_layer_release'),('inner_lid',[1],'seal_lower_layer_release'),('divider',[1],'install_upper_divider_release'),('cake',[0],'place_cake_in_partition_release'),('kiwi',[1],'place_kiwi_in_fruit_partition_release'),('strawberry',[1],'place_strawberry_in_fruit_partition_release'),('mandarin',[0],'place_mandarin_in_fruit_partition_release'),('top_lid',[1],'close_outer_lid_release'),('utensils',[0],'load_cutlery_drawer_release'),('upper',[0,1],'stack_upper_layer_release'),('lower',[0,1],'lower_complete_bento_into_bag_release'),('bag',[0,1],'deliver_closed_lunch_bag_release')]:
        begin=idx(('both_lift_' if len(arms)==2 else 'lift_')+o);stop=idx(label)
        ratio=float(np.mean(np.all(b[begin:stop][:,arms,OBJECTS.index(o)],axis=1))) if 0<=begin<stop else 0.
        ratios[o+'_transport']=ratio;deps['transport_contact_'+o]=ratio>.95
    minimum=np.asarray(z['contact_minima']);contacts={k:bool(minimum[:,i].min()>=-LIMITS[k]) for i,k in enumerate(CATEGORIES)}
    finite=all(np.isfinite(z[k]).all() for k in ('states','actions','final_state'));alignment=n==len(z['actions'])==len(ph)==len(minimum) and np.allclose(np.diff(z['states'][:,0]),.05,atol=1e-8)
    rp=continuous_replay(m,z) if replay else {'pass_all':False,'status':'NOT_RUN'}
    failed=[prefix+':'+k for prefix,group in [('task',task),('dependency',deps),('role',roles),('contact',contacts)] for k,v in group.items() if not v]
    if not finite:failed.append('finite')
    if not alignment:failed.append('alignment')
    if not rp['pass_all']:failed.append('replay')
    report=dict(pass_all=not failed,failed_checks=failed,full_qa=True,task_success=all(task.values()),task_predicates=task,dependency_success=all(deps.values()),dependency_checks=deps,role_violations=sum(not x for x in roles.values()),role_checks=roles,shared_resource_conflicts=int(not contacts['inter_arm']),physical_safety_pass=all(contacts.values()),contact_checks=contacts,contact_tolerances_m=LIMITS,contact_minima_m=dict(zip(CATEGORIES,minimum.min(axis=0).tolist())),worst_contacts=notes['worst_contacts'],physics_substeps_checked=notes['physics_substeps_checked'],maximum_tilt_degrees=dict(zip(OBJECTS,tilt.max(axis=0).tolist())),lift_contact_ratios=ratios,actions_finite=finite,pre_action_alignment=bool(alignment),replay=rp,trajectory_hash=hashlib.sha256(np.ascontiguousarray(z['actions']).tobytes()).hexdigest(),initial_state_hash=hashlib.sha256(z['states'][0].tobytes()).hexdigest(),coordination=dict(total_steps=n,both_arms_moving_steps=int(motion.all(axis=1).sum()),both_idle_steps=int((~motion.any(axis=1)).sum()),right_only_steps=int((motion[:,0]&~motion[:,1]).sum()),left_only_steps=int((motion[:,1]&~motion[:,0]).sum()),parallel_motion_ratio=float(motion.all(axis=1).mean())),scope='Synthetic rigid food and containers with passive articulated bag and drawer; scripted controller, not learned-policy evaluation')
    return report,f
