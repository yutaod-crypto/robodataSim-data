"""Independent continuous action/process replay and formal task audits.

This validates the declared rigid-body + conservative cleaning approximation,
not an unimplemented deformable cloth or Navier-Stokes fluid model.
"""
import json,hashlib
import numpy as np
import mujoco

ROLES={'cup':0,'dish':1,'brush':0,'dustpan':1,'sponge':0,'water_jug':1}
SPOUT=np.array([-.075,0,.092])


def restore(model,data,state):
    data.time=state[0];data.qpos[:]=state[1:1+model.nq];data.qvel[:]=state[1+model.nq:1+model.nq+model.nv]
    if model.na:data.act[:]=state[1+model.nq+model.nv:]
    mujoco.mj_forward(model,data)


def validate(model,z,notes,process_class):
    data=mujoco.MjData(model);p=process_class(notes.get('initial_condition'))
    if 'initial_integration' in z:
        mujoco.mj_setState(model,data,z['initial_integration'],mujoco.mjtState(int(z['integration_spec'])))
    else:restore(model,data,z['states'][0])
    body={n:model.body(n).id for n in (*ROLES,'crumb0','crumb1','crumb2')}
    pos=lambda n:data.xpos[body[n]].copy()
    rot=lambda n:data.xmat[body[n]].reshape(3,3).copy()
    # Recompute derived kinematics once without changing the integrator state.
    mujoco.mj_forward(model,data)
    previous=pos('sponge');pad=model.geom('sponge_pad_collision').id;table=model.geom('table_collision').id
    plate_body=model.body('drain_plate').id;plate=set(np.flatnonzero(model.geom_bodyid==plate_body))
    compression_q=int(model.jnt_qposadr[model.joint('drain_compression').id])
    owner=np.full(model.ngeom,-1,int)
    for g in range(model.ngeom):
        b=int(model.geom_bodyid[g])
        while b:
            n=model.body(b).name or ''
            if n.startswith(('robot0_','gripper0_')):owner[g]=0;break
            if n.startswith(('robot1_','gripper1_')):owner[g]=1;break
            b=int(model.body_parentid[b])
    deepest=0.;deepest_pair=None;interarm=0;bad_samples=[];min_crumb_z=10.
    peak_state=0.;peak_surface=0.;peak_resources=0.;basin_conflicts=0;spill_conflicts=0
    held=z.get('held_tools',np.full((len(z['actions']),2),'',dtype='U1'))
    role_violations=sum(n in ROLES and ROLES[n]!=arm for row in held for arm,n in enumerate(row))
    left_hand=model.body('robot1_right_hand').id;right_hand=model.body('robot0_right_hand').id
    for i,action in enumerate(z['actions']):
        data.ctrl[:]=action;table_contact=False;plate_contact=False
        for sub in range(50):
            mujoco.mj_step(model,data)
            contacts=data.contact[:data.ncon]
            pairs=np.array(contacts.geom,copy=True);dist=np.array(contacts.dist,copy=True)
            if len(dist):
                index=int(np.argmin(dist))
                if dist[index]<deepest:
                    deepest=float(dist[index]);deepest_pair=[model.geom(int(g)).name for g in pairs[index]]
                cross=(owner[pairs[:,0]]>=0)&(owner[pairs[:,1]]>=0)&(owner[pairs[:,0]]!=owner[pairs[:,1]])&(dist<-.0002)
                interarm+=int(np.count_nonzero(cross))
                if cross.any() and len(bad_samples)<8:bad_samples.append(dict(step=i,kind='interarm_contact',pairs=pairs[cross].tolist()))
            if sub%10==9:
                for a,b in pairs:
                    if a==pad:table_contact|=b==table;plate_contact|=b in plate
                    elif b==pad:table_contact|=a==table;plate_contact|=a in plate
        p.advance();sponge=pos('sponge');R=rot('sponge')
        if table_contact and R[2,2]>.97:p.contact('sponge',sponge,R,np.linalg.norm((sponge-previous)[:2])>.00015)
        previous=sponge.copy()
        if plate_contact:p.squeeze(max(0.,-float(data.qpos[compression_q])))
        R=rot('water_jug');spout=pos('water_jug')+R@SPOUT
        if R[2,2]<.70 and R[2,0]>.50 and spout[2]>.88:
            in_basin=abs(spout[0])<.085 and abs(spout[1])<.074
            on_pad=in_basin and abs(spout[0]-sponge[0])<.043 and abs(spout[1]-sponge[1])<.030 and .02<spout[2]-sponge[2]<.45 and sponge[2]<.95
            hit=np.array([spout[0],spout[1],sponge[2]+.015 if on_pad else .811+p.basin_water*1e-6/(.174*.152) if in_basin else .801])
            p.supply(.13,spout,hit,on_pad,in_basin)
            hand=data.xpos[right_hand]
            if in_basin and abs(hand[0])<.10 and abs(hand[1])<.09 and hand[2]<1.12:basin_conflicts+=1
            if not in_basin and np.linalg.norm(sponge[:2]-hit[:2])<.055 and sponge[2]<.94:spill_conflicts+=1
        expected=z['states'][i+1] if i+1<len(z['states']) else z['final_state']
        state=np.r_[data.time,data.qpos,data.qvel,data.act]
        peak_state=max(peak_state,float(np.max(np.abs(state-expected))))
        expected_surface=z['surfaces'][i+1] if i+1<len(z['surfaces']) else z['final_surface']
        expected_tools=z['tool_states'][i+1] if i+1<len(z['tool_states']) else z['final_tools']
        surface,tools=p.snapshot()
        peak_surface=max(peak_surface,float(np.max(abs(surface-expected_surface))),float(np.max(abs(tools-expected_tools))))
        if i+1<len(z['resources']):peak_resources=max(peak_resources,float(np.max(abs(p.resources()-z['resources'][i+1]))))
        min_crumb_z=min(min_crumb_z,*(pos(n)[2] for n in ('crumb0','crumb1','crumb2')))
        if i%1000==0:print('REPLAY',i,'state_error',peak_state,'depth_mm',-deepest*1000,flush=True)
    report=p.report();pan=pos('dustpan');Rp=rot('dustpan')
    crumbs=[n for n in ('crumb0','crumb1','crumb2') if np.all(abs((Rp.T@(pos(n)-pan))[:2])<[.075,.065]) and -.003<(Rp.T@(pos(n)-pan))[2]<.035]
    stable={}
    for n in ('cup','dish','sponge','water_jug','dustpan','brush'):
        j=model.joint(n+'_joint').id;v=int(model.jnt_dofadr[j]);stable[n]=float(np.linalg.norm(data.qvel[v:v+6]))
    events=notes['branch_events'];order=[(e['branch'],e['region']) for e in events]
    d_step=next((e['step'] for e in events if e['branch']=='D'),len(z['actions']))
    after_d=z['resources'][d_step:,0]
    final_storage=(abs(pos('cup')[0]-.38)<.045 and abs(pos('dish')[0]-.38)<.055 and
                   np.linalg.norm(pos('sponge')[:2]-[.29,-.42])<.045 and np.linalg.norm(pos('water_jug')[:2]-[.17,0])<.045 and
                   np.linalg.norm(pos('dustpan')[:2]-[.36,.43])<.045)
    qsteps=[]
    for a in (0,1):
        qs=[int(model.jnt_qposadr[model.joint(f'robot{a}_joint{k}').id]) for k in range(1,8)]
        qsteps.append(np.linalg.norm(np.diff(z['states'][:,1+np.array(qs)],axis=0),axis=1)>.002)
    both=qsteps[0]&qsteps[1];checks={
        'task_success':all(report[n]['clean'] for n in ('first','second')) and len(crumbs)==3 and final_storage,
        'dependency_success':order==[('A','first'),('B','first'),('E','first'),('C','second'),('D','second'),('E','second')] and
            len(after_d)>0 and np.ptp(after_d)<1e-5 and report['table_water_supplied_ml'][0]<1e-6,
        'role_success':role_violations==0 and all(g['arm']==ROLES[g['object']] and g['bilateral'] for g in notes['grasps']),
        'shared_resource_success':interarm==0 and basin_conflicts==0 and spill_conflicts==0,
        'continuous_action_replay':peak_state<1e-6,
        'cleaning_process_replay':peak_surface<2e-4 and peak_resources<2e-4,
        'bounded_penetration':deepest>-.005,
        'stable_objects_and_no_lost_crumbs':max(stable.values())<.03 and min_crumb_z>.79 and rot('cup')[2,2]>.98 and rot('water_jug')[2,2]>.98,
        'finite_actions_states':bool(np.isfinite(z['actions']).all() and np.isfinite(z['states']).all()),
        'no_simulator_warnings':not np.any(data.warning.number),
        'mass_accounting':abs(report['soil_conservation_error_mg'])<1e-5 and abs(report['water_conservation_error_ml'])<1e-5,
        'no_spilled_water':report['spill_water_ml']<1e-6,
        'pre_action_alignment':len(z['actions'])==len(z['states'])==len(z['surfaces'])==len(z['proprio']) and np.allclose(z['states'][:,0],np.arange(len(z['states']))/20),
    }
    checks={k:bool(v) for k,v in checks.items()}
    return dict(pass_all=all(checks.values()),full_qa=True,checks=checks,role_violations=int(role_violations),
        interarm_contact_samples=interarm,basin_conflicts=basin_conflicts,wetting_wiping_conflicts=spill_conflicts,
        deepest_contact_m=deepest,deepest_pair=deepest_pair,bad_samples=bad_samples,max_state_error=peak_state,
        max_process_error=peak_surface,max_resource_error=peak_resources,crumbs_collected=crumbs,
        final_object_speeds=stable,final_surface=report,physics_audit_frequency_hz=1000,
        motion=dict(total_steps=len(z['actions']),both_arms_moving_steps=int(both.sum()),right_only_steps=int((qsteps[0]&~qsteps[1]).sum()),
            left_only_steps=int((~qsteps[0]&qsteps[1]).sum()),both_idle_steps=int((~qsteps[0]&~qsteps[1]).sum()),parallel_motion_ratio=float(both.mean())),
        trajectory_hash=hashlib.sha256(np.ascontiguousarray(z['actions']).tobytes()).hexdigest())
