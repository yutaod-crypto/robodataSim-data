"""Portable validation of contact-driven lamp episodes and controller replay."""
import hashlib
import json
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation


def restore(m,d,s):
    d.time=s[0];d.qpos[:]=s[1:1+m.nq];d.qvel[:]=s[1+m.nq:1+m.nq+m.nv]
    if m.na:d.act[:]=s[1+m.nq+m.nv:]
    mujoco.mj_forward(m,d)


def snapshot(m,d):return np.r_[d.time,d.qpos,d.qvel,d.act]


def advance(m,d,control,probe):
    """Position servos plus explicitly commanded Cartesian force-test mode."""
    d.ctrl[:]=control;d.qfrc_applied[:]=0
    steps=round(.05/m.opt.timestep)
    if not probe[0]:
        mujoco.mj_step(m,d,nstep=steps);return
    a=int(probe[1]);position=probe[2:5];rotation=probe[5:14].reshape(3,3);axis=probe[14:17];magnitude=probe[17]
    joints=[m.joint(f'robot{a}_joint{i}').id for i in range(1,8)]
    qs=m.jnt_qposadr[joints];vs=m.jnt_dofadr[joints]
    acts=[m.actuator(f'robot{a}_torq_j{i}').id for i in range(1,8)]
    site=m.site(f'gripper{a}_right_grip_site').id;jp=np.zeros((3,m.nv));jr=np.zeros_like(jp)
    for _ in range(steps):
        mujoco.mj_jacSite(m,d,jp,jr,site);Jp,Jr=jp[:,vs],jr[:,vs]
        velocity=Jp@d.qvel[vs];omega=Jr@d.qvel[vs]
        error=position-d.site_xpos[site];error-=axis*np.dot(error,axis)
        force=900*error-40*velocity+magnitude*axis
        # Same rotation-vector representation as the live force controller.
        rot_error=Rotation.from_matrix(rotation@d.site_xmat[site].reshape(3,3).T).as_rotvec()
        torque=9*rot_error-.6*omega
        tau=Jp.T@force+Jr.T@torque
        d.ctrl[acts]=d.qpos[qs]+(tau+48*d.qvel[vs])/550
        mujoco.mj_step(m,d)


def continuous_replay(m,z):
    d=mujoco.MjData(m);spec=int(z['physics_state_spec'])
    mujoco.mj_setState(m,d,z['physics_initial'],spec)
    warm=d.qacc_warmstart.copy();mujoco.mj_forward(m,d);d.qacc_warmstart[:]=warm
    errors={'time':0.,'qpos':0.,'qvel':0.,'act':0.};worst=None
    for i in range(len(z['states'])+1):
        target=z['states'][i] if i<len(z['states']) else z['final_state']
        current=snapshot(m,d);delta=np.abs(current-target)
        values={'time':float(delta[0]),'qpos':float(delta[1:1+m.nq].max()),
                'qvel':float(delta[1+m.nq:1+m.nq+m.nv].max()),'act':float(delta[1+m.nq+m.nv:].max(initial=0))}
        for k,v in values.items():errors[k]=max(errors[k],v)
        if values['qpos']>1e-5 and worst is None:worst=i
        if not np.isfinite(current).all():break
        if i<len(z['states']):advance(m,d,z['actions'][i],z['probe_controls'][i])
    return dict(pass_all=errors['time']<1e-8 and errors['qpos']<1e-5 and errors['qvel']<1e-3,
                maximum_absolute_errors=errors,first_position_error_over_tolerance=worst,
                mode='continuous integration from initial integration state; no intermediate resets',frames=len(z['states']))


def continuation_check(states,phases,eef,notes):
    """Check the observed local wait/return motion, including feedback ordering."""
    if not notes.get('motion_revision',{}).get('repeated_raise_and_lower_removed'):
        return {'pass_all':True,'status':'NOT_APPLICABLE_LEGACY_MOTION'}
    starts=np.flatnonzero(np.r_[True,phases[1:]!=phases[:-1]])
    blocks=[(int(i),str(phases[i])) for i in starts]
    approaches=[i for i,p in blocks if p=='approach_crank_grip']
    turns=[i for i,p in blocks if p.startswith('turn_attached_crank_')]
    probes=[i for i,p in blocks if p=='test_clamp_with_same_lateral_push']
    initial_routes={p:sum(label==p for _,label in blocks) for p in
        ('operator_moves_outside_table','operator_lowers_outside_table_edge')}
    segments=[]
    allowed={'crank_turn_settles','release_crank_for_independent_test','crank_hand_withdraws_outside_table',
             'test_clamp_with_same_lateral_push','test_loose','helper_recenters_loose_clamp',
             'recentered_before_next_two_turns','approach_crank_grip','align_crank_grip',
             'establish_crank_grip_finger_contact'}
    for k in range(1,min(len(approaches),len(turns))):
        a,t=approaches[k],turns[k]
        previous_end=next(i for i in starts if i>turns[k-1])
        between=[p for i,p in blocks if previous_end<=i<t]
        matching_probes=[i for i in probes if previous_end<i<a]
        xyz=eef[a:t,0];vertical=float(np.ptp(xyz[:,2]));radius=float(np.max(np.linalg.norm(xyz-xyz[0],axis=1)))
        direct=float(np.linalg.norm(xyz[-1]-xyz[0]))
        wait_drift=float('inf')
        if len(matching_probes)==1:
            wait=eef[matching_probes[0]:a,0]
            wait_drift=float(np.max(np.linalg.norm(wait-wait[0],axis=1)))
        ordered=all(p in allowed for p in between) and all(p in between for p in
            ('release_crank_for_independent_test','crank_hand_withdraws_outside_table',
             'test_clamp_with_same_lateral_push','test_loose','helper_recenters_loose_clamp'))
        segments.append({'start_time_s':float(states[a,0]),'turn_start_time_s':float(states[t,0]),
            'return_vertical_span_m':vertical,'return_radius_m':radius,'return_endpoint_distance_m':direct,
            'operator_wait_drift_m':wait_drift,
            'ordered_local_release_test_resume':ordered,
            # The half-turn initial condition presents the opposite handle end,
            # so a fixed horizontal reach cap would reject a direct local return.
            # Limit excursions beyond the actual grasp endpoint instead.
            'pass_all':bool(ordered and len(matching_probes)==1 and vertical<.025 and radius<direct+.025 and wait_drift<.006)})
    passed=all(v==1 for v in initial_routes.values()) and len(approaches)==len(turns)==len(notes['tests'])
    passed=passed and len(segments)==len(turns)-1 and all(s['pass_all'] for s in segments)
    return {'pass_all':bool(passed),'initial_route_counts':initial_routes,'resume_segments':segments,
            'scope':'first approach once; local clearance while helper probes, then direct regrasp; no raised reset route'}


def validate(m,z,notes,do_replay=True):
    states=z['states'];phases=np.asarray(z['phases'],dtype=str);n=len(states);d=mujoco.MjData(m)
    poses=[];lamp_relative=[];eef=[];contacts=z['grasp_contacts']
    base=m.body('clamp').id;lamp=m.body('lamp').id
    for s in np.vstack([states,z['final_state']]):
        restore(m,d,s);r=d.xmat[base].reshape(3,3);rl=d.xmat[lamp].reshape(3,3)
        poses.append([*d.xpos[base],np.rad2deg(np.arccos(np.clip(r[2,2],-1,1))),
                      np.rad2deg(np.arccos(np.clip(rl[2,2],-1,1)))])
        lamp_relative.append(r.T@(d.xpos[lamp]-d.xpos[base]))
        eef.append([d.site_xpos[m.site(f'gripper{a}_right_grip_site').id].copy() for a in (0,1)])
    poses=np.asarray(poses);lamp_relative=np.asarray(lamp_relative);eef=np.asarray(eef)
    continuation=continuation_check(states,phases,eef,notes)
    finish=np.flatnonzero(phases=='final_installed_lamp');last=lamp_relative[-1]
    finger_open=[]
    for a in (0,1):
        for i in (1,2):finger_open.append(abs(d.qpos[m.jnt_qposadr[m.joint(f'gripper{a}_right_finger_joint{i}').id]]))
    final_stability=float(np.max(np.linalg.norm(poses[finish,:3]-poses[finish[0],:3],axis=1))) if len(finish) else float('inf')
    conditions={'lamp_seated':bool(np.linalg.norm(last[:2]-[.04,0])<.003 and abs(last[2]-.033)<.003),
                'lamp_upright':bool(np.max(poses[finish,4])<6.) if len(finish) else False,
                'clamp_on_edge':bool(abs(poses[-1,0]+.46)<.015 and abs(poses[-1,1])<.025 and abs(poses[-1,2]-.8)<.002),
                'base_stable_after_release':bool(final_stability<.002 and poses[-1,3]<1.),
                'both_grippers_released':bool(min(finger_open)>.038),
                'finite':bool(all(np.isfinite(z[k]).all() for k in ('states','actions','proprio','probe_controls','final_state'))),
                'no_simulation_warnings':not any(notes['final_measurements']['warning_counts']),
                'oracle_completed':notes['failure'] is None}
    required=notes['condition']['required_turns'];expected=list(range(6,2*int(np.ceil(required/2))+1,2))
    tests=notes['tests'];turns=[t['turns_for_audit_only'] for t in tests]
    sequence=bool(len(tests)==len(expected) and np.allclose(turns,expected,atol=.06)
                  and [t['stable'] for t in tests]==[False]*(len(expected)-1)+[True])
    test_indices=np.flatnonzero(phases=='test_clamp_with_same_lateral_push')
    lamp_start=np.flatnonzero(phases=='approach_lamp')
    dependency=bool(sequence and len(lamp_start) and states[lamp_start[0],0]>tests[-1]['time'])
    # Roles are checked against physical fingertip contact, not only phase names.
    turning=np.char.startswith(phases,'turn_attached_crank')
    insertion=(phases=='insert_lamp_while_other_arm_stabilizes_base')
    fractions={'turn_operator_on_handle':float(contacts[turning,1].mean()),
               'turn_helper_on_clamp':float(contacts[turning,3].mean()),
               'insert_operator_on_clamp':float(contacts[insertion,0].mean()) if insertion.any() else 0.,
               'insert_helper_on_lamp':float(contacts[insertion,5].mean()) if insertion.any() else 0.}
    roles_ok=all(v>=.90 for v in fractions.values())
    audit=notes['episode_audit'];safety=notes['crank_safety']
    shared=not audit['inter_arm_contacts'] and not safety['unintended_contacts']
    physical=bool(shared and safety['max_tilt_deg']<2.
                  and all(c['min_m']>-.001 for c in audit['nonfinger_object_contacts'].values()))
    public_actions=np.c_[z['actions'],z['probe_controls']]
    finite=conditions['finite'];alignment=bool(n==len(z['actions'])==len(z['proprio'])==len(z['probe_controls']) and np.allclose(np.diff(states[:,0]),.05))
    movement=np.linalg.norm(np.diff(eef,axis=0),axis=2)>.0001
    both=int(np.sum(movement.all(axis=1)));none=int(np.sum(~movement.any(axis=1)))
    replay=continuous_replay(m,z) if do_replay else {'pass_all':False,'status':'NOT_RUN'}
    report={'pass_all':bool(all(conditions.values()) and dependency and roles_ok and physical and alignment and replay['pass_all'] and continuation['pass_all']),
        'full_qa':True,'task_success':all(conditions.values()),'task_predicates':conditions,
        'dependency_success':dependency,'test_sequence':{'expected_cumulative_turns':expected,'observed':turns,'pass_all':sequence},
        'role_violations':0 if roles_ok else 1,'role_contact_fractions':fractions,
        'shared_resource_conflicts':0 if shared else 1,'physical_safety_pass':physical,'crank_safety':safety,
        'episode_audit':audit,'replay':replay,'actions_finite':finite,'pre_action_alignment':alignment,'local_continuation':continuation,
        'final_lamp_in_base_frame_m':last.tolist(),'final_base_drift_m':final_stability,
        'final_lamp_tilt_deg':float(poses[-1,4]),'final_base_tilt_deg':float(poses[-1,3]),
        'trajectory_hash':hashlib.sha256(public_actions.tobytes()).hexdigest(),
        'initial_state_hash':hashlib.sha256(states[0].tobytes()).hexdigest(),
        'coordination':{'total_steps':n,'both_arms_moving_steps':both,'both_idle_steps':none,
          'robot0_only_steps':int(np.sum(movement[:,0]&~movement[:,1])),
          'robot1_only_steps':int(np.sum(movement[:,1]&~movement[:,0])),'parallel_motion_ratio':both/n},
        'scope':'declared rigid CAD/contact and screw-pitch model; public action includes force-test command; no learned-policy performance claim'}
    return report
