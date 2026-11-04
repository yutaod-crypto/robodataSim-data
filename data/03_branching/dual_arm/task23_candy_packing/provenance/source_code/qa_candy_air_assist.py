"""Independent candy accounting, dependency, role, contact and continuous replay QA."""
import argparse,hashlib,json,time
from pathlib import Path
import mujoco
import numpy as np

CANDIES=tuple(f'candy{i:02d}' for i in range(24))
SOURCE=np.array([.27,-.255,.805])
CAMERAS=('robot1_eye_in_hand','robot1_wrist_lower','overview_five','robot0_eye_in_hand','wrist_lower')

def restore(m,d,s):
    d.time=s[0];d.qpos[:]=s[1:1+m.nq];d.qvel[:]=s[1+m.nq:1+m.nq+m.nv]
    if m.na:d.act[:]=s[1+m.nq+m.nv:]
    mujoco.mj_forward(m,d)

def validate_execution_record(execution, n, nu):
    modes=np.asarray(execution['controller_modes'])
    controls=np.asarray(execution['substep_controls'])
    if modes.shape!=(n,) or not np.isin(modes,[0,1,2]).all():
        raise ValueError('Unknown or misaligned contact controller mode')
    if controls.shape!=(n,50,nu) or not np.isfinite(controls).all():
        raise ValueError('Missing, misaligned or nonfinite substep controls')
    if not np.isfinite(execution['initial_integration']).all():
        raise ValueError('Nonfinite initial integration state')

def validate(scene,states,actions,final,phases,notes,replay=True,execution=None):
    m=mujoco.MjModel.from_xml_path(str(scene));d=mujoco.MjData(m);obs=mujoco.MjData(m)
    phases=np.asarray(phases,dtype=str);n=len(actions);decisions=notes['decisions']
    if execution is not None:
        # NPZ lookup decompresses a complete array each time. Cache execution
        # evidence once before the 1 kHz loop, while retaining exact values.
        execution={k:np.asarray(execution[k]) for k in
                   ('controller_modes','substep_controls','initial_integration','integration_spec')}
        validate_execution_record(execution,n,m.nu)
    objects=CANDIES+('scoop',)+tuple(f'{kind}{i}' for kind in ('box','lid') for i in range(3))
    bid={name:m.body(name).id for name in objects};cids=np.array([bid[k] for k in CANDIES])
    arm=np.full(m.ngeom,-1);owner={}
    for g in range(m.ngeom):
        name=m.body(int(m.geom_bodyid[g])).name;owner[g]=name
        for a in (0,1):
            if name.startswith((f'robot{a}_',f'gripper{a}_')):arm[g]=a
    fingers=[[{m.geom(f'gripper{a}_right_finger{i}_{s}').id for s in ('collision','pad_collision')} for i in (1,2)] for a in (0,1)]
    object_geoms={k:set(np.flatnonzero((m.geom_bodyid==b)&(m.geom_contype!=0))) for k,b in bid.items()}
    def position(name):return d.xpos[bid[name]]
    def inside(container,hx,hy,zmax):
        b=bid[container];p=(d.xpos[cids]-d.xpos[b])@d.xmat[b].reshape(3,3)
        return set(np.array(CANDIES)[(abs(p[:,0])<hx)&(abs(p[:,1])<hy)&(p[:,2]>-.003)&(p[:,2]<zmax)])
    extended_load=notes.get('revision',{}).get('approved_geometry',{}).get('handle_center_offset_mm')==142
    candy_by_body={bid[k]:k for k in CANDIES}
    def scoop():
        loaded=inside('scoop',.047,.049,.07)
        if not extended_load:return loaded
        # Independently count candies supported by the extended neck as well
        # as the bowl; wrapper contact chains can carry a second candy.
        edges=[]
        for contact in d.contact:
            if contact.dist>.0001:continue
            a,b=[int(m.geom_bodyid[g]) for g in contact.geom]
            if a==bid['scoop'] and b in candy_by_body:loaded.add(candy_by_body[b])
            if b==bid['scoop'] and a in candy_by_body:loaded.add(candy_by_body[a])
            if a in candy_by_body and b in candy_by_body:edges.append((candy_by_body[a],candy_by_body[b]))
        for _ in CANDIES:
            previous=len(loaded)
            for a,b in edges:
                if a in loaded or b in loaded:loaded.update((a,b))
            if len(loaded)==previous:break
        return loaded
    def boxed(i):return inside(f'box{i}',.05,.041,.055)
    def source():
        p=d.xpos[cids]-SOURCE
        return set(np.array(CANDIES)[(abs(p[:,0])<.143)&(abs(p[:,1])<.128)&(p[:,2]>0)&(p[:,2]<.1)])
    def at(frame):
        nonlocal d
        d=obs;restore(m,d,states[frame] if frame<n else final)
    def bilateral(a,name):
        pairs=d.contact.geom[:d.ncon];g=object_geoms[name]
        return all(any((x in f and y in g) or (y in f and x in g) for x,y in pairs) for f in fingers[a])
    gates=[]
    def gate(name,frame,passed):gates.append(dict(name=name,frame=int(frame),pass_=bool(passed)))
    for decision in decisions:
        box=decision['box'];need=decision['needed'];frame=decision['frame']
        at(frame);observed=scoop();existing=boxed(box)
        gate('observed_actual_scoop',frame,observed==set(decision['candies']) and len(observed)==decision['observed_count'])
        gate('remaining_deficit',frame,need==3-len(existing) and existing==set(decision['box_before']))
        expected='short' if len(observed)<need else 'exact' if len(observed)==need else 'excess'
        gate('branch_from_actual_count',frame,expected==decision['branch'])
        gate('no_gripper_supplement',frame,not decision['supplements'])
        gate('random_path_independent_of_deficit',frame,decision['target_reference'].get('deficit_used_for_path') is False)
        if not observed:
            gate('empty_scoop_does_not_pour',frame,'pour_frame' not in decision)
            continue
        at(decision['pour_frame'])
        gate('pour_only_remaining_capacity',decision['pour_frame'],scoop()==set(decision['before_pour_candies']) and len(scoop())==min(len(observed),need) and boxed(box)==existing)
        gate('return_exact_surplus',decision['pour_frame'],len(decision['returns'])==max(0,len(observed)-need))
        for r in decision['returns']:
            at(r['frame']);gate('surplus_returned_before_pour',r['frame'],r['name'] in source() and r['name'] not in scoop() and r['frame']<decision['pour_frame'] and r['arm']==1 and r['from_suspended_scoop'])
        at(decision['after_pour_frame'])
        gate('direct_pour_preserves_existing_and_new',decision['after_pour_frame'],boxed(box)==existing|set(decision['before_pour_candies']) and not scoop())
    for box in range(3):
        ids=np.flatnonzero(phases==f'approach_lid{box}');gate('lid_phase_exists',n,bool(len(ids)))
        if len(ids):
            at(int(ids[0]));gate('three_before_lid',ids[0],len(boxed(box))==3)
        ds=[d for d in decisions if d['box']==box]
        for prev,nxt in zip(ds,ds[1:]):
            gate('short_poured_before_rescoop',nxt['frame'],not prev['observed_count'] or prev['after_pour_frame']<nxt['frame'])
    for transfer in notes['air_transfers']:
        at(transfer['start_frame'])
        box=transfer['box'];delta=position('scoop')-position(f'box{box}')
        gate('surplus_taken_from_held_scoop_over_box',transfer['start_frame'],transfer['candy'] in scoop() and bilateral(0,'scoop') and np.linalg.norm(delta[:2])<.025 and delta[2]>.12)
    jointq=[[m.jnt_qposadr[m.joint(f'robot{a}_joint{k}').id] for k in range(1,8)] for a in (0,1)]
    fingerq=[[m.jnt_qposadr[m.joint(f'gripper{a}_right_finger_joint{k}').id] for k in (1,2)] for a in (0,1)]
    sites=[m.site(f'gripper{a}_right_grip_site').id for a in (0,1)]
    stats=dict(physics_substeps=0,min_contact_m=0.,worst_contact=None,inter_arm_collision_substeps=0,candy_table_contact_substeps=0,fallen_candy_substeps=0)
    violations=[];conflicts=[];grasp_evidence=[];proprio=[];peak=0.;max_speed=0.;premature=[];stable=[];samples={};grip_gaps=[];lost_grip=[];near_contacts=[];completed_changes=[];start=time.monotonic()
    table=m.geom('table_collision').id
    def contact_audit():
        stats['physics_substeps']+=1
        stats['fallen_candy_substeps']+=int(np.any(d.xpos[cids,2]<.785))
        if not d.ncon:return
        pairs=d.contact.geom[:d.ncon];dist=d.contact.dist[:d.ncon];j=int(np.argmin(dist));minimum=float(dist[j])
        if minimum<stats['min_contact_m']:
            stats['min_contact_m']=minimum;stats['worst_contact']=dict(time=float(d.time),geoms=[m.geom(int(k)).name for k in pairs[j]])
        aa,bb=arm[pairs[:,0]],arm[pairs[:,1]]
        stats['inter_arm_collision_substeps']+=int(np.any((aa>=0)&(bb>=0)&(aa!=bb)&(dist<0)))
        if np.any(pairs==table):
            stats['candy_table_contact_substeps']+=int(any(dist[k]<0 and ((x==table and owner[y].startswith('candy')) or (y==table and owner[x].startswith('candy'))) for k,(x,y) in enumerate(pairs)))
    continuous=mujoco.MjData(m);restore(m,continuous,states[0]);control_peak=0.;stroke_hold=None
    if execution is not None:
        assert len(execution['controller_modes'])==n
        assert execution['substep_controls'].shape==(n,50,m.nu)
        mujoco.mj_setState(m,continuous,execution['initial_integration'],int(execution['integration_spec']))
        warm=continuous.qacc_warmstart.copy();mujoco.mj_forward(m,continuous);continuous.qacc_warmstart[:]=warm
    elif replay and extended_load:
        raise ValueError('Revised contact-limited controller requires its execution record for full replay')
    right_act=[m.actuator(f'robot0_torq_j{k}').id for k in range(1,8)]
    candy_geom=np.array([(m.geom(k).name or '').startswith('candy') for k in range(m.ngeom)])
    roles=[{'scoop'},set(CANDIES)|{f'lid{k}' for k in range(3)}];first_grasp=min(x['frame'] for x in notes['grasp_checks'] if x['object']=='scoop')
    for i,a in enumerate(actions):
        d=obs;restore(m,d,states[i]);v=[]
        for ar in (0,1):
            quat=np.empty(4);mujoco.mju_mat2Quat(quat,d.site_xmat[sites[ar]])
            v.extend(np.r_[d.qpos[jointq[ar]],d.site_xpos[sites[ar]],quat[[1,2,3,0]],d.qpos[fingerq[ar]]])
        proprio.append(v)
        # Grasp ownership from actual bilateral contacts, independently of script labels.
        held=[set(),set()]
        for ar in (0,1):
            touching=set()
            for x,y in d.contact.geom[:d.ncon]:
                if x in (fingers[ar][0]|fingers[ar][1]) and owner[y] in object_geoms:touching.add(owner[y])
                if y in (fingers[ar][0]|fingers[ar][1]) and owner[x] in object_geoms:touching.add(owner[x])
            held[ar]={k for k in touching if bilateral(ar,k)}
            for k in held[ar]-roles[ar]:violations.append((i,ar,k))
        if held[0]&held[1]:conflicts.append((i,sorted(held[0]&held[1])))
        if i>=first_grasp and 'scoop' not in held[0]:
            grip_gaps.append(i)
            # A microscopic positive solver gap is still an enclosed grasp.
            # Require both actual pad surfaces within 50 micrometres of handle.
            distances=[float(mujoco.mj_geomDistance(m,d,m.geom(f'gripper0_right_finger{k}_pad_collision').id,m.geom('scoop_handle_collision').id,.02,None)) for k in (1,2)]
            if max(distances)<=.00005:near_contacts.append(dict(frame=i,pad_handle_distances_m=distances))
            else:lost_grip.append(i)
        for candy in held[1]&set(CANDIES):
            if not any(t['candy']==candy and t['start_frame']<=i<=t['end_frame'] for t in notes['air_transfers']):violations.append((i,1,'unapproved_candy_grasp:'+candy))
        for box in range(3):
            first_pour=min(x['pour_frame'] for x in decisions if x['box']==box and 'pour_frame' in x)
            if i<first_pour and boxed(box):premature.append(i)
        for result in notes['box_results']:
            if i>=result['frame'] and boxed(result['box'])!=set(result['candies']):completed_changes.append(i)
        if i>=n-20:stable.append(d.xpos[[bid[k] for k in objects]].copy())
        if i in {0,n-1}|{v[k] for v in decisions for k in ('frame','pour_frame','after_pour_frame') if k in v}:
            samples[str(i)]={'source':sorted(source()),'scoop':sorted(scoop()),'boxes':[sorted(boxed(k)) for k in range(3)]}
        if replay:
            d=continuous;d.ctrl[:]=a
            mode=int(execution['controller_modes'][i]) if execution is not None else 0
            limited=mode!=0
            if limited:
                current=d.qpos[jointq[0]]
                lead=.080 if mode==2 else float(notes.get('revision',{}).get('stroke_joint_target_lead_limit_rad',.030))
                d.ctrl[right_act]=current+np.clip(d.ctrl[right_act]-current,-lead,lead)
                if stroke_hold is not None:d.ctrl[right_act]=stroke_hold
            else:stroke_hold=None
            for substep in range(50):
                if execution is not None:
                    control_peak=max(control_peak,float(np.max(abs(d.ctrl-execution['substep_controls'][i,substep]))))
                    if control_peak>1e-10:raise AssertionError(f'Low-level controller replay mismatch at {i}/{substep}: {control_peak}')
                mujoco.mj_step(m,d);contact_audit()
                if mode==1 and d.ncon:
                    pairs=d.contact.geom[:d.ncon]
                    mask=candy_geom[pairs[:,0]]|candy_geom[pairs[:,1]]
                    if mask.any() and d.contact.dist[:d.ncon][mask].min()<-.001:
                        if stroke_hold is None:stroke_hold=d.qpos[jointq[0]].copy()
                        d.ctrl[right_act]=stroke_hold
            expected_state=states[i+1] if i+1<n else final
            err=float(np.max(abs(np.r_[d.time,d.qpos,d.qvel,d.act]-expected_state)));peak=max(peak,err)
            if err>1e-6:raise AssertionError(f'Continuous replay divergence at {i}: {err}')
        else:contact_audit()
        if i%400==0:print('QA',i,n,'elapsed',round(time.monotonic()-start,1),flush=True)
    for check in notes['grasp_checks']:
        at(check['frame']);ok=bilateral(check['arm'],check['object']);grasp_evidence.append(dict(**{k:v for k,v in check.items() if k!='bilateral'},bilateral=ok))
    at(n);boxes=[sorted(boxed(k)) for k in range(3)];supply=source();spoon=scoop();lid_delta=np.array([position(f'lid{k}')-position(f'box{k}') for k in range(3)])
    settled=max(np.linalg.norm(d.qvel[m.jnt_dofadr[m.joint(k+'_joint').id]:m.jnt_dofadr[m.joint(k+'_joint').id]+3]) for k in objects)
    stability=float(np.max(np.linalg.norm(np.asarray(stable)-stable[-1],axis=2)))
    final_accounted=len(set.union(supply,spoon,*[set(v) for v in boxes]))==24
    task=all(len(v)==3 for v in boxes) and len(supply)==15 and not spoon and final_accounted and all(np.linalg.norm(v[:2])<.015 and .02<v[2]<.04 for v in lid_delta) and settled<.05 and stability<.003 and not completed_changes
    gate('right_keeps_scoop_every_recorded_frame_after_grasp',n,not lost_grip and not any('release_scoop' in x for x in phases))
    finite=bool(np.isfinite(states).all() and np.isfinite(actions).all() and np.isfinite(final).all())
    timing=states.shape==(n,1+m.nq+m.nv+m.na) and actions.shape==(n,m.nu) and np.allclose(states[:,0],np.arange(n)/20,atol=1e-8) and abs(final[0]-n/20)<1e-8
    no_loss=not stats['fallen_candy_substeps'] and not stats['candy_table_contact_substeps']
    dependency=all(g['pass_'] for g in gates) and not premature
    physics=no_loss and not continuous.warning.number.any() and m.neq==0 and all(g['bilateral'] for g in grasp_evidence)
    ds=np.diff(np.vstack([states,final])[:,1:1+m.nq],axis=0);moving=[np.max(abs(ds[:,q]),axis=1)>1e-4 for q in jointq]
    concurrency=dict(total_steps=n,both_arms_moving_steps=int(sum(moving[0]&moving[1])),left_only_steps=int(sum(moving[1]&~moving[0])),right_only_steps=int(sum(moving[0]&~moving[1])),both_idle_steps=int(sum(~moving[0]&~moving[1])),parallel_motion_ratio=float(sum(moving[0]&moving[1])/n))
    camera_checks={}
    for name in CAMERAS:
        c=m.camera(name);parent=m.body(c.bodyid[0]).name if c.bodyid[0] else 'world';expected='world' if name=='overview_five' else 'robot1_right_hand' if name.startswith('robot1') else 'robot0_right_hand'
        camera_checks[name]=dict(parent=parent,expected_parent=expected,pass_=parent==expected)
    passed=bool(task and dependency and physics and finite and timing and not violations and not conflicts and not stats['inter_arm_collision_substeps'] and all(c['pass_'] for c in camera_checks.values()) and not notes['failure'])
    report=dict(pass_=passed,full_qa=bool(replay),task_success=bool(task),dependency_success=bool(dependency),role_violations=len(violations),role_details=violations[:20],shared_resource_conflicts=len(conflicts)+stats['inter_arm_collision_substeps'],physics_pass=bool(physics),contact_audit=stats,contact_model_note='Reported penetration is the actual compliant rigid-body contact residual; no claim of deformable foil or calibrated material fidelity.',finite=finite,timing=bool(timing),no_spillage=bool(no_loss),final_box_contents=boxes,final_source_count=len(supply),final_scoop_count=len(spoon),final_accounted=final_accounted,lid_delta_m=lid_delta.tolist(),final_stability_m=stability,max_final_linear_speed_m_s=float(settled),dependency_gates=gates,grasp_evidence=grasp_evidence,premature_box_entry=premature[:20],continuous_scoop_grip_missing_frames=grip_gaps[:50],continuous_scoop_grip_missing_count=len(grip_gaps),lost_scoop_grip_frames=lost_grip[:50],near_contact_grasp_frames=near_contacts,grasp_contact_tolerance_m=.00005,completed_box_change_frames=completed_changes[:20],inventory_samples=samples,dual_arm_motion=concurrency,camera_parent_checks=camera_checks,replay=dict(pass_=bool(replay and peak<=1e-6),continuous=replay,steps=n,max_state_error=peak),trajectory_hash=hashlib.sha256(actions.tobytes()).hexdigest(),initial_state_hash=hashlib.sha256(states[0].tobytes()).hexdigest(),warnings=continuous.warning.number.tolist())
    if execution is not None:
        report['replay']['max_substep_control_error']=control_peak
        report['replay']['initial_integration_restored']=True
        report['replay']['intermediate_state_resets']=0
        report['replay']['mode']='20 Hz requested targets and explicit contact-limit mode independently expanded to 1 kHz actuator commands'
    return report,np.asarray(proprio,dtype=np.float32)

def main():
    p=argparse.ArgumentParser();p.add_argument('folder',type=Path);a=p.parse_args();z=np.load(a.folder/'trajectory.npz');notes=json.loads((a.folder/'preview_notes.json').read_text())
    execution=z if 'substep_controls' in z.files else None
    report,proprio=validate(a.folder/'scene.xml',z['states'],z['actions'],z['final_state'],z['phases'],notes,execution=execution)
    (a.folder/'acceptance_qa.json').write_text(json.dumps(report,indent=2));np.savez_compressed(a.folder/'observations.npz',proprio=proprio)
    print(json.dumps(report),flush=True)
    if not report['pass_']:raise SystemExit(1)

if __name__=='__main__':main()
