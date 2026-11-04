"""Task, dependency and dual-arm checks for the four-jar silicone collection."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def rotation(quat):
    q=np.asarray(quat)
    return Rotation.from_quat(q[..., [1, 2, 3, 0]].reshape(-1,4)).as_matrix().reshape(q.shape[:-1]+(3,3))


def yaw(matrix):
    return np.arctan2(matrix[..., 1, 0], matrix[..., 0, 0])


def wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def validate(z, notes):
    p=z['phases'];n=len(p);poses=z['object_poses'];r=rotation(poses[:,:,3:])
    hand=Rotation.from_quat(z['proprio'][:,10:14]).as_matrix()
    checks={};details={}
    def check(name, value):checks[name]=bool(value)
    def span(j, phase):
        indices=np.flatnonzero(p==f'jar{j}_{phase}')
        if not len(indices):raise ValueError(f'Missing phase {j}: {phase}')
        return int(indices[0]),int(indices[-1]+1)
    def evidence(j,label):
        start,_=span(j,label);_,end=span(j,label+'_observe_result');end=min(end,n-1)
        body=float(wrap(yaw(r[end,j*2])-yaw(r[start,j*2])))
        cap=float(wrap(yaw(r[end,j*2+1])-yaw(r[start,j*2+1])))
        hh=float(wrap(yaw(hand[end])-yaw(hand[start])))
        return dict(start=start,end=end,body_turn=body,
                    relative_turn=float(z['thread_states'][end,j,1]-z['thread_states'][start,j,1]),
                    hand_turn=hh,slip=float(wrap(hh-cap)),
                    bilateral_fraction=float(z['bilateral'][start:end,0,j*2+1].mean()),
                    support_fraction=float(z['bilateral'][start:end,1,j*2].mean()))
    check('full_four_jar_episode',notes['completed_full_rollout'] and all(np.any(p==f'jar{j}_completed_open_pour_close_cycle') for j in range(4)))
    check('row_alignment',all(len(z[k])==n for k in ('states','actions','proprio','material','parcels','parcel_owners')))
    check('finite_actions_states_proprio_material',all(np.isfinite(z[k]).all() for k in ('actions','states','proprio','material','parcels')))
    check('twenty_hz',np.allclose(z['states'][:,0]-z['states'][0,0],np.arange(n)/20,atol=1e-7))
    final=z['final_thread_state'];fp=z['final_object_poses'];fr=rotation(fp[:,3:])
    goals=np.array([[.3475,.1843],[.48,.16],[.48,.34],[.30,.34]])
    check('all_four_lids_reclosed',np.all(final[:,0]==1) and np.all(np.abs(final[:,1])<.06))
    check('all_jars_upright_at_completed_area',np.all(fr[:8:2,2,2]>.992) and np.all(np.linalg.norm(fp[:8:2,:2]-goals,axis=1)<.035) and np.all(abs(fp[:8:2,2]-.801)<.012))
    material=notes['final']['material'];deposit=np.array(material['on_corresponding_bread_ml'])
    check('small_servings_on_each_bread',np.all((deposit>=3)&(deposit<=10)))
    check('jam_mostly_retained',np.all(np.array(material['remaining_ml'])>=108))
    check('material_conserved',material['conservation_error_ml']<1e-6)
    guide_radial=[];guide_axial=[];guide_tilt=[]
    for j in range(4):
        engaged=z['thread_states'][:,j,0].astype(bool)
        local=np.einsum('nij,nj->ni',r[:,j*2].transpose(0,2,1),poses[:,j*2+1,:3]-poses[:,j*2,:3])
        tilt=np.arccos(np.clip(np.einsum('ni,ni->n',r[:,j*2,:,2],r[:,j*2+1,:,2]),-1,1))
        guide_radial.append(float(np.linalg.norm(local[engaged,:2],axis=1).max()))
        guide_axial.append(float(abs(local[engaged,2]-(.124+.004*z['thread_states'][engaged,j,1])).max()))
        guide_tilt.append(float(tilt[engaged].max()))
    check('engaged_lids_remain_at_thread_axis',max(guide_radial)<.0055 and max(guide_axial)<.006 and max(guide_tilt)<.13)
    details['thread_alignment']=dict(max_radial_m=guide_radial,max_axial_error_m=guide_axial,max_tilt_rad=guide_tilt)
    waste=np.sum(material['emitted_ml'])-deposit.sum()
    check('no_off_bread_serving_loss',abs(waste)<.201)
    details['material']=material
    probes=[evidence(j,'first_opening_probe') for j in range(4)]
    a,b,c,d=probes
    check('normal_opening_branch',a['relative_turn']>.4 and abs(a['body_turn'])<.15 and abs(a['slip'])<.15)
    check('body_follows_branch',abs(b['body_turn'])>.35 and abs(b['relative_turn'])<.08 and abs(b['slip'])<.10)
    check('lid_slip_branch',abs(c['slip'])>.35 and abs(c['relative_turn'])<.08 and abs(c['body_turn'])<.12)
    check('stable_stuck_branch',abs(d['relative_turn'])<.05 and abs(d['body_turn'])<.10 and abs(d['slip'])<.10 and abs(d['hand_turn'])<.12 and d['bilateral_fraction']>.95)
    details['branch_evidence']=probes
    recoveries=[evidence(1,'opening_with_body_silicone'),evidence(2,'opening_with_lid_silicone')]
    check('both_silicone_recoveries_open',all(v['relative_turn']>.4 and abs(v['body_turn'])<.15 and abs(v['slip'])<.15 for v in recoveries))
    details['silicone_recoveries']=recoveries
    for j,arm in ((1,1),(2,0)):
        installed=np.flatnonzero(np.all(z['pad_installed'][:,arm],axis=1))
        recover=span(j,'opening_with_body_silicone' if j==1 else 'opening_with_lid_silicone')[0]
        check(f'jar{j}_pads_after_failure_before_recovery',len(installed)>0 and probes[j]['end']<installed[0]<recover)
    events=notes['pad_events']
    check('pad_pressure_and_unique_finger_roles',len(events)==4 and len({(v['arm'],v['finger']) for v in events})==4 and all(v['normal_force_n']>.8 for v in events))
    start,end=span(3,'turn_centered_opener_handle')
    rc=r[start:end,7];rt=r[start:end,8]
    offset=np.einsum('nij,nj->ni',rc.transpose(0,2,1),poses[start:end,8,:3]-poses[start:end,7,:3])
    tilt=np.arccos(np.clip(np.einsum('ni,ni->n',rc[:,:,2],rt[:,:,2]),-1,1))
    seated=np.linalg.norm(offset[0,:2])<.002 and abs(offset[0,2])<.002 and tilt[0]<.04
    check('opener_fully_seated_before_rotation',seated and start>probes[3]['end'])
    contact_count=int(z['opener_lid_contact'][start:end].sum())
    turn=float(z['thread_states'][min(end,n-1),3,1]-z['thread_states'][start,3,1])
    check('opener_transmits_contact_torque',turn>.42 and contact_count>=3)
    check('opener_remains_coaxial',np.max(np.linalg.norm(offset[:,:2],axis=1))<.003 and tilt.max()<.08)
    details['opener']=dict(start=start,end=end,initial_offset_m=offset[0].tolist(),initial_tilt_rad=float(tilt[0]),
        max_radial_offset_m=float(np.max(np.linalg.norm(offset[:,:2],axis=1))),max_tilt_rad=float(tilt.max()),
        relative_turn_rad=turn,lid_contact_steps=contact_count)
    dependencies=[]
    for j in range(4):
        lift=span(j,'lift_detached_lid')[0];pour=span(j,'pour_onto_bread')[0]
        close=span(j,'seat_lid_at_thread_entry')[0];done=span(j,'completed_open_pour_close_cycle')[0]
        releases=[x for x in notes['release_events'] if x['jar']==j]
        closures=[x for x in notes['closure_events'] if x['jar']==j]
        seq=bool(releases and closures and releases[0]['time']<=(lift/20+.05)<pour/20<close/20<=closures[-1]['time']<done/20)
        check(f'jar{j}_open_pour_close_return_order',seq)
        check(f'jar{j}_detached_during_pour',z['thread_states'][pour,j,0]==0)
        _,pour_end=span(j,'pour_onto_bread')
        check(f'jar{j}_pour_grasp_roles',z['bilateral'][pour:pour_end,1,j*2].mean()>.80 and z['bilateral'][pour:pour_end,0,j*2+1].mean()>.80)
        check(f'jar{j}_closed_at_completion',z['thread_states'][done,j,0]==1 and abs(z['thread_states'][done,j,1])<.06)
        dependencies.append(dict(jar=j,lift=lift,pour=pour,reclose=close,complete=done))
    details['dependencies']=dependencies
    # Every delivered jar remains at rest throughout later cycles. Initial
    # source positions have a brief contact-settling transient; compare motion
    # within each inactive interval, rather than requiring ideal CAD positions.
    resource_peaks=[]
    for j in range(4):
        active=np.array([int(x[3])==j for x in p]);idx=np.flatnonzero(active)
        for interval in (slice(0,int(idx[0])),slice(int(idx[-1]+1),n)):
            q=poses[interval,j*2,:3]
            if len(q)>1:resource_peaks.append(float(np.max(np.linalg.norm(q-q[0],axis=1))))
    check('inactive_jars_undisturbed',max(resource_peaks,default=0)<.01)
    minima=z['contact_minima'].min(axis=0)
    # MuJoCo uses compliant contacts. 2 mm is the published soft-contact
    # tolerance for small silicone proxies; arm/table and arm/arm are tighter.
    check('soft_contact_depth_within_2mm',minima[0]>=-.002)
    check('no_arm_table_penetration_over_1mm',minima[1]>=-.001)
    check('no_interarm_collision',minima[2]>=-.0001)
    details['contact_minima_m']=dict(all=float(minima[0]),arm_table=float(minima[1]),arm_arm=float(minima[2]))
    details['contact_sampling']='all 50 physics substeps per control interval; 1 ms'
    # Both body and lid/tool grasp roles are needed during active torque. The
    # intended unsupported body-slip probe is the sole exception.
    supports=[a['support_fraction'],c['support_fraction'],d['support_fraction']]+[v['support_fraction'] for v in recoveries]
    check('helper_support_during_torque',min(supports)>.80)
    check('right_arm_holds_opener',z['bilateral'][start:end,0,8].mean()>.90 and not z['bilateral'][start:end,1,8].any())
    delta=np.stack([np.linalg.norm(np.diff(z['proprio'][:,a*16:a*16+7],axis=0),axis=1)>.001 for a in range(2)],axis=1)
    motion=dict(total_steps=n,both_arms_moving_steps=int(np.all(delta,axis=1).sum()),
        left_only_steps=int((delta[:,1]&~delta[:,0]).sum()),right_only_steps=int((delta[:,0]&~delta[:,1]).sum()),
        both_idle_steps=int((~delta.any(axis=1)).sum()+1),parallel_motion_ratio=float(np.all(delta,axis=1).mean()))
    details['dual_arm_motion']=motion
    details['final_angles_rad']=final[:,1].tolist()
    role_names=['pad_pressure_and_unique_finger_roles','helper_support_during_torque','right_arm_holds_opener']+[f'jar{j}_pour_grasp_roles' for j in range(4)]
    shared_names=['inactive_jars_undisturbed','no_interarm_collision']
    return dict(pass_all=all(checks.values()),checks=checks,details=details,
        role_violations=sum(not checks[k] for k in role_names),shared_resource_conflicts=sum(not checks[k] for k in shared_names),
        trajectory_hash=hashlib.sha256(z['actions'].tobytes()).hexdigest(),
        failed_checks=[k for k,v in checks.items() if not v])


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('out',type=Path);a=p.parse_args()
    result=validate(dict(np.load(a.out/'trajectory.npz')),json.loads((a.out/'collection.json').read_text()))
    (a.out/'acceptance_qa.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print(json.dumps(result,ensure_ascii=False,indent=2))
    if not result['pass_all']:raise SystemExit(1)
