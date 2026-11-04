"""Post-approval episode checks and task-conditioned diversity features."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
import h5py
import mujoco
import numpy as np


def save(path,value):path.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n')


def audit(task,out):
    out=Path(out)
    if task==29:
        from scripts.qa_cake_six import audit as cake_audit
        report=cake_audit(out)
        if not report['pass_']:raise RuntimeError('Cake acceptance predicates failed')
        z=np.load(out/'normal_control_trace.npz');actions=z['qpos'][1:]
        states=np.c_[z['times'],z['qpos'],np.gradient(z['qpos'],z['times'],axis=0)]
        eef=np.load(out/'measured_eef.npy')[:-1];phases=z['phases'][:-1].astype(str)
        objects=z['positions'][:, :, :]
        role=not report['role_violations'];task_ok=report['task_success'];deps=report['dependency_success']
        replay=True
    elif task==28:
        z=np.load(out/'development_trace.npz');actions=z['actions'];states=np.vstack([z['states'],z['final_state']])
        eef=z['eef_positions'];phases=z['phases'].astype(str)
        report=json.loads((out/'trace_qa.json').read_text());task_ok=report['task_success'];deps=report['dependency_success']
        role=not report['role_violations'];replay=json.loads((out/'replay_qa.json').read_text())['pass_'];objects=None
    elif task==30:
        with h5py.File(out/'episode.hdf5') as f:
            d=f['data/demo'];actions=d['actions'][:];states=d['states'][:];phases=d['phase'].asstr()[:]
        report=json.loads((out/'qa.json').read_text());task_ok=report['task_success'];deps=report['dependency_success']
        role=not report['role_violations'];replay=json.loads((out/'replay_qa.json').read_text())['pass_'];objects=None;eef=None
    else:
        z=np.load(out/'trajectory.npz');actions=z['actions'];states=np.vstack([z['initial'],z['states']])
        phases=z['phases'].astype(str)
        report=json.loads((out/'task_qa.json').read_text());physical=json.loads((out/'physics_qa.json').read_text())
        task_ok=physical['task_success'];deps=report['pass_'];role=report['pass_']
        replay=json.loads((out/'replay_qa.json').read_text())['pass_'];objects=None;eef=None
    m=mujoco.MjModel.from_xml_path(str(out/'scene.xml'));d=mujoco.MjData(m)
    if objects is None:
        addresses=[int(m.jnt_qposadr[i]) for i in range(m.njnt) if m.jnt_type[i]==mujoco.mjtJoint.mjJNT_FREE]
        objects=np.stack([states[:,1+q:4+q] for q in addresses],axis=1)
    if eef is None:
        ids=[m.site(f'gripper{a}_right_grip_site').id for a in (0,1)]
        points=[]
        for s in states[:-1]:
            d.qpos[:]=s[1:1+m.nq];mujoco.mj_kinematics(m,d);points.append(d.site_xpos[ids].copy())
        eef=np.asarray(points)
    robot_deck={};pair_count=0
    if task==30:
        links=np.array([n.startswith(('robot0_','robot1_')) and n.endswith('_collision') for n in [m.geom(i).name or '' for i in range(m.ngeom)]])
        decks=np.array([(m.geom(i).name or '').startswith('deck_') for i in range(m.ngeom)])
        for s in states:
            d.qpos[:]=s[1:1+m.nq];mujoco.mj_kinematics(m,d);mujoco.mj_comPos(m,d);mujoco.mj_collision(m,d)
            pairs=d.contact.geom[:d.ncon];dist=d.contact.dist[:d.ncon]
            chosen=np.flatnonzero(((links[pairs[:,0]]&decks[pairs[:,1]])|(links[pairs[:,1]]&decks[pairs[:,0]]))&(dist<-.003))
            for i in chosen:
                key=' | '.join(sorted(m.geom(int(g)).name for g in pairs[i]));robot_deck[key]=min(float(dist[i]),robot_deck.get(key,0.));pair_count+=1
    boundaries=np.r_[0,np.flatnonzero(phases[1:]!=phases[:-1])+1,len(phases)]
    sample=[];labels=[]
    for a,b in zip(boundaries[:-1],boundaries[1:]):
        ids=np.linspace(a,b-1,16).astype(int);sample.append(np.c_[eef[ids].reshape(16,-1),objects[ids].reshape(16,-1)])
        labels.append(str(phases[a]))
    np.savez_compressed(out/'path_features.npz',eef=eef,initial_objects=objects[0],phase_samples=np.asarray(sample),phase_labels=np.asarray(labels))
    shared=not report.get('shared_entity_conflicts',[]) if task==31 else not report.get('shared_resource_conflicts',[])
    native=report.get('accepted',False) if task==30 else report.get('pass_',False)
    checks=dict(task=bool(task_ok),dependencies=bool(deps),roles=bool(role),shared_resources=bool(shared),
        native_full_task_checks=bool(native),replay=bool(replay),
        finite=bool(np.isfinite(actions).all() and np.isfinite(states).all()),
        alignment=len(states)==len(actions)+1,robot_deck_clearance=not robot_deck)
    result=dict(pass_=all(checks.values()),task=task,checks=checks,action_count=len(actions),
        action_sha256=hashlib.sha256(np.ascontiguousarray(actions).tobytes()).hexdigest(),
        initial_state_sha256=hashlib.sha256(states[0].tobytes()).hexdigest(),robot_deck_penetration=robot_deck,
        contact_scan_scope='All saved states; task-native substep monitoring retained where available',
        replay_mode='approved kinematic saved-state reconstruction' if task==29 else 'continuous physical action replay',
        video_pending=True,full_qa=False)
    save(out/'trajectory_acceptance_qa.json',result)
    if not result['pass_']:raise RuntimeError(result)
    return result


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--task',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    a=p.parse_args();print(json.dumps(audit(a.task,a.out),ensure_ascii=False),flush=True)
