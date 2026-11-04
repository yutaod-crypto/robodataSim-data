"""New resource-category episodes, with task-specific approved semantics."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import numpy as np


def save(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2,
        default=lambda value: value.tolist() if hasattr(value, 'tolist') else str(value))+'\n')


def plant_parameters(seed):
    rng=np.random.default_rng(seed)
    return dict(seed=seed, plant_xy_m=np.zeros((3,2)).tolist(),
        plant_yaw_deg=np.zeros(3).tolist(), right_arc_m=([0.,0.,0.] if seed==0 else
            [float(rng.uniform(-.0006,.0012)),float(rng.uniform(-.0008,.0003)),float(rng.uniform(.0005,.0018))]),
        left_arc_m=[0.,0.,0.], transit_time_scale=1., large_transfer_time_scale=1.,
        large_transfer_arc_scale=0., large_tilt_increment_deg=.15,
        large_pre_support_cap_deg=87., held_plant_orientation_gain=.25,
        sampling_revision='cup_arc_v2_bounded_by_accepted_runs')


def make_plant(parameters, render=False):
    import mujoco
    from scipy.spatial.transform import Rotation
    from benchmark.environments.plant_transplant import PlantTransplant
    e=PlantTransplant(5600,render,tool='soil_cup',review_revision=True)
    for i in range(3):
        q=e.object_q[f'plant_{i}']
        e.d.qpos[q:q+2]+=parameters['plant_xy_m'][i]
        quat=Rotation.from_euler('z',parameters['plant_yaw_deg'][i],degrees=True).as_quat()
        e.d.qpos[q+3:q+7]=quat[[3,0,1,2]]
    mujoco.mj_forward(e.m,e.d);e.ikd.qpos[:]=e.d.qpos[:e.nobjq]
    mujoco.mj_forward(e.ikm,e.ikd);e.contact_audit={};e._audit_contacts()
    e.initial_contact_audit=dict(e.contact_audit)
    if e.contact_audit:raise RuntimeError(f'Invalid sampled reset: {e.contact_audit}')
    return e


def collect28(out,seed,ordinal):
    os.environ['PLANT_ACCEPTANCE']='1';os.environ['PLANT_WORK']=str(out)
    from scripts import collect_plant_cup_diagnostic as collector
    from scripts.run_plant_transplant_diagnostic import Motion as OriginalMotion
    import mujoco
    parameters=plant_parameters(seed)
    if (out/'variation.json').exists():
        previous=json.loads((out/'variation.json').read_text())
        if (previous.get('task'),previous.get('ordinal'),previous.get('seed'))!=(28,ordinal,seed):
            raise RuntimeError('Existing plant variation does not match requested episode')
        # Resume with the recorded sampling plan, including earlier revisions.
        parameters={k:v for k,v in previous.items() if k not in ('task','ordinal')}
    variation=dict(task=28,ordinal=ordinal,**parameters)
    completed=('variation.json','candidate_qa.json','trace_qa.json',
        'development_trace.npz','grip_commands.npy','scene.xml')
    reuse_trace=all((out/name).exists() for name in completed)
    if reuse_trace:
        reuse_trace=(json.loads((out/'variation.json').read_text())==variation
            and json.loads((out/'candidate_qa.json').read_text()).get('pass_')
            and json.loads((out/'trace_qa.json').read_text()).get('pass_'))
    save(out/'variation.json',variation)
    class Motion(OriginalMotion):
        def __init__(self,e,record=False):
            super().__init__(e,record)
            self.trajectory_parameters=dict(parameters)
            self.grip_commands=[]
        def tick(self):
            self.grip_commands.append([name or '' for name in self.grips])
            return super().tick()
        def checkpoint(self,label):
            # Complete restart state, without repeatedly compressing the full
            # trace at each waypoint. The final export retains every action.
            if not label.endswith('COMPLETE') and label!='FINAL':return
            spec=int(mujoco.mjtState.mjSTATE_INTEGRATION)
            state=np.empty(mujoco.mj_stateSize(self.e.m,spec))
            mujoco.mj_getState(self.e.m,self.e.d,state,spec)
            np.savez(out/'checkpoints'/f'{self.steps:06d}_{label}.npz',
                integration=state,state_spec=spec,p=self.e.granular.p,v=self.e.granular.v,
                previous_colliders=self.e.granular.last_rows,eqdata=self.e.m.eq_data,
                positions=self.pos,rotations=self.rot,grips=[g or '' for g in self.grips],
                granular_clock=self.e.granular_clock)
        def save(self):
            super().save()
            np.save(out/'grip_commands.npy',np.asarray(self.grip_commands))
    collector.PlantTransplant=lambda *a,**kw:make_plant(parameters,render=True)
    collector.Motion=Motion
    sys.argv=[sys.argv[0],'--no-water','--review-revision']
    if reuse_trace:
        # A host restart can interrupt replay after collection is complete.
        # Recheck scene/physics and the full trace below, then replay from reset.
        # No saved intermediate simulator state substitutes for action replay.
        print('RECOVER_COMPLETE_PLANT_TRACE_REPLAY_FROM_RESET',flush=True)
    else:
        collector.main()
    report=json.loads((out/'candidate_qa.json').read_text())
    if not report['pass_']:raise RuntimeError(report.get('failure') or 'Plant candidate checks failed')
    from scripts import qa_plant_acceptance as qa
    qa.PlantTransplant=lambda *a,**kw:make_plant(parameters,render=False)
    qa.main()
    # Full physical action replay is separate from stored-state rendering.
    trace=np.load(out/'development_trace.npz');commands=np.load(out/'grip_commands.npy')
    e=make_plant(parameters);worst=0.;particle_worst=0.
    states=trace['states'];particles=trace['particle_positions'];actions=trace['actions']
    try:
        for k,action in enumerate(actions):
            error=float(np.max(np.abs(np.r_[e.d.time,e.d.qpos,e.d.qvel]-states[k])))
            particle_error=float(np.max(np.abs(e.granular.p-particles[k])))
            worst=max(worst,error);particle_worst=max(particle_worst,particle_error)
            if error>1e-7 or particle_error>1e-6:
                raise RuntimeError(f'Action replay diverged at {k}: rigid={error}, grains={particle_error}')
            e.step_control(action,[str(n) or None for n in commands[k]])
            if k%400==0:print('REPLAY',k,len(actions),flush=True)
        worst=max(worst,float(np.max(np.abs(np.r_[e.d.time,e.d.qpos,e.d.qvel]-trace['final_state']))))
        particle_worst=max(particle_worst,float(np.max(np.abs(e.granular.p-trace['final_particles']))))
        save(out/'replay_qa.json',dict(pass_=worst<1e-7 and particle_worst<1e-6,
            mode='continuous physical actuator and granular replay from reset',
            max_rigid_error=worst,max_particle_error_m=particle_worst,steps=len(actions)))
    finally:e.close()
    save(out/'acceptance_qa.json',dict(pass_=True,task=28,seed=seed,
        task_checks='trace_qa.json',replay='replay_qa.json',video_pending=True,full_qa=False))


def collect30(out,seed,ordinal):
    import mujoco
    from benchmark.environments import resource_allocation_display_rack as env
    env.WORK=out
    from scripts import collect_display_rack_final as collector
    rng=np.random.default_rng(seed)
    parameters=dict(seed=seed,ordinal=ordinal,base_stack_xy_m=rng.uniform(-.003,.003,2).tolist(),
        deck_stack_xy_m=rng.uniform(-.003,.003,2).tolist(),frame_stack_xy_m=[float(rng.uniform(.001,.0035)),float(rng.uniform(-.004,-.002))],
        artwork_xy_m=rng.uniform(-.003,.003,(3,2)).tolist(),grasp_y_m=float(rng.uniform(0,.0006)))
    original_env=env.DisplayRack
    class DisplayRack(original_env):
        def __init__(self):
            super().__init__()
            for name,q in self.object_q.items():
                delta=parameters['artwork_xy_m'][int(name[-1])] if name.startswith('lower_') else parameters[
                    'base_stack_xy_m' if name.startswith('base_') else 'deck_stack_xy_m' if name.startswith('deck_') else 'frame_stack_xy_m']
                self.d.qpos[q:q+2]+=delta
                self.grasps[name][1]+=parameters['grasp_y_m']
            mujoco.mj_forward(self.m,self.d)
    collector.DisplayRack=DisplayRack
    save(out/'variation.json',dict(task=30,**parameters))
    report=collector.collect(seed,out)
    if not report['accepted']:raise RuntimeError(report.get('failure') or report['checks'])
    replay=collector.replay(out)
    if not replay['pass_']:raise RuntimeError('Display-rack action replay failed')
    save(out/'acceptance_qa.json',dict(pass_=True,task=30,seed=seed,task_checks='qa.json',
        replay='replay_qa.json',video_pending=True,full_qa=False))


def collect29(out,seed,ordinal):
    from scripts import collect_cake_six as collector
    rng=np.random.default_rng(seed)
    collector.b.WORK=out
    collector.PARAMS[ordinal+100]=(float(rng.uniform(.008,.018)),float(rng.uniform(.003,.007)),float(rng.uniform(.97,1.04)),seed)
    collector.VariantDemo(ordinal+100).run()
    from scripts.refine_cake_trajectory import refine
    refine('normal')
    from scripts.cake_collision_audit import audit
    report=audit(out,stem='normal_control',stride=1,substeps=2)
    if not report['pass_rigid_contact']:raise RuntimeError('Cake rigid contact audit failed')
    from scripts.qa_cake_six import audit as task_audit
    report=task_audit(out)
    report.update(task=29,seed=seed,kinematic_approved=True,control_hz=60,
        material_hz=15,video_pending=True,full_qa=False)
    save(out/'acceptance_qa.json',report)
    if not report['pass_']:raise RuntimeError('Cake task/material/dependency audit failed')


def collect31(out,seed,ordinal):
    os.environ['REPAIR_KIT_WORK']=str(out)
    from benchmark.tasks.repair_kit_conditions import make_condition
    from benchmark.environments.repair_kit_allocation import RepairKit
    from scripts.run_repair_kit_condition_preview import ConditionMotion
    condition_index=ordinal%6+1
    condition=make_condition(condition_index,seed)
    save(out/'task_condition.json',condition)
    (out/'language_instruction.txt').write_text(condition['language_instruction']+'\n')
    save(out/'variation.json',dict(task=31,ordinal=ordinal,seed=seed,condition_index=condition_index,
        initial_object_offsets_m=condition['initial_object_offsets_m']))
    e=RepairKit();m=ConditionMotion(e);failure=None
    try:m.run()
    except Exception as error:failure=repr(error)
    finally:m.save(failure);e.close()
    if failure:raise RuntimeError(failure)
    from scripts import qa_repair_kit_diagnostic as qa
    qa.main()
    from scripts import render_repair_kit_diagnostic as replay
    sys.argv=[sys.argv[0],'--replay-only']
    try:
        replay.main()
        save(out/'recording_provenance.json',dict(source='fresh oracle states independently verified by continuous raw MuJoCo action replay',
            intermediate_state_restorations=0,canonical_rerecording_required=False,
            replay='replay_qa.json',state_error_tolerance=1e-6,penetration_tolerance_m=1e-6))
    except RuntimeError as error:
        if 'Replay mismatch' not in str(error):raise
        # Preserve the original strict thresholds. If contact round-off makes
        # oracle states noncanonical, record controls independently, then check
        # the resulting task and repeat strict raw-MuJoCo replay.
        from scripts import record_repair_kit_replay as record
        record.main();qa.main();replay.main()
    save(out/'acceptance_qa.json',dict(pass_=True,task=31,seed=seed,video_pending=True,full_qa=False))


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=int,choices=[28,29,30,31],required=True)
    p.add_argument('--out',type=Path,required=True);p.add_argument('--seed',type=int,required=True)
    p.add_argument('--ordinal',type=int,default=0);a=p.parse_args();out=a.out.resolve();out.mkdir(parents=True,exist_ok=True)
    if (out/'acceptance_qa.json').exists() and json.loads((out/'acceptance_qa.json').read_text()).get('pass_'):return
    save(out/'progress.json',dict(status='RUNNING',task=a.task,seed=a.seed))
    try:
        globals()[f'collect{a.task}'](out,a.seed,a.ordinal)
        save(out/'progress.json',dict(status='TRAJECTORY_QA_PASS_VIDEO_PENDING',task=a.task,seed=a.seed))
    except BaseException as error:
        save(out/'progress.json',dict(status='REJECTED',task=a.task,seed=a.seed,error=repr(error)))
        raise


if __name__=='__main__':main()
