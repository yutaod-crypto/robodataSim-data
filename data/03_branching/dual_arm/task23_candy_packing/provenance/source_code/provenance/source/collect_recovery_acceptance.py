"""Fresh recovery-group candidates using approved revisions and original QA."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import traceback
import xml.etree.ElementTree as ET

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / 'scripts')]
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('MUJOCO_GL', 'egl')
import mujoco
import numpy as np


def save(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2,
        default=lambda x: x.tolist() if hasattr(x, 'tolist') else str(x)) + '\n')


def collect21(out, seed, ordinal):
    from benchmark.environments.branch_table_cleaning_v3 import TableCleaning
    from scripts.collect_table_cleaning_five import Motion as Base
    from scripts.table_cleaning_process_v3 import SurfaceProcess
    from scripts.table_cleaning_validation import validate
    rng = np.random.default_rng(seed)
    condition = dict(id=f'recovery_{seed}', edge_seed=seed,
        first=dict(size_x=float(rng.uniform(.99, 1.015)), size_y=float(rng.uniform(.99, 1.01)),
                   dx=float(rng.uniform(-.003, .003)), dy=float(rng.uniform(-.0015, .0015))),
        second=dict(size_x=float(rng.uniform(.99, 1.015)), size_y=float(rng.uniform(.99, 1.02)),
                    dx=float(rng.uniform(-.004, .004)), dy=float(rng.uniform(-.003, .003)),
                    hardness=float(rng.uniform(.997, 1.))))
    wipe_dy = float(rng.uniform(-.0015, .0015))
    class Motion(Base):
        def wipe(self, name, arm, y, x0, x1, label, duration=4.):
            return super().wipe(name, arm, y + wipe_dy, x0, x1, label, duration)
    save(out/'variation.json', dict(task=21, seed=seed, ordinal=ordinal,
        initial_surface=condition, wipe_lateral_offset_m=wipe_dy,
        unchanged='A/B/E then C/D/E; arm roles, tools, quantities and process waits'))
    e = TableCleaning(condition); motion = Motion(e, out, condition); failure = None
    try:
        motion.run()
    except Exception as error:
        failure = repr(error); traceback.print_exc()
    finally:
        motion.save(failure); e.close()
    if failure:
        raise RuntimeError(failure)
    camera = json.loads((ROOT/'outputs/portable/21.branch_table_cleaning/camera_rig.json').read_text())
    save(out/'camera_rig.json', camera.get('review', camera))
    z = dict(np.load(out/'trajectory.npz'))
    notes = json.loads((out/'preview_notes.json').read_text())
    qa = validate(mujoco.MjModel.from_xml_path(str(out/'scene.xml')), z, notes, SurfaceProcess)
    qa['initial_surface_hash'] = hashlib.sha256(z['surfaces'][0].tobytes()).hexdigest()
    qa['initial_state_hash'] = hashlib.sha256(z['states'][0].tobytes()).hexdigest()
    return qa


def collect22(out, seed, ordinal):
    from benchmark.environments.table_edge_lamp_dynamics import EdgeLamp
    from scripts.run_table_edge_lamp import Motion
    from scripts.table_edge_lamp_validation import validate
    rng = np.random.default_rng(seed)
    # Whole/half-turn neighborhoods keep the existing side approach reachable;
    # arbitrary intermediate handle azimuths can exceed this robot's reach.
    center = (8., 9., 10., 10.5, 11., 12.)[(seed-1) % 6]
    required = float(rng.uniform(max(8.,center-.02), min(12.,center+.02)))
    approved = json.loads((ROOT/'outputs/recovery_revision_20261028/task22_v1/preview_notes.json').read_text())
    pose = np.asarray(approved['revision']['initial_lamp_pose'])
    e = EdgeLamp(out/'assets', required_turns=required)
    jid = e.m.joint('lamp_free').id
    q = e.m.jnt_qposadr[jid]; v = e.m.jnt_dofadr[jid]
    e.d.qpos[q:q+7] = pose; e.d.qvel[v:v+6] = 0.
    tree = ET.fromstring(e.xml); body = tree.find(".//body[@name='lamp']")
    body.set('pos', ' '.join(map(str, pose[:3])))
    body.set('quat', ' '.join(map(str, pose[3:])))
    e.xml = ET.tostring(tree, encoding='unicode')
    # Execute the exact model represented by the exported revised XML.
    # A free-body reset must not leave compiler-derived reference fields
    # from the unrevised scene in the live model.
    original_qpos = e.d.qpos.copy(); original_qvel = e.d.qvel.copy(); original_ctrl = e.d.ctrl.copy()
    e.m = mujoco.MjModel.from_xml_string(e.xml)
    e.d = mujoco.MjData(e.m); e.ikd = mujoco.MjData(e.m)
    e.d.qpos[:] = original_qpos; e.d.qvel[:] = original_qvel; e.d.ctrl[:] = original_ctrl
    mujoco.mj_forward(e.m, e.d); e.ikd.qpos[:] = e.d.qpos
    save(out/'variation.json', dict(task=22, seed=seed, ordinal=ordinal,
        required_turns_environment_only=required, initial_lamp_pose=pose,
        unchanged='supported lamp pose, clamp force test, roles and direct local continuation'))
    motion = Motion(e, out); failure = None
    try:
        motion.run(None)
    except Exception as error:
        failure = repr(error); traceback.print_exc()
    finally:
        motion.save(failure); e.close()
    if failure:
        raise RuntimeError(failure)
    notes = json.loads((out/'preview_notes.json').read_text())
    notes['revision'] = approved['revision']
    notes['condition']['only_initial_screw_hinge_and_slide_changed'] = False
    notes['condition']['supported_lamp_revision_and_initial_screw_opening_only'] = True
    save(out/'preview_notes.json', notes)
    z = dict(np.load(out/'trajectory.npz'))
    return validate(mujoco.MjModel.from_xml_path(str(out/'scene.xml')), z, notes)


def loaded_variant(actions, phases, runtime, seed, repair=None):
    from scipy.spatial.transform import Rotation
    result = actions.copy(); rng = np.random.default_rng(seed)
    records = []; ik = mujoco.MjData(runtime.m); e = runtime
    for jar in range(4):
        for suffix, arm in [('lift_detached_lid', 0), ('lift_reclosed_jar', 1)]:
            label = f'jar{jar}_{suffix}'; indices = np.flatnonzero(phases == label)
            shift = rng.uniform([-.003, -.003, -.0015], [.003, .003, .002])
            if seed == 0:
                shift[:] = 0.
            for k, i in enumerate(indices):
                envelope = np.sin(np.pi*k/(len(indices)-1))**2
                if envelope < 1e-10:
                    continue
                ik.qpos[:] = e.d.qpos
                for a in (0, 1):
                    ik.qpos[e.robot_q[a]] = actions[i, e.robot_act[a]]
                mujoco.mj_forward(e.m, ik)
                site = e.eef[arm]; target = ik.site_xpos[site].copy() + envelope*shift
                rotation = ik.site_xmat[site].reshape(3, 3).copy()
                for _ in range(10):
                    jp = np.zeros((3, e.m.nv)); jr = np.zeros_like(jp)
                    mujoco.mj_jacSite(e.m, ik, jp, jr, site)
                    error = np.r_[target-ik.site_xpos[site], Rotation.from_matrix(
                        rotation@ik.site_xmat[site].reshape(3, 3).T).as_rotvec()]
                    if np.linalg.norm(error) < 1e-7:
                        break
                    jac = np.vstack([jp[:, e.robot_v[arm]], jr[:, e.robot_v[arm]]])
                    delta = jac.T@np.linalg.solve(jac@jac.T+np.eye(6)*1e-6, error)
                    ik.qpos[e.robot_q[arm]] += np.clip(delta, -.02, .02)
                    mujoco.mj_forward(e.m, ik)
                result[i, e.robot_act[arm]] = ik.qpos[e.robot_q[arm]]
            records.append(dict(phase=label, arm=arm, start=int(indices[0]),
                stop=int(indices[-1]+1), additional_loaded_path_offset_m=shift.tolist(),
                endpoints_and_gripper_commands_unchanged=True))
    return result, records


def reject_task23_near_copy(out):
    from scripts.collect_recovery_fifty import WORK,features,too_similar
    index=WORK/'task23/collection_index.json'
    if not index.exists():return None
    feature=features(23,out)
    accepted=json.loads(index.read_text())['accepted']
    matches=[x['demo_id'] for x in accepted if too_similar(23,feature,x['variation_features'])]
    if not matches:return None
    # Reject known duplicates before expensive replay. The ledger writer
    # still repeats its original deduplication check after full QA, so races
    # between candidates cannot admit a duplicate.
    return dict(pass_all=False,full_qa=False,failed_checks=['near_copy_of_meaningful_operation'],
        matching_accepted_demos=matches,variation_features=feature,replay_skipped_for_known_duplicate=True)


def collect23(out, seed, ordinal):
    from scripts.run_recovery_diagnostics import candy
    from scripts.qa_candy_air_assist import validate
    save(out/'variation.json', dict(task=23, seed=seed, ordinal=ordinal,
        surface_seed=0, initial_standard_approach_preserved=True,
        variation='Reachable occupied scoop lanes selected independently of remaining deficit; actual count selects branches',
        branch_quotas=None, initial_inventory=24, box_counts=[3,3,3]))
    candy(out, seed, 0, .9999, record_execution=True)
    duplicate=reject_task23_near_copy(out)
    if duplicate is not None:return duplicate
    z = np.load(out/'trajectory.npz')
    notes = json.loads((out/'preview_notes.json').read_text())
    qa, proprio = validate(out/'scene.xml', z['states'], z['actions'], z['final_state'],
        z['phases'], notes, execution=z)
    np.savez_compressed(out/'observations.npz', proprio=proprio)
    qa['pass_all'] = qa['pass_']
    qa['failed_checks'] = [k for k in ('task_success','dependency_success','physics_pass','finite','timing','no_spillage') if not qa[k]]
    return qa


def collect24(out, seed, ordinal):
    from scripts import collect_jam_silicone_ten as collector
    from scripts import align_jam_observations as aligner
    from scripts.jam_validation import validate
    from jam_portable_runtime import JamRuntime
    import shutil
    approved = ROOT/'outputs/recovery_revision_20261028/task24_v1'
    source = ROOT/'outputs/recovery_acceptance_20261028/task24_source'
    source.mkdir(parents=True, exist_ok=True)
    if not (source/'trajectory.npz').exists():
        # The locally generated diagnostic serialized phase strings as object
        # arrays. Normalize this trusted source once for pickle-free consumers.
        original = np.load(approved/'trajectory.npz', allow_pickle=True)
        arrays = {k:original[k] for k in original.files}
        arrays['phases'] = arrays['phases'].astype(str)
        np.savez_compressed(source/'trajectory.npz', **arrays)
        for name in ('scene.xml', 'camera_rig.json'):
            shutil.copy2(approved/name, source/name)
    initial = np.load(source/'trajectory.npz')
    class Runtime(JamRuntime):
        def __init__(self, scene, state):
            super().__init__(scene, state, omitted_objects=('base_mat', 'grip_pad'))
            self.m.eq_data[:] = initial['initial_eq_data']
            mujoco.mj_setState(self.m, self.d, initial['initial_integration'],
                              mujoco.mjtState.mjSTATE_INTEGRATION)
            warm = self.d.qacc_warmstart.copy()
            mujoco.mj_forward(self.m, self.d); self.d.qacc_warmstart[:] = warm
    collector.JamRuntime = Runtime
    collector.action_variant = loaded_variant
    aligner.JamRuntime = Runtime
    collector.collect(source, out, seed)
    aligner.align(out)
    z = dict(np.load(out/'trajectory.npz'))
    notes = json.loads((out/'collection.json').read_text())
    save(out/'variation.json', dict(task=24, seed=seed, ordinal=ordinal,
        removed_objects=['base_mat', 'grip_pad'], loaded_paths=notes['variation'],
        unchanged='four jar order, recovery branches, functional tools, roles and critical contact commands'))
    qa = validate(z, notes)
    save(out/'task_qa.json', qa)
    if not qa['pass_all']:
        return qa
    e = Runtime(out/'scene.xml', z['states'][0])
    peak = material_peak = parcel_peak = 0.; thread_match = True
    for i, action in enumerate(z['actions']):
        e.select(int(z['phases'][i][3]))
        peak = max(peak, float(np.max(abs(e.snapshot()-z['states'][i]))))
        material_peak = max(material_peak, float(np.max(abs(
            np.c_[e.flow.stock, e.flow.pending, e.flow.emitted]-z['material'][i]))))
        if len(e.flow.p):
            parcel_peak = max(parcel_peak, float(np.max(abs(e.flow.p-z['parcels'][i,:len(e.flow.p)]))))
        thread_match &= bool(np.array_equal(e.engaged_all, z['thread_states'][i,:,0]))
        if peak > 1e-6 or material_peak > 1e-6 or not thread_match:
            raise RuntimeError(f'Continuous jam replay divergence at {i}: {peak}, {material_peak}')
        e.step_control(action)
        if i % 1000 == 0:
            print('REPLAY', i, len(z['actions']), peak, flush=True)
    terminal = float(np.max(abs(e.snapshot()-z['final_state'])))
    replay = dict(pass_all=peak<1e-8 and material_peak<1e-8 and parcel_peak<2e-7
        and terminal<1e-8 and thread_match and not np.any(e.d.warning.number),
        max_state_error=peak, max_material_error_ml=material_peak,
        max_float32_parcel_error_m=parcel_peak, terminal_state_error=terminal,
        continuous=True, intermediate_state_resets=0, steps=len(z['actions']))
    save(out/'replay_qa.json', replay)
    qa.update(replay=replay, pass_all=qa['pass_all'] and replay['pass_all'],
        initial_state_hash=hashlib.sha256(z['states'][0].tobytes()).hexdigest())
    return qa


def validate_existing(task, out):
    """Resume post-collection QA after interruption, preserving saved actions."""
    z=dict(np.load(out/'trajectory.npz'))
    notes=json.loads((out/('collection.json' if task==24 else 'preview_notes.json')).read_text())
    if notes.get('failure'):
        raise RuntimeError('Cannot resume QA for an incomplete rollout')
    if task==21:
        from scripts.table_cleaning_process_v3 import SurfaceProcess
        from scripts.table_cleaning_validation import validate
        qa=validate(mujoco.MjModel.from_xml_path(str(out/'scene.xml')),z,notes,SurfaceProcess)
    elif task==22:
        from scripts.table_edge_lamp_validation import validate
        qa=validate(mujoco.MjModel.from_xml_path(str(out/'scene.xml')),z,notes)
    elif task==23:
        from scripts.qa_candy_air_assist import validate
        qa,proprio=validate(out/'scene.xml',z['states'],z['actions'],z['final_state'],z['phases'],notes,execution=z)
        np.savez_compressed(out/'observations.npz',proprio=proprio)
        qa['pass_all']=qa['pass_']
    else:
        from scripts.jam_validation import validate
        from scripts.recovery_portable_replay import replay_jam
        assert notes['completed_full_rollout'] and 'observation_alignment' in notes
        qa=validate(z,notes)
        if qa['pass_all']:
            replay=replay_jam(out/'scene.xml',z,notes);save(out/'replay_qa.json',replay)
            qa.update(replay=replay,pass_all=qa['pass_all'] and replay['pass_all'])
    qa['initial_state_hash']=hashlib.sha256(z['states'][0].tobytes()).hexdigest()
    qa['qa_resumed_from_saved_complete_rollout']=True
    return qa


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--task', type=int, choices=[21, 22, 23, 24], required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--ordinal', type=int, required=True)
    parser.add_argument('--out', type=Path, required=True)
    parser.add_argument('--validate-existing', action='store_true')
    args = parser.parse_args(); args.out.mkdir(parents=True, exist_ok=True)
    if not args.validate_existing:
        import shutil
        snapshot=args.out/'source_at_launch/scripts';snapshot.mkdir(parents=True,exist_ok=True)
        for name in ('collect_recovery_acceptance.py','run_recovery_diagnostics.py','qa_candy_air_assist.py'):
            shutil.copy2(ROOT/'scripts'/name,snapshot/name)
    try:
        qa = validate_existing(args.task,args.out) if args.validate_existing else globals()[f'collect{args.task}'](args.out, args.seed, args.ordinal)
        qa.update(task=args.task, seed=args.seed, user_approved_group_video=True,
                  individual_episode_user_reviewed=False, video_pending=True, full_qa=False)
        qa.setdefault('failed_checks', [k for k,v in qa.get('checks',{}).items() if not v]
            + [k for k,v in qa.items() if isinstance(v,dict) and v.get('pass_all') is False])
        save(args.out/'acceptance_qa.json', qa)
        if not qa['pass_all']:
            raise RuntimeError(f'Candidate rejected: {qa["failed_checks"]}')
    except Exception as error:
        if not (args.out/'acceptance_qa.json').exists():
            save(args.out/'acceptance_qa.json', dict(pass_all=False, task=args.task,
                 failed_checks=['collector_or_replay_error'], failure=repr(error), full_qa=False))
        raise
    print('CANDIDATE_ACCEPTED_PHYSICS', args.task, args.seed, flush=True)


if __name__ == '__main__':
    main()
