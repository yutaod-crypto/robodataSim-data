"""Inspect, validate, or evaluate the frozen scene collection."""
import argparse
import importlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from .scene import SCORING_PROTOCOL, SCORING_PROFILES, PACKAGE, TASKS, CAMERAS, TestScene, digest, resolved_xml, verify_package


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def scenes(task=None):
    return [p for t in (TASKS if task is None else [task])
            for p in sorted((PACKAGE / 'scenes' / t).glob('scene_*'))]


def check_observation(obs):
    assert set(obs) == {'task', 'observation.state', 'observation.velocity',
                       *('observation.images.' + camera for camera in CAMERAS)}
    assert isinstance(obs['task'], str) and obs['task']
    for key in ('observation.state', 'observation.velocity'):
        assert obs[key].shape == (9,) and obs[key].dtype == np.float32
        assert np.isfinite(obs[key]).all()
    for camera in CAMERAS:
        value = obs['observation.images.' + camera]
        assert value.shape == (3, 360, 480) and value.dtype == np.float32
        assert np.isfinite(value).all() and 0 <= value.min() <= value.max() <= 1


def neutral(obs, task):
    """Diagnostic hold action, not a solution or a benchmark policy."""
    if task == 'filter_installation':
        return np.r_[obs['observation.state'][:7], -1.]
    return np.r_[np.zeros(6), -1.]


def validate(paths, output):
    verify_package()
    rows = []
    for path in paths:
        # Tests MuJoCo's native relative-path loader as well as the policy adapter.
        model = mujoco.MjModel.from_xml_path(str(path / 'scene.xml'))
        assert all(model.camera(c).id >= 0 for c in CAMERAS)
        with TestScene(path, max_steps=2, verify=False) as runner:
            obs, _ = runner.reset()
            check_observation(obs)
            state = runner.env.sim.get_state().flatten().copy()
            again, _ = runner.reset()
            for key in obs:
                np.testing.assert_array_equal(obs[key], again[key])
            np.testing.assert_array_equal(state, runner.env.sim.get_state().flatten())
            for invalid in (np.zeros(1), np.full(runner.record['action_dimension'], np.nan)):
                try:
                    runner.step(invalid)
                except ValueError:
                    pass
                else:
                    raise AssertionError('Invalid action accepted')
            for step in range(2):
                obs, _, terminated, truncated, _ = runner.step(neutral(obs, runner.record['task']))
                check_observation(obs)
                assert not terminated and truncated == (step == 1)
            try:
                runner.step(neutral(obs, runner.record['task']))
            except RuntimeError:
                pass
            else:
                raise AssertionError('Step budget not enforced')
            rows.append({'scene': str(path.relative_to(PACKAGE)), 'passed': True})
        print('VALIDATED', len(rows), path.parent.name, path.name, flush=True)
        save(output, {'scope': 'asset loading, reset, three cameras, actions and step limits; not task solutions',
                      'passed': len(rows) == len(paths), 'completed': len(rows),
                      'requested': len(paths), 'scenes': rows})


def evaluate(args):
    verify_package()
    if args.output.exists():
        raise FileExistsError('Choose a new results filename to preserve earlier attempts')
    module, symbol = args.policy.split(':', 1)
    factory = getattr(importlib.import_module(module), symbol)
    paths = scenes(args.task)
    rows = []
    report = {'protocol': 'development-final-state-v1',
              'scoring_protocol': SCORING_PROTOCOL, 'scoring_profile': SCORING_PROFILES[args.task], 'max_steps': args.max_steps,
              'control_hz': 20, 'policy_factory': args.policy,
              'package_manifest_sha256': digest(PACKAGE / 'manifest.json'),
              'requested_scenes': len(paths), 'human_review': 'pending',
              'scoring': 'success predicate true at the final step; ever-success reported separately; errors count as failures',
              'episodes': rows}
    for path in paths:
        row = {'scene': str(path.relative_to(PACKAGE)), 'final_success': False,
               'ever_success': False, 'steps': 0, 'stop_reason': 'error'}
        try:
            # A fresh policy instance per episode prevents hidden-state carryover.
            # The policy receives observation only: no seed, scene ID, or evaluator info.
            policy = factory()
            if not callable(policy):
                raise TypeError('Policy factory must return callable policy(observation)')
            with TestScene(path, max_steps=args.max_steps, verify=False) as runner:
                obs, _ = runner.reset()
                for _ in range(args.max_steps):
                    obs, _, _, truncated, info = runner.step(policy(obs))
                    row.update(steps=info['steps'], ever_success=info['ever_success'])
                    if truncated:
                        row.update(final_success=info['success'], stop_reason='step_budget')
                        break
        except Exception as error:
            row['error'] = f'{type(error).__name__}: {error}'
        rows.append(row)
        report['completed_scenes'] = len(rows)
        report['complete'] = len(rows) == len(paths)
        report['successful_scenes'] = sum(r['final_success'] for r in rows)
        report['success_rate_over_requested_scenes'] = report['successful_scenes'] / len(paths)
        save(args.output, report)
        print('EVALUATED', len(rows), '/', len(paths), path.name, row['stop_reason'], flush=True)


def view(path):
    import mujoco.viewer
    verify_package()
    model = mujoco.MjModel.from_xml_string(resolved_xml(path))
    data = mujoco.MjData(model)
    with np.load(path / 'initial_state.npz', allow_pickle=False) as archive:
        state = archive['state']
    data.time = state[0]
    data.qpos[:] = state[1:1 + model.nq]
    data.qvel[:] = state[1 + model.nq:1 + model.nq + model.nv]
    if model.na:
        data.act[:] = state[-model.na:]
    mujoco.mj_forward(model, data)
    with mujoco.viewer.launch_passive(model, data) as viewer:
        viewer.cam.lookat[:] = [0, 0, .95]
        viewer.cam.distance, viewer.cam.azimuth, viewer.cam.elevation = 2., 135, -35
        viewer.opt.geomgroup[0] = 0
        while viewer.is_running():
            viewer.sync()
            time.sleep(.03)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='command', required=True)
    commands.add_parser('list')
    commands.add_parser('verify')
    preview = commands.add_parser('view', help='Static initial-state viewer; physics does not advance')
    preview.add_argument('--scene', type=Path, required=True)
    check = commands.add_parser('validate')
    check.add_argument('--task', choices=TASKS)
    check.add_argument('--output', type=Path, required=True)
    evaluate_parser = commands.add_parser('evaluate')
    evaluate_parser.add_argument('--task', choices=TASKS, required=True)
    evaluate_parser.add_argument('--policy', required=True, help='importable_module:zero_argument_factory')
    evaluate_parser.add_argument('--max-steps', type=int, required=True)
    evaluate_parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    if args.command == 'list':
        for path in scenes():
            print(path.relative_to(PACKAGE))
    elif args.command == 'verify':
        print('Verified', len(verify_package()['files']), 'package files')
    elif args.command == 'view':
        view(args.scene.resolve())
    elif args.command == 'validate':
        validate(scenes(args.task), args.output)
    else:
        if args.max_steps < 1:
            parser.error('--max-steps must be positive')
        evaluate(args)


if __name__ == '__main__':
    main()
