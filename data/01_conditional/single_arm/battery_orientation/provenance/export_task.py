"""Convert recorded pre-action states to three-view LeRobot v3 data, without stepping physics."""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import time

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
os.environ.setdefault('LP_NUM_THREADS', '1')
os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import h5py
import mujoco
import numpy as np
from cameras import CAMERAS, FPS, HEIGHT, WIDTH, augment_xml, calibration, set_state
from category_one import TASKS, controller, replay_evidence
from expansion_registry import TASKS as EXPANSION_TASKS, DYNAMIC
for _name, _spec in EXPANSION_TASKS.items():
    TASKS.setdefault(_name, _spec)

OUTPUT = ROOT / 'exports/lerobot/01_conditional/dishwasher'
JOINTS = [f'robot0_joint{i}' for i in range(1, 8)] + [
    'gripper0_right_finger_joint1', 'gripper0_right_finger_joint2']
ACTION_NAMES = ['delta_x', 'delta_y', 'delta_z', 'delta_rot_x', 'delta_rot_y', 'delta_rot_z', 'gripper']


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2) + '\n')
    temporary.replace(path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def default_work_directory(output):
    """Keep conversion caches outside the category's finished task folders."""
    output = Path(output).resolve()
    export_root = ROOT / 'exports/lerobot'
    if output.is_relative_to(export_root):
        return export_root / '_work' / output.relative_to(export_root)
    return output.parent / '.lerobot_work' / output.name


def features(task):
    action_names = JOINTS[:7] + ['gripper'] if TASKS[task]['control'] == 'joint_position' else ACTION_NAMES
    result = {
        'observation.state': {'dtype': 'float32', 'shape': (9,), 'names': JOINTS},
        'observation.velocity': {'dtype': 'float32', 'shape': (9,), 'names': JOINTS},
        'action': {'dtype': 'float32', 'shape': (len(action_names),), 'names': action_names},
    }
    for camera in CAMERAS:
        result['observation.images.' + camera] = {
            'dtype': 'video', 'shape': (HEIGHT, WIDTH, 3), 'names': ['height', 'width', 'channels']}
    return result


def convert_episode(job):
    source, key, destination, limit, signature, task, expansion, visual_root = job
    spec = EXPANSION_TASKS[task] if expansion else TASKS[task]
    destination = Path(destination)
    done = destination / 'conversion_complete.json'
    if done.exists():
        result = json.loads(done.read_text())
        if result['signature'] != signature:
            raise ValueError(f'Configuration changed; use a new work directory: {destination}')
        return result
    if destination.exists():
        # Only this converter's unfinished staging episode is replaceable.
        shutil.rmtree(destination)
    import torch
    from lerobot.datasets.lerobot_dataset import LeRobotDataset
    torch.set_num_threads(1)
    with h5py.File(source, 'r') as f:
        group = f['data'][key]
        states, actions = group['states'][()], group['actions'][()]
        terminal = group['terminal_state'][()].tolist() if 'terminal_state' in group else (states[-1].tolist() if len(states) == len(actions)+1 else None)
        xml = group.attrs.get('model_file', group.attrs.get('model_xml'))
        seed = int(group.attrs['seed']) if 'seed' in group.attrs else None
        if expansion:
            selection = json.loads((Path(source).parent / 'collection.json').read_text())['selected'][int(key.split('_')[-1])-1]
            assert selection.get('metric_success', False)
            assert str(group.attrs['source_path']) == selection['source']
            evidence = ROOT / selection['replay_evidence']
            replay = {'evidence_path': str(evidence.relative_to(ROOT)), 'report': json.loads(evidence.read_text())}
            seed = selection.get('seed', seed)
        else:
            replay = replay_evidence(task, group)
        human_review = str(group.attrs.get('human_review', f['data'].attrs.get('review_status', 'not_stored_in_source')))
        source_attempt = str(group.attrs.get('source_attempt', key))
        raw_variant = group.attrs.get('variant', 'null')
        try:
            variant = json.loads(raw_variant)
        except json.JSONDecodeError:
            variant = str(raw_variant)  # Older food recordings store a plain variant name.
        metric_success = bool(group.attrs.get('metric_success', group.attrs.get('success', False)))
        if expansion:
            source_attempt = selection['source_attempt']
            human_review = selection.get('human_review', human_review)
            metric_success = True
        instruction = spec['instruction']
    assert len(states) in (len(actions), len(actions)+1)
    states = states[:len(actions)]
    assert actions.shape[1] == features(task)['action']['shape'][0]
    np.testing.assert_allclose(np.diff(states[:, 0]), 1 / FPS, atol=1e-7, rtol=0)
    n = min(limit, len(actions)) if limit else len(actions)
    model = mujoco.MjModel.from_xml_string(augment_xml(xml))
    data = mujoco.MjData(model)
    from frame_visuals import FrameVisuals, set_recorded_state
    from recorded_renderer import RecordedRenderer
    from lossless_video import install_lossless_feed
    with h5py.File(source, 'r') as f:
        visuals = FrameVisuals(task, f['data'][key], model,
                              Path(visual_root) / (key + '.hdf5') if visual_root else None)
    qids = [int(model.joint(name).qposadr[0]) for name in JOINTS]
    vids = [int(model.joint(name).dofadr[0]) for name in JOINTS]
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0  # Hide duplicate collision geoms, as in the approved preview.
    dataset = LeRobotDataset.create(
        'local/' + task + '_three_view', fps=FPS, features=features(task), root=destination,
        robot_type='panda_robosuite_' + TASKS[task]['control'], streaming_encoding=True,
        vcodec='h264', encoder_threads=1, video_backend='pyav')
    install_lossless_feed(dataset)
    start = time.monotonic()
    try:
        with RecordedRenderer(model, height=HEIGHT, width=WIDTH) as renderer:
            for index in range(n):
                set_recorded_state(model, data, states[index])
                mesh_changed = visuals.apply(model, data, index)
                renderer.prepare(mesh_changed)
                if index == 0:
                    from OpenGL import GL
                    graphics_renderer = GL.glGetString(GL.GL_RENDERER).decode()
                    print(f'{task}/{key}: renderer={graphics_renderer}', flush=True)
                frame = {
                    'observation.state': data.qpos[qids].astype(np.float32),
                    'observation.velocity': data.qvel[vids].astype(np.float32),
                    'action': actions[index].astype(np.float32), 'task': instruction,
                }
                for camera in CAMERAS:
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    frame['observation.images.' + camera] = renderer.render().copy()
                dataset.add_frame(frame)
                if (index + 1) % 100 == 0 or index + 1 == n:
                    write_json(destination / 'render_progress.json', {
                        'demo': key, 'frames': index + 1, 'total': n,
                        'seconds': round(time.monotonic() - start, 2)})
                    print(f'{task}/{key}: {index + 1}/{n}', flush=True)
        dataset.save_episode()
    finally:
        dataset.finalize()
    result = dict(signature=signature, source_demo=key, seed=seed, frames=n, human_review=human_review,
                  source_attempt=source_attempt, variant=variant, source_metric_success=metric_success,
                  graphics_renderer=graphics_renderer,
                  source_frames=len(actions), complete_trajectory=n == len(actions),
                  source_replay_validation=replay, terminal_state=terminal,
                  instruction=instruction, visual_context='full-rate trace' if task in DYNAMIC else 'recorded state/auxiliary arrays',
                  calibration=calibration(xml), qpos_indices=qids, qvel_indices=vids,
                  seconds=round(time.monotonic() - start, 2))
    write_json(done, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', choices=TASKS, required=True)
    parser.add_argument('--source', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--work-dir', type=Path, help='Conversion intermediates; defaults outside the finished task list')
    parser.add_argument('--notes', help='Describe an explicitly supplied source collection in provenance')
    parser.add_argument('--expansion', action='store_true', help='Use the selected 50-episode source and language contract')
    parser.add_argument('--visual-root', type=Path, help='Full-rate baked visual context for resource-allocation tasks')
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--episodes', type=int)
    parser.add_argument('--limit-frames', type=int, default=0, help='Diagnostic only; never a complete demonstration')
    parser.add_argument('--defer-validation', action='store_true',
                        help='Leave output staged so a separate CPU validation worker can check it')
    args = parser.parse_args()
    spec = EXPANSION_TASKS[args.task] if args.expansion else TASKS[args.task]
    args.source = args.source or ROOT / spec['source']
    args.output = args.output or (ROOT / spec['output'] if 'output' in spec else OUTPUT.parent / args.task)
    args.episodes = args.episodes or spec['episodes']
    repo_id = 'local/' + args.task + '_three_view'
    if args.output.exists():
        parser.error('Output already exists; preserve it and choose a new output directory.')
    work = args.work_dir or default_work_directory(args.output)
    work.mkdir(parents=True, exist_ok=True)
    source_hash = digest(args.source)
    signature = hashlib.sha256(json.dumps({
        'source_sha256': source_hash, 'converter_sha256': digest(Path(__file__)),
        'cameras_sha256': digest(Path(__file__).with_name('cameras.py')),
        'registry_sha256': digest(Path(__file__).with_name('category_one.py')),
        'expansion_registry_sha256': digest(Path(__file__).with_name('expansion_registry.py')),
        'frame_visuals_sha256': digest(Path(__file__).with_name('frame_visuals.py')),
        'recorded_renderer_sha256': digest(Path(__file__).with_name('recorded_renderer.py')),
        'lossless_video_sha256': digest(Path(__file__).with_name('lossless_video.py')),
        'image_statistics_sha256': digest(Path(__file__).with_name('recompute_image_stats.py')),
        'expansion': args.expansion, 'instruction': spec['instruction'],
        'visual_signatures': {p.name: digest(p) for p in sorted(args.visual_root.glob('demo_*.hdf5'))} if args.visual_root else None,
        'limit': args.limit_frames, 'features': features(args.task), 'fps': FPS,
    }, sort_keys=True).encode()).hexdigest()
    with h5py.File(args.source) as f:
        keys = sorted(f['data'], key=lambda k: int(k.split('_')[-1]))[:args.episodes]
        assert len(keys) == args.episodes
        env_info_stored = 'env_info' in f['data'].attrs
        env_info = json.loads(f['data'].attrs['env_info']) if env_info_stored else {}
    jobs = [(str(args.source), key, str(work / key), args.limit_frames, signature, args.task,
             args.expansion, str(args.visual_root) if args.visual_root else None) for key in keys]
    write_json(work / 'status.json', {'status': 'rendering', 'source': str(args.source), 'demos': keys})
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(convert_episode, jobs))
    write_json(work / 'status.json', {'status': 'aggregating', 'completed_episodes': len(results)})
    from aggregate_episodes import aggregate_episodes
    aggregate_episodes(repo_id, [work / k for k in keys], args.output)
    # Avoid uint8 overflow in image variance; verify independent float64 reductions.
    from recompute_image_stats import recompute
    recompute(args.output)
    provenance = args.output / 'provenance'
    provenance.mkdir(exist_ok=True)
    for filename in ['export_task.py', 'aggregate_episodes.py', 'category_one.py', 'expansion_registry.py', 'frame_visuals.py', 'recorded_renderer.py', 'lossless_video.py', 'recompute_image_stats.py', 'cameras.py', 'validate_dishwasher.py']:
        shutil.copy2(Path(__file__).with_name(filename), provenance / filename)
    shutil.copy2(ROOT / 'custom_tasks/portable_tools/visual_trace.py', provenance / 'visual_trace.py')
    write_json(provenance / 'controller.json', controller(args.task, env_info))
    write_json(provenance / 'source_env_info.json', env_info)
    write_json(provenance / 'conversion.json', {
        'source': str(args.source.relative_to(ROOT)) if args.source.is_relative_to(ROOT) else str(args.source),
        'source_sha256': source_hash, 'signature': signature, 'fps': FPS,
        'task': args.task, 'repo_id': repo_id, 'task_notes': args.notes or spec['notes'],
        'action_semantics': spec['control'],
        'instruction': spec['instruction'], 'scene_descriptions_included': False,
        'video_packaging': 'one_episode_per_file_zero_offset',
        'video_encoding_policy': 'offline_blocking_no_frame_drop',
        'source_env_info_stored': env_info_stored,
        'lerobot_version': '0.4.4', 'mujoco_version': mujoco.__version__,
        'source_mujoco_version': spec.get('source_mujoco_version', 'not_recorded'),
        'source_robosuite_version': '1.5.2', 'observation_alignment': 'pre-action',
        'diagnostic': bool(args.limit_frames or (args.expansion and args.episodes != 50)), 'episodes': results,
    })
    if args.defer_validation:
        write_json(work / 'status.json', {'status': 'rendered_awaiting_validation', 'episodes': len(results)})
        print('RENDERED_AWAITING_VALIDATION', args.task, flush=True)
        return
    from validate_dishwasher import validate
    report = validate(args.source, args.output)
    write_json(args.output / 'validation.json', report)
    write_json(work / 'status.json', {'status': 'validated', **report})
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
