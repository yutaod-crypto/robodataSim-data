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

SOURCE = ROOT / 'custom_tasks/dishwasher/demonstrations/distributed_first_10/demo.hdf5'
OUTPUT = ROOT / 'exports/lerobot/01_conditional/dishwasher'
REPO_ID = 'local/dishwasher_three_view'
JOINTS = [f'robot0_joint{i}' for i in range(1, 8)] + [
    'gripper0_right_finger_joint1', 'gripper0_right_finger_joint2']
ACTION_NAMES = ['delta_x', 'delta_y', 'delta_z', 'delta_rot_x', 'delta_rot_y', 'delta_rot_z', 'gripper']
TASK = ('Extend the dishwasher rack, load the two large containers in the lower rack '
        'and the small container on the upper shelf, then retract the rack and close the door.')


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


def features():
    result = {
        'observation.state': {'dtype': 'float32', 'shape': (9,), 'names': JOINTS},
        'observation.velocity': {'dtype': 'float32', 'shape': (9,), 'names': JOINTS},
        'action': {'dtype': 'float32', 'shape': (7,), 'names': ACTION_NAMES},
    }
    for camera in CAMERAS:
        result['observation.images.' + camera] = {
            'dtype': 'video', 'shape': (HEIGHT, WIDTH, 3), 'names': ['height', 'width', 'channels']}
    return result


def convert_episode(job):
    source, key, destination, limit, signature = job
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
        terminal = group['terminal_state'][()].tolist()
        xml = group.attrs['model_file']
        seed = int(group.attrs['seed'])
        replay = json.loads(group.attrs['replay_validation'])
    assert len(states) == len(actions)
    np.testing.assert_allclose(np.diff(states[:, 0]), 1 / FPS, atol=1e-7, rtol=0)
    n = min(limit, len(actions)) if limit else len(actions)
    model = mujoco.MjModel.from_xml_string(augment_xml(xml))
    data = mujoco.MjData(model)
    qids = [int(model.joint(name).qposadr[0]) for name in JOINTS]
    vids = [int(model.joint(name).dofadr[0]) for name in JOINTS]
    option = mujoco.MjvOption()
    option.geomgroup[0] = 0  # Hide duplicate collision geoms, as in the approved preview.
    dataset = LeRobotDataset.create(
        REPO_ID, fps=FPS, features=features(), root=destination,
        robot_type='panda_robosuite_osc_pose', streaming_encoding=True,
        vcodec='h264', encoder_threads=1, video_backend='pyav')
    start = time.monotonic()
    try:
        with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
            for index in range(n):
                set_state(model, data, states[index])
                frame = {
                    'observation.state': data.qpos[qids].astype(np.float32),
                    'observation.velocity': data.qvel[vids].astype(np.float32),
                    'action': actions[index].astype(np.float32), 'task': TASK,
                }
                for camera in CAMERAS:
                    renderer.update_scene(data, camera=camera, scene_option=option)
                    frame['observation.images.' + camera] = renderer.render().copy()
                dataset.add_frame(frame)
                if (index + 1) % 100 == 0 or index + 1 == n:
                    write_json(destination / 'render_progress.json', {
                        'demo': key, 'frames': index + 1, 'total': n,
                        'seconds': round(time.monotonic() - start, 2)})
                    print(f'{key}: {index + 1}/{n}', flush=True)
        dataset.save_episode()
    finally:
        dataset.finalize()
    result = dict(signature=signature, source_demo=key, seed=seed, frames=n,
                  source_frames=len(actions), complete_trajectory=n == len(actions),
                  source_replay_validation=replay, terminal_state=terminal,
                  calibration=calibration(xml), qpos_indices=qids, qvel_indices=vids,
                  seconds=round(time.monotonic() - start, 2))
    write_json(done, result)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', type=Path, default=SOURCE)
    parser.add_argument('--output', type=Path, default=OUTPUT)
    parser.add_argument('--workers', type=int, default=6)
    parser.add_argument('--episodes', type=int, default=10)
    parser.add_argument('--limit-frames', type=int, default=0, help='Diagnostic only; never a complete demonstration')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; preserve it and choose a new output directory.')
    work = args.output.with_name(args.output.name + '_work')
    work.mkdir(parents=True, exist_ok=True)
    source_hash = digest(args.source)
    signature = hashlib.sha256(json.dumps({
        'source_sha256': source_hash, 'converter_sha256': digest(Path(__file__)),
        'cameras_sha256': digest(Path(__file__).with_name('cameras.py')),
        'limit': args.limit_frames, 'features': features(), 'fps': FPS,
    }, sort_keys=True).encode()).hexdigest()
    with h5py.File(args.source) as f:
        keys = sorted(f['data'], key=lambda k: int(k.split('_')[-1]))[:args.episodes]
        assert len(keys) == args.episodes
    jobs = [(str(args.source), key, str(work / key), args.limit_frames, signature) for key in keys]
    write_json(work / 'status.json', {'status': 'rendering', 'source': str(args.source), 'demos': keys})
    with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context('spawn')) as pool:
        results = list(pool.map(convert_episode, jobs))
    write_json(work / 'status.json', {'status': 'aggregating', 'completed_episodes': len(results)})
    from lerobot.datasets.aggregate import aggregate_datasets
    aggregate_datasets([REPO_ID] * len(keys), REPO_ID,
                       roots=[work / k for k in keys], aggr_root=args.output)
    provenance = args.output / 'provenance'
    provenance.mkdir()
    for filename in ['export_dishwasher.py', 'cameras.py', 'validate_dishwasher.py']:
        shutil.copy2(Path(__file__).with_name(filename), provenance / filename)
    shutil.copy2(ROOT / 'robosuite/controllers/config/robots/default_panda.json', provenance / 'controller.json')
    write_json(provenance / 'conversion.json', {
        'source': str(args.source.relative_to(ROOT)) if args.source.is_relative_to(ROOT) else str(args.source),
        'source_sha256': source_hash, 'signature': signature, 'fps': FPS,
        'lerobot_version': '0.4.4', 'mujoco_version': mujoco.__version__,
        'source_robosuite_version': '1.5.2', 'observation_alignment': 'pre-action',
        'diagnostic': bool(args.limit_frames), 'episodes': results,
    })
    from validate_dishwasher import validate
    report = validate(args.source, args.output)
    write_json(args.output / 'validation.json', report)
    write_json(work / 'status.json', {'status': 'validated', **report})
    print(json.dumps(report, indent=2), flush=True)


if __name__ == '__main__':
    main()
