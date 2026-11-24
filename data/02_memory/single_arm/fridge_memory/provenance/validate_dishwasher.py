"""Check source fidelity, complete video timelines, and official loader access."""
import argparse
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.environ.setdefault('HF_HOME', str(ROOT / '.cache/huggingface'))
os.environ.setdefault('HF_HUB_OFFLINE', '1')

import av
import h5py
import numpy as np
import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from cameras import CAMERAS, FPS, HEIGHT, WIDTH


def validate(source, root):
    root = Path(root)
    manifest = json.loads((root / 'provenance/conversion.json').read_text())
    dataset = LeRobotDataset(manifest.get('repo_id', 'local/dishwasher_three_view'), root=root, video_backend='pyav')
    arrays = pq.read_table(sorted((root / 'data').rglob('*.parquet'))).to_pydict()
    expected_total = sum(ep['frames'] for ep in manifest['episodes'])
    assert len(dataset) == expected_total
    assert dataset.num_episodes == len(manifest['episodes'])
    assert dataset.fps == FPS
    video_keys = ['observation.images.' + c for c in CAMERAS]
    assert set(dataset.meta.video_keys) == set(video_keys)
    start = 0
    sampled_frames = []
    expected_videos = {}
    expected_video_queries = {}
    with h5py.File(source) as f:
        for episode_index, ep in enumerate(manifest['episodes']):
            n = ep['frames']
            stop = start + n
            g = f['data'][ep['source_demo']]
            states = g['states'][:n]
            import mujoco
            model = mujoco.MjModel.from_xml_string(g.attrs.get('model_file', g.attrs.get('model_xml')))
            nq = model.nq
            np.testing.assert_array_equal(np.array(arrays['action'][start:stop], dtype=np.float32),
                                          g['actions'][:n].astype(np.float32))
            np.testing.assert_array_equal(np.array(arrays['observation.state'][start:stop], dtype=np.float32),
                                          states[:, 1 + np.array(ep['qpos_indices'])].astype(np.float32))
            np.testing.assert_array_equal(np.array(arrays['observation.velocity'][start:stop], dtype=np.float32),
                                          states[:, 1 + nq + np.array(ep['qvel_indices'])].astype(np.float32))
            # LeRobot stores timestamps as float32. Beyond 512 seconds its
            # rounding error can exceed 20 microseconds. Require the exact
            # representable timestamp, rather than relaxing timeline alignment.
            np.testing.assert_array_equal(
                arrays['timestamp'][start:stop],
                (np.arange(n, dtype=np.float64) / FPS).astype(np.float32),
            )
            np.testing.assert_array_equal(arrays['frame_index'][start:stop], np.arange(n))
            np.testing.assert_array_equal(arrays['episode_index'][start:stop], np.full(n, episode_index))
            instruction = ep.get('instruction', manifest.get('instruction'))
            task_indices = set(arrays['task_index'][start:stop])
            assert len(task_indices) == 1 and None not in task_indices
            metadata = dataset.meta.episodes[episode_index]
            for key in video_keys:
                path = root / dataset.meta.get_video_file_path(episode_index, key)
                expected_videos[path] = expected_videos.get(path, 0) + n
                offset = metadata[f'videos/{key}/from_timestamp']
                queries = (offset + np.asarray(arrays['timestamp'][start:stop], dtype=np.float64)).astype(np.float32)
                expected_video_queries.setdefault(path, []).append(queries)
                if manifest.get('video_packaging') == 'one_episode_per_file_zero_offset':
                    assert offset == 0 and expected_videos[path] == n
                duration = metadata[f'videos/{key}/to_timestamp'] - metadata[f'videos/{key}/from_timestamp']
                assert abs(duration - n / FPS) < 1e-4
            for local in sorted(set([0, n // 2, n - 1])):
                sample = dataset[start + local]
                assert sample['task']
                if instruction is not None:
                    assert sample['task'] == instruction
                for key in video_keys:
                    image = sample[key]
                    assert tuple(image.shape) == (3, HEIGHT, WIDTH)
                    assert bool(image.isfinite().all()) and 0 <= image.min() <= image.max() <= 1
                sampled_frames.append(start + local)
            start = stop
            if (episode_index + 1) % 10 == 0:
                print(f'Validated source arrays and sampled loading: {episode_index + 1}/{len(manifest["episodes"])} episodes', flush=True)
    decoded_frames = 0
    for video_number, (path, expected) in enumerate(expected_videos.items(), 1):
        queries = np.concatenate(expected_video_queries[path])
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            assert stream.width == WIDTH and stream.height == HEIGHT
            assert float(stream.average_rate) == FPS
            count = 0
            first_time = None
            for frame in container.decode(stream):
                if first_time is None:
                    first_time = float(frame.pts * frame.time_base)
                assert abs(float(frame.pts * frame.time_base) - first_time - count / FPS) < 1e-4
                # Match the official PyAV loader's float32 comparison for EVERY
                # frame, including unsampled times inside concatenated videos.
                error = abs(float(np.float32(float(frame.pts * frame.time_base))) - float(queries[count]))
                assert error < dataset.tolerance_s, (path, count, error, dataset.tolerance_s)
                count += 1
            assert count == expected, (path, count, expected)
            decoded_frames += count
        if video_number % 15 == 0:
            print(f'Validated video timelines: {video_number}/{len(expected_videos)} files; {decoded_frames} frames', flush=True)
    from torch.utils.data import DataLoader, Subset
    batch = next(iter(DataLoader(Subset(dataset, sampled_frames[:2]), batch_size=2, num_workers=0)))
    action_dim = dataset.features['action']['shape'][0]
    assert tuple(batch['action'].shape) == (2, action_dim)
    assert tuple(batch['observation.state'].shape) == (2, 9)
    stats = json.loads((root / 'meta/stats.json').read_text())
    for feature in stats.values():
        for value in feature.values():
            assert np.isfinite(np.array(value)).all()
    return dict(passed=True, diagnostic=manifest['diagnostic'], episodes=dataset.num_episodes, action_dimension=action_dim,
                frames=len(dataset), fps=FPS, cameras=CAMERAS, resolution=[WIDTH, HEIGHT],
                source_actions_match_float32=True, source_joint_states_match_float32=True,
                pre_action_alignment=True, decoded_video_frames=decoded_frames,
                official_loader_sampled_indices=sampled_frames, dataloader_batch_passed=True,
                finite_stats=True, all_frame_loader_timestamp_check=True,
                policy_training_tested=False, robot_deployment_tested=False)


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--root', type=Path, required=True)
    p.add_argument('--write-report', action='store_true')
    args = p.parse_args()
    report = validate(args.source, args.root)
    if args.write_report:
        temporary = args.root / 'validation.tmp.json'
        temporary.write_text(json.dumps(report, indent=2) + '\n')
        temporary.replace(args.root / 'validation.json')
    print(json.dumps(report, indent=2))
