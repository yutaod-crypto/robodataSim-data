"""Validate one complete LeRobot episode, its five videos and source provenance."""
import argparse, hashlib, json
from pathlib import Path
import av, h5py, numpy as np, pyarrow.parquet as pq, torch
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import DataLoader

torch.set_num_threads(1)

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def validate(root):
    root = Path(root).resolve()
    info = json.loads((root / 'meta/info.json').read_text())
    conversion = json.loads((root / 'provenance/conversion.json').read_text())
    assert info['total_episodes'] == info['total_tasks'] == 1
    episodes = pq.read_table(root / 'meta/episodes/chunk-000/file-000.parquet').to_pylist()
    assert len(episodes) == 1
    ep = episodes[0]
    n = ep['length']
    assert n == info['total_frames'] and ep['dataset_from_index'] == 0 and ep['dataset_to_index'] == n
    data = pq.read_table(root / 'data/chunk-000/file-000.parquet').to_pydict()
    arrays = {k: np.asarray(v) for k, v in data.items()}
    assert len(list(root.glob('data/**/*.parquet'))) == 1
    assert np.all(arrays['episode_index'] == 0) and np.all(arrays['task_index'] == 0)
    np.testing.assert_array_equal(arrays['index'], np.arange(n))
    np.testing.assert_array_equal(arrays['frame_index'], np.arange(n))
    np.testing.assert_allclose(arrays['timestamp'], np.arange(n) / info['fps'], atol=3e-5, rtol=0)
    assert all(np.isfinite(a).all() for a in arrays.values())
    source = conversion['episodes'][0]
    numeric_checked = False
    source_path = Path(conversion['source_hdf5'])
    if source_path.exists():
        with h5py.File(source_path, 'r') as file:
            group = file['data'][source['source_demo']]
            states = group[source['source_state_key']][:n]
            expected = {'action': group['actions'][:], 'observation.source_proprio': group[source['source_proprio_key']][:],
                        'observation.state': states[:, np.asarray(source['qpos_indices']) + 1],
                        'observation.velocity': states[:, np.asarray(source['qvel_indices']) + 1 + source['nq']]}
            for key, value in expected.items():
                np.testing.assert_array_equal(arrays[key].astype(np.float32), value.astype(np.float32))
        numeric_checked = True
    videos = []
    for camera, record in source['videos'].items():
        path = root / f'videos/observation.images.{camera}/chunk-000/file-000.mp4'
        assert digest(path) == record['sha256']
        with av.open(str(path)) as container:
            stream = container.streams.video[0]
            assert (stream.width, stream.height, stream.frames) == (480, 360, n)
            assert float(stream.average_rate) == info['fps']
        videos.append({'camera': camera, 'sha256': record['sha256'], 'frames': n, 'resolution': [480, 360]})
    assert len(videos) == len(list(root.glob('videos/**/*.mp4'))) == 5
    dataset = LeRobotDataset('local/' + root.name, root=root, video_backend='pyav')
    assert len(dataset) == n
    for index in sorted({0, n // 2, n - 1}):
        sample = dataset[index]
        assert sample['task'] == ep['tasks'][0]
        for key in ['action', 'observation.state', 'observation.velocity', 'observation.source_proprio']:
            np.testing.assert_array_equal(sample[key].numpy(), arrays[key][index].astype(np.float32))
        for video in videos:
            image = sample['observation.images.' + video['camera']]
            assert tuple(image.shape) == (3, 360, 480) and torch.isfinite(image).all()
    batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
    assert batch['action'].shape == (2, info['features']['action']['shape'][0])
    stats = json.loads((root / 'meta/stats.json').read_text())
    for key, feature in info['features'].items():
        assert stats[key]['count'] == [16 if feature['dtype'] == 'video' else n]
        for name, value in stats[key].items():
            np.testing.assert_array_equal(value, ep[f'stats/{key}/{name}'])
    return {'status': 'PASS', 'format': 'LeRobot v3.0', 'loader_version': '0.4.4', 'episodes': 1,
            'frames': n, 'videos': videos, 'official_loader_frames_checked': [0, n // 2, n - 1],
            'source_numeric_exact_after_float32': numeric_checked, 'batch_shape': list(batch['action'].shape),
            'source_behavior_or_physics_rerun': False, 'full_video_decode_this_run': False,
            'source_collection_episodes': 50, 'selected_source_episode': source['source_demo']}

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    args = parser.parse_args()
    result = validate(args.root)
    (args.root / 'validation.json').write_text(json.dumps(result, indent=2) + '\n')
    print(args.root.name, 'PASS', result['frames'], flush=True)
