"""Validate aggregated LeRobot data, relocated loading and one ACT optimizer step."""
import argparse
import errno
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import warnings
import av
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import DataLoader
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.configs.types import FeatureType, PolicyFeature
from lerobot.policies.act.configuration_act import ACTConfig
from lerobot.policies.act.modeling_act import ACTPolicy
from lerobot.policies.act.processor_act import make_act_pre_post_processors

warnings.filterwarnings('ignore', category=UserWarning)
torch.set_num_threads(1)

def write(path, value):
    path.write_text(json.dumps(value, indent=2) + '\n')

def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as file:
        for block in iter(lambda: file.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def link_or_copy(source, destination):
    try:
        os.link(source, destination)
    except OSError as error:
        if error.errno != errno.EXDEV:
            raise
        shutil.copyfile(source, destination)

def validate(root, source=None):
    root = root.resolve()
    info = json.loads((root / 'meta/info.json').read_text())
    conversion = json.loads((root / 'provenance/conversion.json').read_text())
    episodes = pq.read_table(root / 'meta/episodes/chunk-000/file-000.parquet').to_pylist()
    numeric = pq.read_table(root / 'data/chunk-000/file-000.parquet')
    task_table = pq.read_table(root / 'meta/tasks.parquet').to_pylist()
    instructions = {row['task_index']: row['__index_level_0__'] for row in task_table}
    videos = [key for key, value in info['features'].items() if value['dtype'] == 'video']
    assert len(episodes) == info['total_episodes'] == 50
    assert len(numeric) == info['total_frames'] and len(videos) == 5
    assert len(list(root.glob('data/**/*.parquet'))) == 1
    assert len(list(root.glob('videos/**/*.mp4'))) == 250
    assert len(set(record['action_sha256_float32'] for record in conversion['episodes'])) == 50
    offset = 0
    hashes = []
    for index, (episode, record) in enumerate(zip(episodes, conversion['episodes'])):
        n = episode['length']
        assert episode['episode_index'] == index and episode['data/file_index'] == 0
        assert episode['dataset_from_index'] == offset and episode['dataset_to_index'] == offset + n
        rows = numeric.slice(offset, n)
        if source is not None:
            original = pq.read_table(source / f'data/chunk-000/file-{index:03d}.parquet')
            assert rows.equals(original), (index, 'Numeric values changed during aggregation')
        actions = np.asarray(rows['action'].to_pylist(), dtype=np.float32)
        assert hashlib.sha256(actions.tobytes()).hexdigest() == record['action_sha256_float32']
        np.testing.assert_array_equal(rows['index'].to_numpy(), np.arange(offset, offset + n))
        np.testing.assert_array_equal(rows['frame_index'].to_numpy(), np.arange(n))
        assert np.all(rows['episode_index'].to_numpy() == index)
        used_task_indices = set(rows['task_index'].to_pylist())
        assert used_task_indices <= instructions.keys()
        assert {instructions[i] for i in used_task_indices} == set(episode['tasks'])
        np.testing.assert_allclose(rows['timestamp'].to_numpy(), np.arange(n) / info['fps'], atol=3e-5, rtol=0)
        for key in videos:
            camera = key.removeprefix('observation.images.')
            path = root / f'videos/{key}/chunk-000/file-{index:03d}.mp4'
            assert episode[f'videos/{key}/file_index'] == index
            assert episode[f'videos/{key}/from_timestamp'] == 0
            assert abs(episode[f'videos/{key}/to_timestamp'] - n / info['fps']) < 1e-7
            sha = digest(path)
            assert sha == record['videos'][camera]['sha256'], path
            with av.open(str(path)) as container:
                stream = container.streams.video[0]
                assert (stream.width, stream.height, stream.frames) == (480, 360, n)
                assert float(stream.average_rate) == info['fps']
            hashes.append({'path': str(path.relative_to(root)), 'sha256': sha, 'bytes': path.stat().st_size})
        offset += n
    if source is not None:
        for name in ['meta/stats.json', 'meta/tasks.parquet']:
            assert (root / name).read_bytes() == (source / name).read_bytes(), name
    print(root.name, 'numeric and 250 video hashes/headers passed', flush=True)

    sampled = []
    # Independent directory: no symlink back to the original task or simulator is needed.
    with tempfile.TemporaryDirectory(prefix='lerobot-publication-') as temporary:
        relocated = Path(temporary) / root.name
        shutil.copytree(root, relocated, copy_function=link_or_copy)
        dataset = LeRobotDataset('local/' + root.name, root=relocated, video_backend='pyav', delta_timestamps={'action': [0.0, 1 / info['fps']]})
        assert len(dataset) == info['total_frames']
        for index, episode in enumerate(episodes):
            start, end = episode['dataset_from_index'], episode['dataset_to_index']
            for sample_index in sorted({start, (start + end - 1) // 2, end - 1}):
                sample = dataset[sample_index]
                assert int(sample['episode_index']) == index
                current = numeric.slice(sample_index, 1).to_pylist()[0]
                assert sample['task'] == instructions[current['task_index']]
                for key in ['observation.state', 'observation.velocity', 'observation.source_proprio']:
                    np.testing.assert_array_equal(sample[key].numpy(), np.asarray(current[key], dtype=np.float32))
                next_row = numeric.slice(min(sample_index + 1, end - 1), 1).to_pylist()[0]
                np.testing.assert_array_equal(sample['action'].numpy(), np.asarray([current['action'], next_row['action']], dtype=np.float32))
                assert sample['action_is_pad'].tolist() == [False, sample_index == end - 1]
                for key in videos:
                    image = sample[key]
                    assert image.shape == (3, 360, 480) and torch.isfinite(image).all()
                    assert float(image.min()) >= 0 and float(image.max()) <= 1
                sampled.append(sample_index)
            if (index + 1) % 10 == 0:
                print(root.name, f'{index + 1}/50 relocated episodes passed', flush=True)
        batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
        assert batch['action'].shape == (2, 2, info['features']['action']['shape'][0])
        portability = {'passed': True, 'episodes': 50, 'frames': len(dataset), 'sampled_indices': sampled,
                       'relocated_outside_repository': True, 'original_simulator_not_imported': True,
                       'dataloader_batch_passed': True, 'all_episode_boundary_padding_passed': True,
                       'scope': 'Local relocation with official LeRobot 0.4.4; not cross-platform or policy evaluation.'}
        input_features = {'observation.state': PolicyFeature(type=FeatureType.STATE, shape=(18,))}
        input_features.update({key: PolicyFeature(type=FeatureType.VISUAL, shape=(3, 360, 480)) for key in videos})
        outputs = {'action': PolicyFeature(type=FeatureType.ACTION, shape=(info['features']['action']['shape'][0],))}
        torch.manual_seed(0)
        config = ACTConfig(device='cpu', input_features=input_features, output_features=outputs,
                           chunk_size=2, n_action_steps=2, dim_model=64, n_heads=4, dim_feedforward=128,
                           n_encoder_layers=1, n_decoder_layers=1, use_vae=False,
                           pretrained_backbone_weights=None, dropout=0.0, push_to_hub=False)
        model = ACTPolicy(config)
        preprocess, _ = make_act_pre_post_processors(config, dataset_stats=dataset.meta.stats)
        training_batch = {key: value for key, value in batch.items() if key in input_features or key in ['action', 'action_is_pad']}
        normalized = preprocess(training_batch)
        assert all(torch.isfinite(value).all() for value in normalized.values() if isinstance(value, torch.Tensor))
        optimizer = torch.optim.AdamW(model.parameters(), lr=1e-5)
        parameter = next(model.parameters())
        before = parameter.detach().clone()
        loss, _ = model(normalized)
        assert torch.isfinite(loss)
        loss.backward()
        gradients = [p.grad for p in model.parameters() if p.grad is not None]
        assert gradients and all(torch.isfinite(g).all() for g in gradients)
        optimizer.step()
        assert not torch.equal(parameter.detach(), before)
        training = {'passed': True, 'task': root.name, 'action_dimension': outputs['action'].shape[0],
                    'action_chunk_shape': list(batch['action'].shape), 'camera_count': 5,
                    'per_camera_batch_shape': [2, 3, 360, 480], 'episode_boundary_padding_passed': True,
                    'finite_normalization': True, 'loss': float(loss.detach()), 'finite_gradients': True,
                    'optimizer_updated_parameters': True,
                    'scope': 'One CPU ACT optimizer step using five full-resolution cameras and state. Small random policy, no pretrained download or saved model. Not a policy-quality, language-conditioning, benchmark-input-permission or physical-deployment evaluation.'}
    write(root / 'portability_check.json', portability)
    write(root / 'training_compatibility.json', training)
    report = {'passed': True, 'status': 'PASS', 'format': 'LeRobot v3.0', 'loader_version': '0.4.4',
              'episodes': 50, 'frames': len(numeric), 'fps': info['fps'], 'action_dimension': outputs['action'].shape[0],
              'independent_videos': 250, 'resolution': [480, 360], 'numeric_shards': 1,
              'numeric_equal_validated_source_export': source is not None,
              'all_video_bytes_match_validated_source': True, 'all_video_headers_checked': True,
              'official_loader_sampled_indices': sampled, 'all_episode_boundary_padding_passed': True,
              'trajectory_action_hashes_unique': 50, 'full_video_decode_this_run': False,
              'task_instruction_count': len(instructions), 'episode_instruction_mapping_verified': True,
              'source_behavior_or_physics_rerun': False,
              'source_qa': 'Existing task, source replay and human-review evidence retained without recertification; see provenance/source_conversion_validation.json and source_evidence.',
              'large_media_hashes': hashes}
    write(root / 'validation.json', report)
    print(root.name, 'PASS including ACT optimizer step', flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--source', type=Path)
    args = parser.parse_args()
    validate(args.root, args.source)
