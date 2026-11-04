"""Prepare Categories 3-5 in the user-approved Category 1 publication format."""
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import shutil
import pyarrow as pa
import pyarrow.parquet as pq

WORK = Path(__file__).resolve().parent
SOURCE = WORK.parent / 'lerobot_20_tasks_20261103'
PAYLOAD = WORK / 'payload'
TASK_CATEGORIES = {'task21_table_cleaning': '03_branching', 'task22_lamp_clamping': '03_branching', 'task23_candy_packing': '03_branching', 'task24_jam_jars': '03_branching', 'task28_plant_repotting': '04_resource_allocation', 'task29_cake_decoration': '04_resource_allocation', 'task30_shelf_display': '04_resource_allocation', 'task31_repair_kit': '04_resource_allocation', 'task37_tea_storage': '05_ordering', 'task38_toy_bridge': '05_ordering', 'task39_picture_frame': '05_ordering', 'task40_bento_packing': '05_ordering'}
TASKS = list(TASK_CATEGORIES)
CAMERAS = ['overview', 'robot0_eye_in_hand', 'robot0_wrist_lower', 'robot1_eye_in_hand', 'robot1_wrist_lower']

def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data if isinstance(data, str) else json.dumps(data, indent=2) + '\n')

def prepare(task):
    source = SOURCE / 'data' / TASK_CATEGORIES[task] / 'dual_arm' / task
    dest = PAYLOAD / source.relative_to(SOURCE)
    assert not dest.exists(), 'Refusing to overwrite a prepared task'
    for original in sorted(source.rglob('*')):
        if not original.is_file():
            continue
        rel = original.relative_to(source)
        if str(rel).startswith('data/') or str(rel) in ['provenance/validation_before_20261103.json', 'provenance/validate_dual_arm.py']:
            continue
        target = dest / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if original.suffix in ['.mp4', '.jpg']:
            os.link(original, target)
        else:
            shutil.copyfile(original, target)

    # Match the single-arm layout: one numeric shard, separate per-episode videos.
    numeric = dest / 'data/chunk-000/file-000.parquet'
    numeric.parent.mkdir(parents=True)
    writer = None
    numeric_rows = 0
    for original in sorted(source.glob('data/chunk-000/*.parquet')):
        table = pq.read_table(original)
        if writer is None:
            writer = pq.ParquetWriter(numeric, table.schema, compression='zstd')
        writer.write_table(table)
        numeric_rows += len(table)
    writer.close()
    ep_path = dest / 'meta/episodes/chunk-000/file-000.parquet'
    table = pq.read_table(ep_path)
    table = table.set_column(table.schema.get_field_index('data/file_index'), 'data/file_index', pa.array([0] * len(table), type=table.schema.field('data/file_index').type))
    pq.write_table(table, ep_path, compression='zstd')
    episodes = table.to_pylist()
    info = json.loads((dest / 'meta/info.json').read_text())
    assert len(episodes) == info['total_episodes'] == 50 and numeric_rows == info['total_frames']
    conversion = json.loads((dest / 'provenance/conversion.json').read_text())
    conversion['publication_layout'] = {
        'reference_commit': 'db93a71c720ac5dfd3e64a020eea6399d03fcf30',
        'exported_episodes': 50,
        'numeric_layout': 'One Parquet shard, one row group per source episode; numeric values and row order preserved.',
        'video_layout': 'One MP4 per episode per camera; all start offsets are zero; source video bytes preserved.',
        'source_numeric_shards': 50,
        'published_numeric_shards': 1,
    }
    write(dest / 'provenance/conversion.json', conversion)
    shutil.copyfile(WORK / 'prepare_publication.py', dest / 'provenance/prepare_publication.py')
    shutil.copyfile(WORK / 'validate_publication.py', dest / 'provenance/validate_publication.py')
    shutil.copyfile(source / 'validation.json', dest / 'provenance/source_conversion_validation.json')
    cal = json.loads((dest / 'provenance/camera_calibration.json').read_text())
    def exported_cameras(record):
        candidates = record.get('image_features', record.get('cameras', record))
        result = {}
        for name, entry in candidates.items():
            key = cal['mapping'].get(name, name)
            if key not in CAMERAS or not isinstance(entry, dict):
                continue
            # The five-view archive uses overview_five; overview may be a separate
            # lower-resolution policy input retained only as source evidence.
            if name == 'overview' and 'overview_five' in candidates:
                continue
            pose = entry.get('pose', {})
            camera = {**pose, **{k: v for k, v in entry.items() if k != 'pose'}}
            if 'resolution' in camera:
                camera['width'], camera['height'] = camera['resolution']
            assert (camera['width'], camera['height']) == (480, 360), (task, name)
            parent = 'world' if key == 'overview' else key.split('_')[0] + '_right_hand'
            assert camera['parent'] == parent, (task, name, camera['parent'])
            # Source image_features and per-episode records already use export intrinsics.
            result[key] = camera
        assert set(result) == set(CAMERAS), (task, sorted(result))
        return result

    record_name, first_record = next(iter(cal['source_records'].items()))
    for record in cal['source_records'].values():
        exported_cameras(record)
    rig = {'source_record': record_name, 'resolution': [480, 360], 'fps': info['fps'],
           'source_capture_fps': first_record.get('video_fps', first_record.get('review', {}).get('fps', info['fps'])),
           'poses_are_relative_to_parent': True, 'quaternion_order': 'wxyz',
           'orientation_note': 'Preserve the source quaternion or xyaxes representation. MuJoCo xyaxes specifies local X and Y axes in the parent frame.',
           'full_episode_records': '../provenance/camera_calibration.json',
           'cameras': exported_cameras(first_record)}
    write(dest / 'docs/camera_rig.json', rig)
    write(dest / 'docs/CAMERA_VIEW_SETUP.md', f'''# Five-camera setup

The dataset contains a fixed overview and two hand-mounted cameras for each Panda arm.
All five RGB streams use 480 x 360 pixels on the {info["fps"]} Hz control timeline.
The original capture frequency is {rig["source_capture_fps"]} Hz.
{("Cake images retain the original causal holds from 15 Hz captures; repeated frames are not new visual observations." if task == "task29_cake_decoration" else "The five images refer to the same saved pre-action state.")}
The overview was area-resampled from its approved 960 x 720 view; wrist views keep their original resolution.

Use [camera_rig.json](camera_rig.json) for the first source episode and
[the complete calibration records](../provenance/camera_calibration.json) for the matching episode.
Positions and orientation records are relative to the named parent body. Quaternions use wxyz;
when the source supplies xyaxes, retain its local X and Y axes instead of inventing a quaternion. The overview parent is world;
wrist parents are robot0_right_hand or robot1_right_hand. Camera optical axes follow MuJoCo:
the camera looks along local -Z and local +Y is image up. Do not infer arm identity from screen side.

The exported calibration records already contain 480 x 360 intrinsics. Do not apply the overview
scale factor a second time. Where a historical source record explicitly uses 960 x 720,
scale fx, fy, cx and cy by 0.5 for the exported image. Unknown parameters remain unknown.
The recorded parent transforms, camera field of view and source scene are authoritative;
no common overview pose is imposed across tasks.

| Dataset camera | Role |
| --- | --- |
| observation.images.overview | Fixed scene overview |
| observation.images.robot0_eye_in_hand | Robot 0 default wrist |
| observation.images.robot0_wrist_lower | Robot 0 lower wrist |
| observation.images.robot1_eye_in_hand | Robot 1 default wrist |
| observation.images.robot1_wrist_lower | Robot 1 lower wrist |

Video file indices equal episode indices. Every MP4 begins at timestamp zero and contains
one frame per control step. The HTML review synchronizes these five existing training files.
Source conversion scripts are retained as provenance; loading these data needs no simulator.
Original benchmark policy-input permissions are retained in the source contract.
Some source records also include a separate policy camera. Such calibration remains in
provenance; the five exported streams and their parent bodies are listed above.
''')
    controller = json.loads((dest / 'provenance/controller.json').read_text())
    dimension = info['features']['action']['shape'][0]
    title = (source / 'README.md').read_text().splitlines()[0].removeprefix('# ')
    instruction = episodes[0]['tasks'][0]
    action = f"Float32[{dimension}]: {controller['action_contract']}"
    source_readme = (source / 'README.md').read_text()
    detail = source_readme[source_readme.index('Action ('):source_readme.index('LeRobot 0.4.4')].strip()
    detail += "\n\nVelocity source: " + controller['velocity_source'] + "."
    if controller.get('extra_action_parameters'):
        detail += "\n\nAdditional action fields: " + controller['extra_action_parameters']
    posters = '| ' + ' | '.join(f'![{c}](review/thumbnails/episode_000_{c}.jpg)' for c in CAMERAS) + ' |'
    write(dest / 'README.md', f'''# {title} - LeRobot training data

**50 complete episodes · {info['total_frames']:,} timesteps · {info['fps']} Hz · five 480 x 360 RGB cameras.**
Official LeRobot 0.4.4, dataset format v3.0. Source task and replay evidence is retained per episode;
this publication changes the file layout, not the recorded behavior or acceptance labels.

[Five-camera review](review/watch.html) · [Camera replication guide](docs/CAMERA_VIEW_SETUP.md) · [Validation](validation.json)

| Overview | Robot 0 wrist | Robot 0 lower wrist | Robot 1 wrist | Robot 1 lower wrist |
| --- | --- | --- | --- | --- |
{posters}

Instruction: "{instruction}"

| Feature | Meaning |
| --- | --- |
| observation.state | Float32[18]: robot0 seven arm joints and two fingers, then robot1; rad and m |
| observation.velocity | Float32[18]: matching velocities; rad/s and m/s; source described below |
| observation.source_proprio | Float32[32]: original source proprioception, preserved without reordering |
| action | {action} |
| observation.images.* | Five independent RGB streams listed in the camera guide |
| task | English instruction resolved through the standard task table |

{detail}
See [controller.json](provenance/controller.json) for exact names, units and the controller contract.
Archived features do not expand benchmark policy-input permissions; use
[source_contract.json](provenance/source_contract.json) to select allowed observations.
Object poses, hidden evaluator history and terminal simulator states are provenance, not new policy inputs.

## Load on another computer

Copy this entire task folder, including `data/`, `meta/` and `videos/`.
Install `lerobot==0.4.4` in Python 3.12. After Git cloning, run `git lfs pull` to obtain the data files.
Local loading needs no Hub login or original simulator project.

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import DataLoader

dataset = LeRobotDataset(
    repo_id="local/{task}",
    root=Path("/path/to/{task}"),
    video_backend="pyav",
)
batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
print(batch["action"].shape)                     # (2, {dimension})
print(batch["observation.state"].shape)          # (2, 18)
print(batch["observation.images.overview"].shape) # (2, 3, 360, 480)
```

## Files and verification

`data/chunk-000/file-000.parquet` holds all 50 episodes in order. `meta/` contains
the schema, statistics, English task table and episode boundaries. Each camera stores 50
separate MP4s with zero start offsets: 250 videos per task. `review/watch.html` exposes all 50 examples.
`provenance/` retains controller, source mappings, calibration, source evidence and conversion code.

[validation.json](validation.json) records numeric preservation and video/file checks.
[portability_check.json](portability_check.json) records official loading outside the source project.
[training_compatibility.json](training_compatibility.json) records a single CPU ACT optimization step
with five full-resolution cameras and state, future-action chunks, padding and normalization.
This checks data compatibility; no policy-quality, human-review or physical-deployment result is inferred.
The compatibility test does not change the benchmark observation whitelist.

H.264 is lossy. These are development demonstrations without a held-out evaluation split.
Simulator scenes and assets remain in the separate source delivery, not this LeRobot data-only folder.
''')
    page = (dest / 'review/watch.html').read_text()
    page = page.replace('../../../../../docs/review/index.html', '../../../../../docs/review/dual_arm/index.html')
    write(dest / 'review/watch.html', page)
    record = {'task': task, 'path': str(dest.relative_to(PAYLOAD)), 'episodes': 50, 'frames': info['total_frames'], 'fps': info['fps'], 'videos': 250, 'action_dimension': dimension}
    write(WORK / f'{task}_prepared.json', record)
    print(json.dumps(record), flush=True)

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('task', choices=TASKS)
    prepare(parser.parse_args().task)
