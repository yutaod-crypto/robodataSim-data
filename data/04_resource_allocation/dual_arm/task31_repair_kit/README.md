# Repair kits: allocate parts across four orders - LeRobot training data

**50 complete episodes · 207,257 timesteps · 20 Hz · five 480 x 360 RGB cameras.**
Official LeRobot 0.4.4, dataset format v3.0. Source task and replay evidence is retained per episode;
this publication changes the file layout, not the recorded behavior or acceptance labels.

[Five-camera review](review/watch.html) · [Camera replication guide](docs/CAMERA_VIEW_SETUP.md) · [Validation](validation.json)

| Overview | Robot 0 wrist | Robot 0 lower wrist | Robot 1 wrist | Robot 1 lower wrist |
| --- | --- | --- | --- | --- |
| ![overview](review/thumbnails/episode_000_overview.jpg) | ![robot0_eye_in_hand](review/thumbnails/episode_000_robot0_eye_in_hand.jpg) | ![robot0_wrist_lower](review/thumbnails/episode_000_robot0_wrist_lower.jpg) | ![robot1_eye_in_hand](review/thumbnails/episode_000_robot1_eye_in_hand.jpg) | ![robot1_wrist_lower](review/thumbnails/episode_000_robot1_wrist_lower.jpg) |

Example instruction for episode 0 (each episode retains its own entry in `meta/tasks.parquet`): "Complete four repair-kit orders. Part identifiers: A = blue L-shaped mounting bracket; B = orange hexagonal connector; C = green circular flange; D = purple T-shaped bracket; E = red fork clamp; F = yellow V-groove locating block. Use the table centerline between the two arms as a reference. On the side of the arm at the lower left of the image, the empty box initially nearer the centerline corresponds to order 1, and the box nearer the table edge to order 2. On the other arm's side, the boxes initially nearer the centerline and table edge correspond to orders 3 and 4, respectively. Order 1: one each of A, B, D, or one each of A, C, E. Order 2: one each of C, D, E, or one each of A, B, C. Order 3: one each of B, E, F, or one each of B, C, D. Order 4: one each of B, D, F, or one each of A, C, F. Initial shared inventory: two pieces of each part A, B, C, D, E, and F. Each order must use one complete allowed combination; do not mix alternatives or reuse a physical part. Plan all four orders against the limited inventory first. Complete orders 1 and 3 in parallel, followed by orders 2 and 4. After filling and verifying each round, close the lids. Each arm holds one box and simultaneously delivers it to its corresponding outlined completion zone. Release only after both boxes are stably seated. The two completion-zone outlines nearer the centerline correspond to orders 1 and 3; those nearer the table edge correspond to orders 2 and 4."

| Feature | Meaning |
| --- | --- |
| observation.state | Float32[18]: robot0 seven arm joints and two fingers, then robot1; rad and m |
| observation.velocity | Float32[18]: matching velocities; rad/s and m/s; source described below |
| observation.source_proprio | Float32[32]: original source proprioception, preserved without reordering |
| action | Float32[18]: T x 18 actuator joint/finger position targets, ordered by action_names |
| observation.images.* | Five independent RGB streams listed in the camera guide |
| task | English instruction resolved through the standard task table |

Action (18D): Eighteen absolute joint/finger position targets, in the recorded actuator order. Arm joints use radians and finger slides use metres. Match [provenance/controller.json](provenance/controller.json) during evaluation. All observations precede their corresponding actions. Terminal simulator states are audit data, not extra rows with invented actions.

The original policy overview is 10 Hz at 320x240. Six English instructions retain the original alternative part combinations and order assignments.

Velocity source: saved simulation qvel.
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
    repo_id="local/task31_repair_kit",
    root=Path("/path/to/task31_repair_kit"),
    video_backend="pyav",
)
batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
print(batch["action"].shape)                     # (2, 18)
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

H.264 is lossy. These are development demonstrations; the versioned campaign split is documented below.
Simulator scenes and assets remain in the separate source delivery, not this LeRobot data-only folder.

## Frozen campaign split (horizonlogic_20261203)

The current OpenVLA / pi0.5 campaign uses **40 train + 10 held-out test episodes**,
selected once with seed **20261203** and identical numeric trajectories kept together.
Indices are the **zero-based LeRobot `episode_index`**, not one-based display labels.

- **Train (40):** 0, 1, 4, 5, 6, 7, 8, 9, 10, 12, 14, 15, 16, 18, 19, 20, 21, 22, 23, 25, 26, 28, 29, 30, 31, 32, 33, 34, 35, 36, 38, 40, 41, 42, 43, 45, 46, 47, 48, 49.
- **Test (10):** 2, 3, 11, 13, 17, 24, 27, 37, 39, 44.
- **Validation:** none.

Every episode is labeled in [CSV](meta/splits/horizonlogic_20261203.csv); the exact frozen
assignments and numeric fingerprints are in [JSON](meta/splits/horizonlogic_20261203.json).
See the [40-task split specification](../../../../docs/FROZEN_TRAIN_TEST_SPLIT_20261203.md).
This campaign does not use the separate proposed last-ten split. Metadata such as
`meta/info.json`'s `train: 0:50` describes the stored dataset; loaders must explicitly
apply these episode lists. This annotation does not change trajectories or claim
completed policy evaluation. Normalize using the 40 training episodes only.
