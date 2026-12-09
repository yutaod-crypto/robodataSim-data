# Lamp installation: clamp, retest, and insert - LeRobot training data

**50 complete episodes · 141,022 timesteps · 20 Hz · five 480 x 360 RGB cameras.**
Official LeRobot 0.4.4, dataset format v3.0. Source task and replay evidence is retained per episode;
this publication changes the file layout, not the recorded behavior or acceptance labels.

[Five-camera review](review/watch.html) · [Camera replication guide](docs/CAMERA_VIEW_SETUP.md) · [Validation](validation.json)

| Overview | Robot 0 wrist | Robot 0 lower wrist | Robot 1 wrist | Robot 1 lower wrist |
| --- | --- | --- | --- | --- |
| ![overview](review/thumbnails/episode_000_overview.jpg) | ![robot0_eye_in_hand](review/thumbnails/episode_000_robot0_eye_in_hand.jpg) | ![robot0_wrist_lower](review/thumbnails/episode_000_robot0_wrist_lower.jpg) | ![robot1_eye_in_hand](review/thumbnails/episode_000_robot1_eye_in_hand.jpg) | ![robot1_wrist_lower](review/thumbnails/episode_000_robot1_wrist_lower.jpg) |

Instruction: "Install the C-clamp on the table edge. Begin testing after six turns and retest every two turns. Once stable, use both arms to insert the lamp body."

| Feature | Meaning |
| --- | --- |
| observation.state | Float32[18]: robot0 seven arm joints and two fingers, then robot1; rad and m |
| observation.velocity | Float32[18]: matching velocities; rad/s and m/s; source described below |
| observation.source_proprio | Float32[32]: original source proprioception, preserved without reordering |
| action | Float32[36]: 18 actuator position targets plus 18 explicit Cartesian force-test parameters (36 total) |
| observation.images.* | Five independent RGB streams listed in the camera guide |
| task | English instruction resolved through the standard task table |

Action (36D): Eighteen absolute joint/finger position targets followed by 18 explicit Cartesian force-test parameters. Match [provenance/controller.json](provenance/controller.json) during evaluation. All observations precede their corresponding actions. Terminal simulator states are audit data, not extra rows with invented actions.

Velocity source: saved simulation qvel.

Additional action fields: After18actuator targets: enabled, robot index, xyz position, row-major3x3rotation, xyz axis, force magnitude; see source_code/table_edge_lamp_validation.py advance().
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
    repo_id="local/task22_lamp_clamping",
    root=Path("/path/to/task22_lamp_clamping"),
    video_backend="pyav",
)
batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
print(batch["action"].shape)                     # (2, 36)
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

- **Train (40):** 1, 2, 3, 4, 5, 7, 10, 11, 12, 13, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 35, 36, 40, 41, 42, 43, 45, 46, 47, 48, 49.
- **Test (10):** 0, 6, 8, 9, 14, 34, 37, 38, 39, 44.
- **Validation:** none.

Every episode is labeled in [CSV](meta/splits/horizonlogic_20261203.csv); the exact frozen
assignments and numeric fingerprints are in [JSON](meta/splits/horizonlogic_20261203.json).
See the [40-task split specification](../../../../docs/FROZEN_TRAIN_TEST_SPLIT_20261203.md).
This campaign does not use the separate proposed last-ten split. Metadata such as
`meta/info.json`'s `train: 0:50` describes the stored dataset; loaders must explicitly
apply these episode lists. This annotation does not change trajectories or claim
completed policy evaluation. Normalize using the 40 training episodes only.
