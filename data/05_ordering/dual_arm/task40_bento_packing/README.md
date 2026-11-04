# Bento packing: assemble and deliver two tiers - LeRobot training data

**50 complete episodes · 132,900 timesteps · 20 Hz · five 480 x 360 RGB cameras.**
Official LeRobot 0.4.4, dataset format v3.0. Source task and replay evidence is retained per episode;
this publication changes the file layout, not the recorded behavior or acceptance labels.

[Five-camera review](review/watch.html) · [Camera replication guide](docs/CAMERA_VIEW_SETUP.md) · [Validation](validation.json)

| Overview | Robot 0 wrist | Robot 0 lower wrist | Robot 1 wrist | Robot 1 lower wrist |
| --- | --- | --- | --- | --- |
| ![overview](review/thumbnails/episode_000_overview.jpg) | ![robot0_eye_in_hand](review/thumbnails/episode_000_robot0_eye_in_hand.jpg) | ![robot0_wrist_lower](review/thumbnails/episode_000_robot0_wrist_lower.jpg) | ![robot1_eye_in_hand](review/thumbnails/episode_000_robot1_eye_in_hand.jpg) | ![robot1_wrist_lower](review/thumbnails/episode_000_robot1_wrist_lower.jpg) |

Instruction: "The lower bento box is already in the assembly area. Put the steamed buns in the lower tier and close its inner lid. Install the second tier and divider with both arms, then load the cake and fruit simultaneously with the left and right arms. Close the outer lid and put the box in the bag. The right arm puts the chopsticks in the drawer and pushes it in while the left arm closes the bag flap. Finally, both arms lift the bag together for delivery."

| Feature | Meaning |
| --- | --- |
| observation.state | Float32[18]: robot0 seven arm joints and two fingers, then robot1; rad and m |
| observation.velocity | Float32[18]: matching velocities; rad/s and m/s; source described below |
| observation.source_proprio | Float32[32]: original source proprioception, preserved without reordering |
| action | Float32[18]: 18D absolute joint/finger position actuator targets; SI radians/metres; ordered as action_actuators |
| observation.images.* | Five independent RGB streams listed in the camera guide |
| task | English instruction resolved through the standard task table |

Action (18D): Eighteen absolute joint/finger position targets, in the recorded actuator order. Arm joints use radians and finger slides use metres. Match [provenance/controller.json](provenance/controller.json) during evaluation. All observations precede their corresponding actions. Terminal simulator states are audit data, not extra rows with invented actions.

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
    repo_id="local/task40_bento_packing",
    root=Path("/path/to/task40_bento_packing"),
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

H.264 is lossy. These are development demonstrations without a held-out evaluation split.
Simulator scenes and assets remain in the separate source delivery, not this LeRobot data-only folder.
