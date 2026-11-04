# Dishwasher — LeRobot training data

**50 complete episodes · 244,355 timesteps ·20 Hz · three480×360 RGB cameras.**
Official LeRobot0.4.4, dataset formatv3.0. Source trajectories pass task metrics
and exact action replay. Human visual review remains pending.

[Three-camera review](review/watch.html) · [Camera replication guide](docs/CAMERA_VIEW_SETUP.md) · [Validation](validation.json)

| Default wrist | Lower wrist | Ego view |
| --- | --- | --- |
| ![](review/thumbnails/episode_000_robot0_eye_in_hand.jpg) | ![](review/thumbnails/episode_000_wrist_lower.jpg) | ![](review/thumbnails/episode_000_ego.jpg) |

Instruction: “Extend the dishwasher rack, load the two large containers in the lower rack and the small container on the upper shelf, then retract the rack and close the door.”

Fifty distinct metric-passing source episodes with replay evidence; human review status retained separately.

| Feature | Meaning |
| --- | --- |
| observation.state | Float32[9]:7 arm joint angles(rad),2 finger positions(m) |
| observation.velocity | Float32[9]: matching velocities(rad/s,m/s) |
| action | Float32[7]:6 normalized end-effector pose deltas, then gripper command |
| observation.images.robot0_eye_in_hand | Original wrist camera, unchanged |
| observation.images.wrist_lower | Additional lower wrist camera |
| observation.images.ego | Fixed above-arm side view |
| task | Full instruction via LeRobot task index/table |

All observations precede their paired action. Controller:OSC_POSE with normalized delta input,20 Hz; use provenance/controller.json for scaling and reference frame.
Gripper−1 opens,+1 closes;0 holds. Action semantics must match the controller.
Object poses and hidden evaluator history are
excluded from policy observations. Terminal simulator state stays in provenance.

## Load on another computer

Copy this whole folder, including`data/`,`meta/`,`videos/`. In Python3.12 install
`lerobot==0.4.4`; no Hub login or original simulator checkout is required.

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import DataLoader

dataset = LeRobotDataset(
    repo_id="local/dishwasher_three_view",
    root=Path("/path/to/dishwasher"), video_backend="pyav",
)
batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
print(batch["action"].shape)                  # (2, 7)
print(batch["observation.state"].shape)       # (2, 9)
print(batch["observation.images.ego"].shape)  # (2, 3, 360, 480)
```

Each camera stores one video per episode with a zero start offset. This avoids
float32 offset-rounding errors in the standard loader; no custom tolerance is needed.
The included HTML gallery also handles those offsets and opens directly from disk.
Numeric source fidelity, every video frame/timestamp and official loading are
checked in`validation.json`; relocated loading is recorded in`portability_check.json`.
H.264 is lossy. Source physics/replay evidence is retained per episode; conversion
renders saved states using MuJoCo3.6.0 without stepping physics. A single-batch official ACT training compatibility check passed; see
[training_compatibility.json](training_compatibility.json). Policy performance
and physical robot deployment have not been evaluated. This dataset is published in the private robodataSim-data repository
(Category 1 replacement commit `5f22cd5545ed369d7a499d3b3b99788e8e16ec00`).

Simulator scenes/assets are in the separate portable bundle:
`exports/success_tasks/01_conditional/single_arm/dishwasher/` (separate artifact;
its inventory may be older than this conversion).
Its5 fps preview is not the full-rate20 Hz training video used here.
