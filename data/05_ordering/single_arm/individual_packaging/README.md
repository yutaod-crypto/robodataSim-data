# Individual Packaging — LeRobot training data

**50 complete episodes · 377,974 timesteps ·20 Hz · three480×360 RGB cameras.**
Official LeRobot0.4.4, dataset formatv3.0. Source trajectories pass task metrics
and exact action replay. Human visual review remains pending.

[Three-camera review](review/watch.html) · [Camera replication guide](docs/CAMERA_VIEW_SETUP.md) · [Validation](validation.json)

| Default wrist | Lower wrist | Ego view |
| --- | --- | --- |
| ![](review/thumbnails/episode_000_robot0_eye_in_hand.jpg) | ![](review/thumbnails/episode_000_wrist_lower.jpg) | ![](review/thumbnails/episode_000_ego.jpg) |

Instruction: “Insert the loose foam pad into the long protective case first, then put the bottle on the pad and the jar into the octagonal case. Close both cases, place them inside the delivery box, then close its outer lid. Either case may be prepared first.”

Fifty complete metric/action-replay passes: ten preserved baseline examples and forty new recordings. Seeded XY/yaw and opening-angle variation, three pad gestures. Human visual review pending.

| Feature | Meaning |
| --- | --- |
| observation.state | Float32[9]:7 arm joint angles(rad),2 finger positions(m) |
| observation.velocity | Float32[9]: matching velocities(rad/s,m/s) |
| action | Float32[8]:7 absolute arm joint targets(rad), then gripper command |
| observation.images.robot0_eye_in_hand | Original wrist camera, unchanged |
| observation.images.wrist_lower | Additional lower wrist camera |
| observation.images.ego | Fixed above-arm side view |
| task | Full instruction via LeRobot task index/table |

All observations precede their paired action. Controller:JOINT_POSITION with absolute input, KP150, damping ratio1,20 Hz.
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
    repo_id="local/individual_packaging_three_view",
    root=Path("/path/to/individual_packaging"), video_backend="pyav",
)
batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
print(batch["action"].shape)                  # (2, 8)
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
and physical robot deployment have not been evaluated.

Simulator scenes/assets are in the separate portable bundle:
`exports/success_tasks/05_ordering/single_arm/individual_packaging/` (separate artifact;
its inventory may be older than this conversion).
Its5 fps preview is not the full-rate20 Hz training video used here.
