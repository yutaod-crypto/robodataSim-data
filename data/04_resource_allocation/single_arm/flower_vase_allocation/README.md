# Flower Vase Allocation — LeRobot training data

**50 complete episodes · 446,884 timesteps ·20 Hz · three480×360 RGB cameras.**
Official LeRobot0.4.4, dataset formatv3.0. Source trajectories pass task metrics
and exact action replay. Human visual review remains pending.

[Three-camera review](review/watch.html) · [Camera replication guide](docs/CAMERA_VIEW_SETUP.md) · [Validation](validation.json)

| Default wrist | Lower wrist | Ego view |
| --- | --- | --- |
| ![](review/thumbnails/episode_000_robot0_eye_in_hand.jpg) | ![](review/thumbnails/episode_000_wrist_lower.jpg) | ![](review/thumbnails/episode_000_ego.jpg) |

Instruction: “Pour water from the shared jug into both vases to approximately their marked levels. Distribute the available flowers between the vases according to their opening sizes, placing each stem inside and leaving both arrangements supported.”

Fifty distinct metric-passing source episodes with replay evidence; human review status retained separately.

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
    repo_id="local/flower_vase_allocation_three_view",
    root=Path("/path/to/flower_vase_allocation"), video_backend="pyav",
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
renders saved states using MuJoCo3.6.0 without stepping physics. No policy training or physical
robot deployment has been tested.

Simulator scenes/assets are in the separate portable bundle:
`exports/success_tasks/04_resource_allocation/single_arm/flower_vase_allocation/` (separate artifact;
its inventory may be older than this conversion).
Its5 fps preview is not the full-rate20 Hz training video used here.

## Visual repair — 3 November 2026

Camera videos were re-rendered from unchanged recorded states and visual traces to restore missing shapes. Numeric Parquet files are byte-identical. Decoded image statistics were recomputed in float64 and checked independently. Full source/timeline/loading, relocation and one-step ACT compatibility checks passed. Human task acceptance and learned-policy performance remain separate. See `visual_repair.json`, `image_statistics_validation.json` and `training_compatibility.json`.
