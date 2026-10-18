# Category1: conditional single-arm tasks

The dataset catalog and each task's validation report describe completed exports.
All tasks use the same three-camera schema and9-dimensional robot observations.
Their controller actions are not interchangeable.

| Task | Episodes | Timesteps | Actions |
|---|---:|---:|---|
| [Battery orientation](../data/01_conditional/single_arm/battery_orientation/README.md) |10|16,769|7: OSC pose deltas + gripper|
| [Dishwasher](../data/01_conditional/single_arm/dishwasher/README.md) |10|47,722|7: OSC pose deltas + gripper|
| [Delivery box](../data/01_conditional/single_arm/delivery_box/README.md) |10|34,615|7: OSC pose deltas + gripper|
| [Filter installation](../data/01_conditional/single_arm/filter_installation/README.md) |12|33,555|8: absolute arm joint targets + gripper|
| **Total** |**42**|**132,661**|Keep per-task action contracts|

These are conversions of maintained source collections, not newly generated
manipulation attempts. Filter includes ten baseline and two user-approved
randomized-placement/recovery examples. No dual-arm examples are claimed.

## Camera samples

Left to right: unchanged default wrist, lower wrist, fixed above-arm side view.
These are representative source-state images, with labels only in documentation.
Full camera poses, conventions and code are in [CAMERA_VIEW_SETUP.md](CAMERA_VIEW_SETUP.md).
The approved optical transforms are reused; robot/table placements differ by task.
The new battery, delivery and filter videos use hardware EGL rendering; the
dishwasher pilot used software EGL. Resolution, camera definitions and rendering
options are the same. The new exports record the actual OpenGL renderer in each
episode's provenance. Pixel-identical output across different graphics drivers
is not promised.
The [GPU camera check](gpu_camera_validation.json) confirms that adding the
two cameras leaves each task's original wrist view unchanged in its checked
initial state.

![Battery camera views](figures/battery_orientation_initial.jpg)

![Delivery box camera views](figures/delivery_box_initial.jpg)

![Filter installation camera views](figures/filter_installation_initial.jpg)

## Loading and controller choice

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

task = "filter_installation"  # Or battery_orientation, dishwasher, delivery_box.
dataset = LeRobotDataset(
    f"local/{task}_three_view",
    root=Path("data/01_conditional/single_arm") / task,
    video_backend="pyav",
)
print(dataset.features["action"])  # Read its dimension and named components.
```

State order: robot0_joint1…robot0_joint7, then gripper0_right_finger_joint1/2.
Arm positions are radians; fingers are metres. Velocities are rad/s and m/s.
The source controller configs are copied into each task's provenance/controller.json.
Filter JOINT_POSITION uses absolute joint targets, input/output±4rad, kp150 and
damping ratio1. The final component is gripper(-1 opens,+1 closes). Other tasks
use OSC_POSE deltas at20Hz, as documented in the camera/schema guide.
Use separate action heads or an explicitly implemented adapter if training across
these controller types. Do not pad and reinterpret commands silently.

## Provenance and validation limits

Every converted row retains the source action and robot state as float32, aligned
before the action; videos contain every control step at480×360 and20Hz. Validators
check complete video decoding/timing, per-row numeric agreement, official-loader
boundary samples and PyTorch batching. They do not claim learned-policy success.

Battery is a legacy source: seeds, terminal states and original per-demo replay
reports were not saved. Missing fields remain null or explicitly unavailable;
they are not replaced with invented labels. A separate fresh action-replay audit,
when present under provenance/source_replay_audit.json, checks available subsequent
states and the final task predicate; it cannot compare the unsaved terminal state.
Delivery preserves its recorded packing2 re-evaluation and replay evidence.
Filter preserves user-review labels and per-recording replay sidecars, including
the distinction between two different recordings that share seed201.

All four collections are development demonstrations. No held-out split or
benchmark success-rate estimate is implied by the number of retained episodes.
