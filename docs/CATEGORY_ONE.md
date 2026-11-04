# Category1: conditional single-arm tasks

The dataset catalog and each task's validation report describe completed exports.
All tasks use the same three-camera schema and9-dimensional robot observations.
Their controller actions are not interchangeable.

| Task | Episodes | Timesteps | Actions |
|---|---:|---:|---|
| [Battery orientation](../data/01_conditional/single_arm/battery_orientation/README.md) |50|94,804|7: OSC pose deltas + gripper|
| [Dishwasher](../data/01_conditional/single_arm/dishwasher/README.md) |50|244,355|7: OSC pose deltas + gripper|
| [Delivery box](../data/01_conditional/single_arm/delivery_box/README.md) |50|170,157|7: OSC pose deltas + gripper|
| [Filter installation](../data/01_conditional/single_arm/filter_installation/README.md) |50|139,407|8: absolute arm joint targets + gripper|
| **Total** |**200**|**648,723**|Keep per-task action contracts|

Updated 4 November 2026. Corrected float64 RGB normalization statistics are included in global and per-episode metadata. Each task contains 50 complete episodes and 150 MP4s:
one separate video per episode for each of the three cameras (600 MP4s total).
All four use LeRobot v3.0 at 20 Hz and 480 × 360, with zero video start offsets.
Parquet data, task instructions, episode metadata, statistics, controller configs,
provenance, validation reports and 50-example galleries are included.

These exports replace the earlier 10/10/10/12-episode single-arm release.
Dual-arm datasets are documented separately in [DUAL_ARM_DATASETS.md](DUAL_ARM_DATASETS.md).

## Camera samples

Left to right: unchanged default wrist, lower wrist, fixed above-arm side view.
These are representative source-state images, with labels only in documentation.
Full camera poses, conventions and code are in [CAMERA_VIEW_SETUP.md](CAMERA_VIEW_SETUP.md).
The approved optical transforms are reused; robot/table placements differ by task.
Rendering details are recorded per episode in provenance/conversion.json.
Pixel-identical output across different graphics drivers is not promised.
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

Source evidence varies by recording. Missing legacy fields remain null or
explicitly unavailable; no seeds, terminal states or human-review labels are invented.
Read the per-episode source evidence and replay reports for those distinctions.

Each task includes `portability_check.json` and `training_compatibility.json`.
Official LeRobot 0.4.4 loading, future-action chunks, episode-boundary padding,
dataset-stat normalization, finite ACT loss/gradients and one optimizer step passed.
This is a training compatibility check, not trained-policy performance evaluation.

All four collections are development demonstrations. No held-out split or
benchmark success-rate estimate is implied by the number of retained episodes.
