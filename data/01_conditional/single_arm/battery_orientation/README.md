# Battery Orientation — LeRobot training dataset

Updated 24 November 2026. **50 episodes · 82,015 timesteps · 20 Hz.**
LeRobot v3.0, verified with LeRobot 0.4.4. Each episode has three separate,
synchronized 480 × 360 RGB videos: `robot0_eye_in_hand`, `wrist_lower`, and `ego`.

[Review all episodes](review/watch.html) · [Release validation](publication_validation.json)

Instruction: Orient the battery so its terminals match the compartment, insert it fully, then place the lid to close the compartment.

## Training contract

- `observation.state`: float32[9], seven arm joint angles and two finger positions.
- `observation.velocity`: float32[9], corresponding joint and finger velocities.
- `action`: float32[7], OSC_POSE: six normalized pose deltas and a gripper command.
- Read [controller.json](provenance/controller.json) for command scaling and reference frame.
- Observations precede their paired action. Each video begins at zero; frame indices and timestamps reset per episode.
- Instructions are stored in the LeRobot task table. Hidden object poses, evaluator history and terminal simulator states remain in provenance, outside policy observations.

## Validation and outcome

All 50 episodes passed fresh terminal-state task predicates using their recorded
history/context. Every recorded array, model and relevant context matches the
attempt with a successful full action-replay report. This release reused those
full replay reports; the fresh end-state audit is not a new full physics replay.
Human visual acceptance remains recorded separately and is pending unless an
explicit earlier approval applies. Automated success does not establish policy performance.

Every numeric row, dtype, shape, index, timestamp, instruction, episode boundary,
and source action/state/velocity was checked. Numeric global and episode statistics
were recomputed in float64. Prior complete video decoding and RGB-statistic evidence
are retained; fresh first/final-frame checks cover all 150 videos. An official
three-camera ACT optimization-step test passed with episode-boundary padding,
finite normalization, loss, gradients and updated parameters.

Earlier conversion reports remain historical evidence. The current release check is
[publication_validation.json](publication_validation.json).

## Load

Download Git LFS payloads before loading. Keep `data/`, `meta/` and `videos/` together.

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset(
    "local/battery_orientation_three_view",
    root=Path("/path/to/battery_orientation"),
    video_backend="pyav",
)
```

All episodes are in the training split; no held-out split is declared here.
Simulator replay additionally requires the original environment and assets; this
training export is not a standalone simulator bundle. Category 1 portable scene
examples are provided separately in the repository's `test scene example` folder.

## Frozen campaign split (horizonlogic_20261203)

The current OpenVLA / pi0.5 campaign uses **40 train + 10 held-out test episodes**,
selected once with seed **20261203** and identical numeric trajectories kept together.
Indices are the **zero-based LeRobot `episode_index`**, not one-based display labels.

- **Train (40):** 0, 1, 2, 3, 4, 5, 7, 9, 10, 11, 12, 14, 15, 16, 17, 18, 19, 22, 24, 25, 26, 27, 28, 31, 32, 33, 34, 35, 36, 37, 38, 39, 40, 42, 44, 45, 46, 47, 48, 49.
- **Test (10):** 6, 8, 13, 20, 21, 23, 29, 30, 41, 43.
- **Validation:** none.

Every episode is labeled in [CSV](meta/splits/horizonlogic_20261203.csv); the exact frozen
assignments and numeric fingerprints are in [JSON](meta/splits/horizonlogic_20261203.json).
See the [40-task split specification](../../../../docs/FROZEN_TRAIN_TEST_SPLIT_20261203.md).
This campaign does not use the separate proposed last-ten split. Metadata such as
`meta/info.json`'s `train: 0:50` describes the stored dataset; loaders must explicitly
apply these episode lists. This annotation does not change trajectories or claim
completed policy evaluation. Normalize using the 40 training episodes only.

## Current evaluation rule

Use [`battery_main_axis_v2`](../../../../evaluation/battery_main_axis_v2/README.md): battery inside, correct main-axis polarity, and cap on. No independent battery roll/upright check. Dataset trajectories and frozen split assignments are unchanged. Historical validation reports retain their original scoring version.
