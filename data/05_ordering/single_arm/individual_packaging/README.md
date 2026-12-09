# Individual Packaging — LeRobot training dataset

Updated 24 November 2026. **50 episodes · 357,728 timesteps · 20 Hz.**
LeRobot v3.0, verified with LeRobot 0.4.4. Each episode has three separate,
synchronized 480 × 360 RGB videos: `robot0_eye_in_hand`, `wrist_lower`, and `ego`.

[Review all episodes](review/watch.html) · [Release validation](publication_validation.json)

Instruction: Insert the loose foam pad into the long protective case first, then put the bottle on the pad and the jar into the octagonal case. Close both cases, place them inside the delivery box, then close its outer lid. Either case may be prepared first.

## Training contract

- `observation.state`: float32[9], seven arm joint angles and two finger positions.
- `observation.velocity`: float32[9], corresponding joint and finger velocities.
- `action`: float32[8], JOINT_POSITION: seven absolute arm joint targets and a gripper command.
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
    "local/individual_packaging_three_view",
    root=Path("/path/to/individual_packaging"),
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

- **Train (40):** 0, 1, 2, 3, 4, 5, 6, 8, 10, 11, 12, 13, 14, 16, 19, 21, 22, 23, 24, 25, 26, 28, 30, 31, 32, 33, 34, 35, 36, 37, 39, 40, 41, 42, 43, 44, 45, 46, 47, 48.
- **Test (10):** 7, 9, 15, 17, 18, 20, 27, 29, 38, 49.
- **Validation:** none.

Every episode is labeled in [CSV](meta/splits/horizonlogic_20261203.csv); the exact frozen
assignments and numeric fingerprints are in [JSON](meta/splits/horizonlogic_20261203.json).
See the [40-task split specification](../../../../docs/FROZEN_TRAIN_TEST_SPLIT_20261203.md).
This campaign does not use the separate proposed last-ten split. Metadata such as
`meta/info.json`'s `train: 0:50` describes the stored dataset; loaders must explicitly
apply these episode lists. This annotation does not change trajectories or claim
completed policy evaluation. Normalize using the 40 training episodes only.
