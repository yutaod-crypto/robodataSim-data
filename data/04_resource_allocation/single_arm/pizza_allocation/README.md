# Pizza Allocation — LeRobot training dataset

Updated 24 November 2026. **50 episodes · 357,521 timesteps · 20 Hz.**
LeRobot v3.0, verified with LeRobot 0.4.4. Each episode has three separate,
synchronized 480 × 360 RGB videos: `robot0_eye_in_hand`, `wrist_lower`, and `ego`.

[Review all episodes](review/watch.html) · [Release validation](publication_validation.json)

Instruction: Pour the shared tomato sauce onto both pizza bases and spread it with the brush. Pour cheese onto both pizzas, allocating sauce and cheese in proportion to pizza size. Inspect the coverage and leave the tools and containers safely parked.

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
    "local/pizza_allocation_three_view",
    root=Path("/path/to/pizza_allocation"),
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

- **Train (40):** 1, 2, 3, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 37, 41, 42, 43, 45, 46, 48, 49.
- **Test (10):** 0, 4, 20, 24, 36, 38, 39, 40, 44, 47.
- **Validation:** none.

Every episode is labeled in [CSV](meta/splits/horizonlogic_20261203.csv); the exact frozen
assignments and numeric fingerprints are in [JSON](meta/splits/horizonlogic_20261203.json).
See the [40-task split specification](../../../../docs/FROZEN_TRAIN_TEST_SPLIT_20261203.md).
This campaign does not use the separate proposed last-ten split. Metadata such as
`meta/info.json`'s `train: 0:50` describes the stored dataset; loaders must explicitly
apply these episode lists. This annotation does not change trajectories or claim
completed policy evaluation. Normalize using the 40 training episodes only.
