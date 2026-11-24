# Single-arm LeRobot datasets

Updated 24 November 2026: 20 tasks, 1,000 episodes, 5,307,167 timesteps,
3,000 separate videos. All use LeRobot v3.0 at 20 Hz with three 480 × 360 RGB
streams and pre-action observations. Website previews remain separate assets.

| Category | Task | Episodes | Timesteps | Action dimension |
| --- | --- | ---: | ---: | ---: |
| 01_conditional | [battery_orientation](../data/01_conditional/single_arm/battery_orientation) | 50 | 82,015 | 7 |
| 01_conditional | [delivery_box](../data/01_conditional/single_arm/delivery_box) | 50 | 166,917 | 7 |
| 01_conditional | [dishwasher](../data/01_conditional/single_arm/dishwasher) | 50 | 206,588 | 7 |
| 01_conditional | [filter_installation](../data/01_conditional/single_arm/filter_installation) | 50 | 99,009 | 8 |
| 02_memory | [fridge_memory](../data/02_memory/single_arm/fridge_memory) | 50 | 752,845 | 8 |
| 02_memory | [label_memory](../data/02_memory/single_arm/label_memory) | 50 | 247,442 | 8 |
| 02_memory | [mapping_memory](../data/02_memory/single_arm/mapping_memory) | 50 | 397,477 | 8 |
| 02_memory | [purse_memory](../data/02_memory/single_arm/purse_memory) | 50 | 251,953 | 8 |
| 03_branching | [connector_recovery](../data/03_branching/single_arm/connector_recovery) | 50 | 51,758 | 8 |
| 03_branching | [lunchbox_cleanup](../data/03_branching/single_arm/lunchbox_cleanup) | 50 | 248,108 | 8 |
| 03_branching | [table_setting](../data/03_branching/single_arm/table_setting) | 50 | 59,862 | 8 |
| 03_branching | [water_recovery](../data/03_branching/single_arm/water_recovery) | 50 | 56,002 | 8 |
| 04_resource_allocation | [boba_tea_allocation](../data/04_resource_allocation/single_arm/boba_tea_allocation) | 50 | 439,561 | 8 |
| 04_resource_allocation | [burger_allocation](../data/04_resource_allocation/single_arm/burger_allocation) | 50 | 587,793 | 8 |
| 04_resource_allocation | [flower_vase_allocation](../data/04_resource_allocation/single_arm/flower_vase_allocation) | 50 | 383,114 | 8 |
| 04_resource_allocation | [pizza_allocation](../data/04_resource_allocation/single_arm/pizza_allocation) | 50 | 357,521 | 8 |
| 05_ordering | [bench_assembly](../data/05_ordering/single_arm/bench_assembly) | 50 | 112,622 | 8 |
| 05_ordering | [individual_packaging](../data/05_ordering/single_arm/individual_packaging) | 50 | 357,728 | 8 |
| 05_ordering | [picture_frame_assembly](../data/05_ordering/single_arm/picture_frame_assembly) | 50 | 257,979 | 8 |
| 05_ordering | [shelf_assembly](../data/05_ordering/single_arm/shelf_assembly) | 50 | 190,873 | 8 |

## Checks before publication

- Every numeric row, dtype, shape, index, timestamp, episode boundary, instruction and source action/state/velocity matched.
- Global and episode numeric statistics were recomputed in float64; every task has `provenance/controller.json` at the documented location.
- All 3,000 videos passed fresh resolution, FPS, frame-count, first-frame and last-frame decoding/timestamp checks. Previous full-frame decoding and decoded-RGB statistics checks are retained.
- All 20 tasks passed a fresh official LeRobot three-camera ACT optimization step, including normalization and episode-boundary action padding. This measures training compatibility, not learned-policy quality.
- All 1,000 terminal simulator states passed the task's existing success predicate with recorded history/context. All episode arrays and relevant model/context attributes matched the original attempt carrying successful full action-replay evidence. Full physics replay was not repeated for this release.

Detailed [numeric](release_20261124/numeric-audit.json), [video](release_20261124/video-audit.json), [training](release_20261124/training-audit.json) and [task-success](release_20261124/task-success.json) reports are included. Each dataset includes `publication_validation.json`.

## Controller contracts and limits

Battery orientation, dishwasher and delivery box use seven-dimensional OSC pose
commands; the other 17 tasks use eight-dimensional absolute joint commands.
Keep these controller meanings separate. Robot state and velocity each have nine values.
All episodes remain in the training split. Human visual acceptance is independent
of automated metrics. Selected successful recordings do not establish a solver's
unconditional success rate. Timing updates do not add new randomized initial states. Connector recovery retains 46 unique action/state sequences: episode indices 15, 16, 17, 38 and 49 are identical. The other 19 tasks have 50 unique sequences each. This is not a measure of broader trajectory or scene diversity.

## Download

Run `git lfs pull --include="data/*/single_arm/**"` after cloning, then verify
`SHA256SUMS`. Each task folder is a standalone LeRobot training root.
Open the [review index](review/index.html) after downloading videos.
The dual-arm datasets and portable test scene examples are unchanged by this update.
