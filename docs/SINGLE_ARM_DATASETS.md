# Single-arm LeRobot datasets

Published 4 November 2026. All 20 tasks contain 50 episodes, totaling 1,000
episodes, 6,321,615 timesteps and 3,000 MP4s. Each episode has three separate
RGB streams: `robot0_eye_in_hand`, `wrist_lower`, and `ego`, at 480 × 360 and
20 Hz. Videos start at zero; numeric observations precede their paired actions.

| Category | Task | Episodes | Timesteps | Action dimension |
| --- | --- | ---: | ---: | ---: |
| 01_conditional | [battery_orientation](../data/01_conditional/single_arm/battery_orientation/README.md) | 50 | 94,804 | 7 |
| 01_conditional | [dishwasher](../data/01_conditional/single_arm/dishwasher/README.md) | 50 | 244,355 | 7 |
| 01_conditional | [delivery_box](../data/01_conditional/single_arm/delivery_box/README.md) | 50 | 170,157 | 7 |
| 01_conditional | [filter_installation](../data/01_conditional/single_arm/filter_installation/README.md) | 50 | 139,407 | 8 |
| 02_memory | [purse_memory](../data/02_memory/single_arm/purse_memory/README.md) | 50 | 361,417 | 8 |
| 02_memory | [mapping_memory](../data/02_memory/single_arm/mapping_memory/README.md) | 50 | 505,632 | 8 |
| 02_memory | [label_memory](../data/02_memory/single_arm/label_memory/README.md) | 50 | 327,710 | 8 |
| 02_memory | [fridge_memory](../data/02_memory/single_arm/fridge_memory/README.md) | 50 | 807,444 | 8 |
| 03_branching | [water_recovery](../data/03_branching/single_arm/water_recovery/README.md) | 50 | 79,421 | 8 |
| 03_branching | [table_setting](../data/03_branching/single_arm/table_setting/README.md) | 50 | 81,561 | 8 |
| 03_branching | [lunchbox_cleanup](../data/03_branching/single_arm/lunchbox_cleanup/README.md) | 50 | 265,240 | 8 |
| 03_branching | [connector_recovery](../data/03_branching/single_arm/connector_recovery/README.md) | 50 | 57,997 | 8 |
| 04_resource_allocation | [boba_tea_allocation](../data/04_resource_allocation/single_arm/boba_tea_allocation/README.md) | 50 | 553,250 | 8 |
| 04_resource_allocation | [burger_allocation](../data/04_resource_allocation/single_arm/burger_allocation/README.md) | 50 | 658,410 | 8 |
| 04_resource_allocation | [flower_vase_allocation](../data/04_resource_allocation/single_arm/flower_vase_allocation/README.md) | 50 | 446,884 | 8 |
| 04_resource_allocation | [pizza_allocation](../data/04_resource_allocation/single_arm/pizza_allocation/README.md) | 50 | 455,942 | 8 |
| 05_ordering | [shelf_assembly](../data/05_ordering/single_arm/shelf_assembly/README.md) | 50 | 230,872 | 8 |
| 05_ordering | [individual_packaging](../data/05_ordering/single_arm/individual_packaging/README.md) | 50 | 377,974 | 8 |
| 05_ordering | [picture_frame_assembly](../data/05_ordering/single_arm/picture_frame_assembly/README.md) | 50 | 328,558 | 8 |
| 05_ordering | [bench_assembly](../data/05_ordering/single_arm/bench_assembly/README.md) | 50 | 134,580 | 8 |

## Training format and validation

The full local audit checked every numeric row, numeric statistics, source action
and joint-state fidelity, episode boundaries, instructions and camera references.
All 20 datasets passed a fresh official LeRobot 0.4.4 three-camera ACT optimization
step, including normalization and action padding at episode boundaries. This tests
training execution, not learned policy quality or language conditioning.

Image statistics use decoded RGB pixels with float64 accumulation. This replaces
the earlier single-arm uint8-variance results in both global and per-episode
metadata. Numeric actions and robot states are preserved. Each task includes
`image_statistics_validation.json`, `validation.json`, `portability_check.json`
and `training_compatibility.json`. Earlier full-frame video decoding and sampled
source-versus-video comparisons are retained as audit evidence; publication does
not claim a new full-frame visual review.

## Action contracts and limitations

Battery orientation, dishwasher and delivery box use seven-dimensional OSC pose
delta plus gripper commands. The other 17 tasks use eight-dimensional absolute
arm joint targets plus gripper. Do not combine them under one action interpretation.
Robot state and velocity each contain nine values. Match each controller contract.

All 50 episodes are currently in the training split; no held-out evaluation split
is declared. Human visual review status is preserved separately from task metrics.
Connector recovery contains 46 unique robot trajectories across 50 episodes:
indices 15, 16, 17, 38 and 49 repeat one action/joint trajectory. The episodes are
retained and this diversity limitation is documented. New initial-state-diversity
candidate collections remain separate and are not included in this publication.

## Download and review

Run `git lfs pull` after cloning. For only single-arm data, use
`git lfs pull --include="data/*/single_arm/**"`. Check the downloaded files against
the repository's `SHA256SUMS`. Every task folder is an independent LeRobot root.

Open the [single-arm review index](review/index.html) after downloading videos.
See the root README and each task README for official loader examples.
