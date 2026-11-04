# Dual-arm datasets

Categories 1-3 contain twelve complete datasets with 50 episodes per task:
**600 episodes and 3,000 separate camera videos**. The remaining 8 tasks retain
their initial one-episode samples. Total dual-arm inventory: **608 episodes
and 3,040 camera videos across 20 tasks**.

## Category 1: complete conditional datasets

| Task | Episodes | Control steps | Action dimensions |
| --- | ---: | ---: | ---: |
| [task5_toolbox_sorting](../data/01_conditional/dual_arm/task5_toolbox_sorting/README.md) | 50 | 87,164 | 14 |
| [task6_tool_retrieval](../data/01_conditional/dual_arm/task6_tool_retrieval/README.md) | 50 | 209,375 | 18 |
| [task7_breakfast_table](../data/01_conditional/dual_arm/task7_breakfast_table/README.md) | 50 | 522,340 | 18 |
| [task8_vacuum_dustcup](../data/01_conditional/dual_arm/task8_vacuum_dustcup/README.md) | 50 | 167,556 | 18 |

## Category 2: complete memory datasets

| Task | Episodes | Control steps | Action dimensions |
| --- | ---: | ---: | ---: |
| [task13_container_transfer](../data/02_memory/dual_arm/task13_container_transfer/README.md) | 50 | 90,514 | 14 |
| [task14_weight_sorting](../data/02_memory/dual_arm/task14_weight_sorting/README.md) | 50 | 253,787 | 18 |
| [task15_display_restore](../data/02_memory/dual_arm/task15_display_restore/README.md) | 50 | 235,262 | 18 |
| [task16_batch_delivery](../data/02_memory/dual_arm/task16_batch_delivery/README.md) | 50 | 95,864 | 18 |

Category 2 contains container transfer, delayed weight classification, remembered-layout
restoration, and batch delivery. All 50 source episodes per task retain their original
actions, timing, video bytes, task instructions, and source acceptance evidence.


## Category 3: complete branching and recovery datasets

| Task | Episodes | Control steps | Action dimensions |
| --- | ---: | ---: | ---: |
| [task21_table_cleaning](../data/03_branching/dual_arm/task21_table_cleaning/README.md) | 50 | 299,489 | 18 |
| [task22_lamp_clamping](../data/03_branching/dual_arm/task22_lamp_clamping/README.md) | 50 | 141,022 | 36 |
| [task23_candy_packing](../data/03_branching/dual_arm/task23_candy_packing/README.md) | 50 | 203,197 | 19 |
| [task24_jam_jars](../data/03_branching/dual_arm/task24_jam_jars/README.md) | 50 | 514,700 | 18 |

Category 3 contains feedback-driven table cleaning, lamp clamping, candy packing,
and jam-jar recovery. All four retain 50 original episodes and 250 separate camera
videos per task. Task 22 preserves 36 action values: 18 joint/finger position targets
plus 18 explicit Cartesian force-test parameters. Task 23 preserves 19 action values,
including contact-limit mode; original substep controls remain in source evidence.
Tasks 21 and 24 retain their 18 actuator position targets. The task-specific controllers,
observation permissions, phase roles and source acceptance evidence remain authoritative.

## Format and controller contracts

The twelve complete datasets use LeRobot v3.0 at 20 Hz with five independent 480 x 360
RGB views. Each task contains one numeric Parquet shard, standard `meta/` tables and
statistics, and 50 separate MP4s per camera with zero start offsets. Each HTML gallery
shows all 50 episodes. File indices and episode boundaries preserve the source row order.

Tasks 5 and 13 use 14D OSC pose-delta/gripper commands. Tasks 6-8 and 14-16 use 18D
absolute joint/finger targets: arm joints in radians and fingers in metres. Do not
interchange these controllers. State and velocity have 18 dimensions; the original
32D proprioception is retained. Read each task's `provenance/controller.json` and
source policy-input whitelist before training or evaluation. Exporting a camera or
state feature does not expand the benchmark's permitted policy observations.

Each complete dataset includes an English README with loading examples,
`docs/CAMERA_VIEW_SETUP.md`, `docs/camera_rig.json`, `validation.json`,
`portability_check.json`, and `training_compatibility.json`. Calibration preserves
task-specific camera poses and parent bodies; additional source policy-camera records
remain in provenance where available.

Validation covers numeric preservation, all video hashes and headers, official LeRobot
loading outside the source project, future-action chunks, episode-boundary padding,
normalization, and one CPU ACT optimizer step with five full-resolution views.
These are compatibility checks, not policy-performance or physical-deployment results.
Human-review, source-physics, and replay evidence retain their original status.
Large videos were not fully decoded again during publication.

## Loading and review

Install Git LFS and run `git lfs pull` after cloning. Use `lerobot==0.4.4` with
`video_backend="pyav"`; each task README contains a local loading example. Loading
needs no original simulator checkout. Dataset roots follow
`data/<category>/dual_arm/<task>/`.

Open [the dual-arm review index](review/dual_arm/index.html) locally. GitHub displays
HTML source rather than executing the player. MP4 and Parquet files use Git LFS.

## Categories 4-5: retained samples

The remaining 8 tasks each contain one complete episode and five separate videos.
Most use 20 Hz controls. The cake sample retains its original 60 Hz controls with
causal holds of 15 Hz imagery. Plant repotting uses the training HDF5 source only.
Their full local collections are not part of this Category 3 update.

All delivered text and source comments are English. Source archives may describe larger
collections; `meta/info.json` and `provenance/conversion.json` define the published data.
These are development demonstrations without a held-out evaluation split.
