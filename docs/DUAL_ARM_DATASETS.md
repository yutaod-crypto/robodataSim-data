# Dual-arm datasets

Categories 1-5 contain twenty complete datasets with 50 episodes per task:
**1,000 episodes and 5,000 separate camera videos**. All task roots now contain
their full 50-episode collections.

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

## Category 4: complete resource-allocation datasets

| Task | Episodes | Control steps | Action dimensions | Control Hz |
| --- | ---: | ---: | ---: | ---: |
| [task28_plant_repotting](../data/04_resource_allocation/dual_arm/task28_plant_repotting/README.md) | 50 | 211,370 | 18 | 20 |
| [task29_cake_decoration](../data/04_resource_allocation/dual_arm/task29_cake_decoration/README.md) | 50 | 513,372 | 18 | 60 |
| [task30_shelf_display](../data/04_resource_allocation/dual_arm/task30_shelf_display/README.md) | 50 | 279,282 | 18 | 20 |
| [task31_repair_kit](../data/04_resource_allocation/dual_arm/task31_repair_kit/README.md) | 50 | 207,257 | 18 | 20 |

Category 4 covers plant repotting, cake decoration, shelf display and repair-kit allocation. All four retain 18 action values. Cake decoration preserves its 60 Hz kinematic next-state joint targets and causal holds of the original 15 Hz imagery; it does not establish dynamic action replay. Plant repotting uses the training HDF5 source only, without a complete soil-particle playback archive. The other three tasks use 20 Hz actuator position targets.

## Category 5: complete ordering-constraint datasets

| Task | Episodes | Control steps | Action dimensions | Control Hz |
| --- | ---: | ---: | ---: | ---: |
| [task37_tea_storage](../data/05_ordering/dual_arm/task37_tea_storage/README.md) | 50 | 141,150 | 18 | 20 |
| [task38_toy_bridge](../data/05_ordering/dual_arm/task38_toy_bridge/README.md) | 50 | 128,050 | 18 | 20 |
| [task39_picture_frame](../data/05_ordering/dual_arm/task39_picture_frame/README.md) | 50 | 188,206 | 18 | 20 |
| [task40_bento_packing](../data/05_ordering/dual_arm/task40_bento_packing/README.md) | 50 | 132,900 | 18 | 20 |

Category 5 covers tea storage, toy-bridge assembly, picture-frame mounting and bento packing. All four retain 20 Hz control timing and 18 absolute joint/finger actuator targets. Source operation order, bilateral roles, support handoffs and synchronization remain unchanged.

## Format and controller contracts

The twenty complete datasets use LeRobot v3.0 with five independent 480 x 360
RGB views. Control timing is 20 Hz except for cake decoration at 60 Hz; its
original 15 Hz imagery is held causally on the control timeline. Each task contains one numeric Parquet shard, standard `meta/` tables and
statistics, and 50 separate MP4s per camera with zero start offsets. Each HTML gallery
shows all 50 episodes. File indices and episode boundaries preserve the source row order.

Tasks 5 and 13 use 14D OSC pose-delta/gripper commands. Tasks 6-8, 14-16, 21, 24, 28, 30-31 and 37-40 use 18D
absolute actuator joint/finger targets: arm joints in radians and fingers in metres. Do not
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

All delivered text and source comments are English. Source archives may describe larger
collections; `meta/info.json` and `provenance/conversion.json` define the published data.
These are development demonstrations without a held-out evaluation split.
