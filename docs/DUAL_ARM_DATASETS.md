# Dual-arm datasets

Categories 1 and 2 contain eight complete datasets with 50 episodes per task:
**400 episodes and 2,000 separate camera videos**. The remaining 12 tasks retain
their initial one-episode samples. Total dual-arm inventory: **412 episodes
and 2,060 camera videos across 20 tasks**.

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

## Format and controller contracts

The eight complete datasets use LeRobot v3.0 at 20 Hz with five independent 480 x 360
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

## Categories 3-5: retained samples

The remaining 12 tasks each contain one complete episode and five separate videos.
Most use 20 Hz controls. The cake sample retains its original 60 Hz controls with
causal holds of 15 Hz imagery. Plant repotting uses the training HDF5 source only.
Their full local collections are not part of this Category 2 update.

All delivered text and source comments are English. Source archives may describe larger
collections; `meta/info.json` and `provenance/conversion.json` define the published data.
These are development demonstrations without a held-out evaluation split.
