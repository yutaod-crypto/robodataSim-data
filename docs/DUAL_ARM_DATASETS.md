# Dual-arm datasets

Category 1 contains four complete datasets with 50 episodes per task: **200 episodes,
986,435 control steps and 1,000 separate camera videos**.
The other 16 dual-arm tasks retain their initial one-episode samples. The repository therefore
contains 216 dual-arm episodes and 1,080 dual-arm camera videos in total.

## Category 1: complete conditional datasets

| Task | Episodes | Control steps | Action dimensions |
| --- | ---: | ---: | ---: |
| [task5_toolbox_sorting](../data/01_conditional/dual_arm/task5_toolbox_sorting/README.md) | 50 | 87,164 | 14 |
| [task6_tool_retrieval](../data/01_conditional/dual_arm/task6_tool_retrieval/README.md) | 50 | 209,375 | 18 |
| [task7_breakfast_table](../data/01_conditional/dual_arm/task7_breakfast_table/README.md) | 50 | 522,340 | 18 |
| [task8_vacuum_dustcup](../data/01_conditional/dual_arm/task8_vacuum_dustcup/README.md) | 50 | 167,556 | 18 |

All four use LeRobot v3.0 at 20 Hz with five independent 480 x 360 RGB views. Each task
contains one numeric Parquet shard, the standard `meta/` tables and statistics, and 50 MP4s
per camera with zero start offsets. The HTML gallery shows all 50 episodes.

Task 5 uses 14D OSC pose-delta/gripper commands. Tasks 6-8 use 18D absolute joint/finger targets.
These action contracts must not be interchanged. State and velocity have 18 dimensions;
the original 32D proprioception is also retained. Read each task's `provenance/controller.json`
and source policy-input whitelist before training or evaluation.

Each full dataset includes an English README with loading examples, `docs/CAMERA_VIEW_SETUP.md`,
`docs/camera_rig.json`, `validation.json`, `portability_check.json` and `training_compatibility.json`.
The reports record source-preserving numeric aggregation, all video hashes and headers, official
LeRobot loading outside the original project, future-action chunks, boundary padding, normalization
and one CPU ACT optimizer step with five full-resolution views. This is data compatibility testing,
not a policy-performance or physical-deployment evaluation. Human-review and source-physics
evidence retain their original status. Large videos were not fully decoded again during publication.

## Loading and review

Install Git LFS and run `git lfs pull` after cloning. Use `lerobot==0.4.4` with
`video_backend="pyav"`; the task README contains a runnable local example. Loading data needs
no original simulator checkout. All task folders follow `data/<category>/dual_arm/<task>/`.
Open [the dual-arm review index](review/dual_arm/index.html) locally. GitHub displays HTML source
rather than executing the player. MP4 and Parquet files use Git LFS.

## Other categories: retained samples

The remaining 16 tasks each contain one complete episode and five separate camera videos.
Most use 20 Hz controls. The cake sample retains its original 60 Hz controls with causal holds
of the source 15 Hz imagery. Plant repotting uses the training HDF5 source only.
The full local collections for these tasks remain separate from this publication.

All delivered text and code comments are English. Source archives may document larger source
collections; `meta/info.json` and `provenance/conversion.json` define each published dataset.
These are development demonstrations, not held-out evaluation splits or policy success rates.
