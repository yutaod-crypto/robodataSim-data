# Dual-arm datasets: initial one-episode upload

This initial upload contains 20 dual-arm tasks, one complete LeRobot v3.0 episode per task, and five separate 480x360 RGB camera videos per episode. The full local collections retain 50 episodes per task; they are not included in this initial upload.

Each task directory follows `data/<category>/dual_arm/<task>/`, with `data`, `meta`, `videos`, `provenance`, `review`, README.md and validation.json. Data rows preserve source actions, 18D joint state/velocity and original proprioception. Read each controller contract: action dimensions differ across tasks. All textual delivery contents are English.

Use LeRobot 0.4.4 with `video_backend="pyav"`. Open [the sample review](review/dual_arm/index.html) locally after `git lfs pull`. GitHub displays HTML source rather than running the player. MP4 and Parquet files use Git LFS.

Most tasks use 20 Hz controls. The cake task keeps its original 60 Hz controls and causally holds 15 Hz source imagery. Plant repotting uses the training HDF5 source only. Source benchmark observation permissions remain unchanged. The archived source contract describes the full source collection; meta/info.json and conversion.json describe the selected one-episode upload.

These are development demonstrations, not a held-out evaluation split or evidence of policy performance. The conversion retains original task/physics QA rather than claiming new simulation validation.
