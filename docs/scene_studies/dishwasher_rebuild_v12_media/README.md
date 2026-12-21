# Dishwasher v12 — pictures and full demonstration videos

One development demonstration: **4,913 actions, 245.65 simulated seconds, 20 Hz**. The robot loads a plate, a mug and two differently sized bowls, retracts the rack and closes the dishwasher. This is not a 50-episode dataset or a held-out evaluation result. Automated physics/task audits passed; human visual acceptance remains pending.

## Pictures

![Initial scene](closeup_initial.jpg)
![Loaded dishwasher](loaded.jpg)
![Final scene](closeup_final.jpg)
![Bowl rack sizing](correct.jpg)

## Full videos — original 1× timing

These MP4 files are stored with Git LFS. Click to open/download:

- [Close-up, 960×720](closeup.mp4)
- [Task camera](task_camera.mp4)
- [Support camera](support_camera.mp4)
- [Wrist camera](robot0_eye_in_hand.mp4)

For a clone, install Git LFS and run `git lfs pull --include="docs/scene_studies/dishwasher_rebuild_v12_media/*.mp4"`. A GitHub source ZIP can contain LFS pointers depending on repository settings; use the file's Download button or Git LFS if this happens.

The size-specific racks are designed for a 172 mm large bowl and a 120 mm small bowl. A separate upright staging holder helps the plate grasp. See `fit_checks.json` for geometric checks, and the included audit JSON files for the recorded demonstration. Pictures showing an oversized bowl in the wrong rack are fit diagnostics, not successful task examples.

The older selected scene and previously published datasets are not replaced by this media upload. [Reusable background package](../shared_backgrounds_v1/README.md).

All four uploaded MP4s were downloaded again from GitHub LFS and matched the local SHA-256 checksums. See `REMOTE_DOWNLOAD_VERIFICATION.json`.
