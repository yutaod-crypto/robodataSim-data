# robodataSim-data

Private robot-learning dataset collection. Organization:
`data/<category>/<single_arm|dual_arm>/<task>/`.
Each task directory is an independent, standard LeRobot v3 dataset root.
Reserved folders contain no data until listed in `catalog.json`.

## Single-arm datasets

All five categories contain **20 tasks with 50 episodes each: 1,000 episodes,
6,321,615 timesteps and 3,000 separate camera videos**. Each episode has three
synchronized 480 × 360 RGB streams at 20 Hz. These are LeRobot v3.0 training
datasets with instructions, controller contracts, provenance and validation reports.

Category 1 includes corrected decoded-image statistics. The other 16 tasks include
the same statistics repair; flower and boba videos also include the repaired liquid
and scene visuals. Higher-resolution website previews are separate assets.

See [all single-arm datasets and training checks](docs/SINGLE_ARM_DATASETS.md)
and [Category 1 details](docs/CATEGORY_ONE.md).

## Three-camera views (single arm)

Left to right: **default wrist camera · lower wrist camera · ego camera**.
All three RGB streams are synchronized at 20 Hz, with 480 × 360 pixels per view.

Dishwasher scene at the start:

![Dishwasher initial views: default wrist, lower wrist, and ego](docs/figures/dishwasher_initial.jpg)

The same cameras during manipulation:

![Dishwasher manipulation views: default wrist, lower wrist, and ego](docs/figures/dishwasher_middle.jpg)

See the [camera setup guide](docs/CAMERA_VIEW_SETUP.md) for exact camera poses,
calibration, and reproduction instructions.

## Download

Install Git LFS, clone this private repository using your authorized GitHub account,
then run `git lfs pull` inside the checkout. GitHub ZIP downloads are not the
recommended way to obtain LFS payloads. Verify files using `sha256sum -c SHA256SUMS`.

## Load the dishwasher

Use Python3.12, LeRobot0.4.4, PyTorch2.10.0 and torchvision0.25.0.

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

dataset = LeRobotDataset(
    "local/dishwasher_three_view",
    root=Path("data/01_conditional/single_arm/dishwasher"),
    video_backend="pyav",
)
sample = dataset[0]
```

Nine-dimensional robot observations contain seven arm joints and two finger joints.
Three RGB views are synchronized at20Hz,480×360. **Actions are task-specific:**
battery, dishwasher and delivery use seven-dimensional OSC pose-delta/gripper
commands; the other 17 single-arm tasks use eight-dimensional absolute joint-target/gripper
commands. Read each task's controller and feature metadata before combining data.

See [category1 datasets and controller contracts](docs/CATEGORY_ONE.md).

This repository contains training observations, actions and conversion provenance.
It is not a self-contained MuJoCo scene/replay installation. Source recordings and
matching simulator assets are maintained separately. These selected demonstrations
do not establish a policy success rate or held-out generalization.

See [data organization and benchmark references](docs/DATA_ORGANIZATION.md).
For camera poses, sample views, rendering code and observation/action conventions,
see [reproduce the three-camera data](docs/CAMERA_VIEW_SETUP.md).
No public redistribution license has been assigned by this packaging operation.
<!-- demonstration-review -->

## Review demonstrations

[Open the 20-task single-arm review index](docs/review/index.html). Each gallery uses the dishwasher display format with numbered examples, starting-layout thumbnails, three camera views, seeking and 1×/2×/4× playback.

GitHub displays HTML source. After cloning and `git lfs pull`, open `docs/review/index.html` in your browser. Keep the repository folders together. See the [template and generation guide](docs/REVIEW_GALLERIES.md).


## Dual-arm datasets

Categories 1-5 contain twenty complete dual-arm tasks with **50 episodes each**:
**1,000 episodes and 5,000 separate camera videos**. Each view uses 480 x 360.
Control timing is 20 Hz except for cake decoration, which retains 60 Hz controls
and causal holds of its original 15 Hz imagery.

Every task README documents its action and observation contract. The complete datasets
include camera guides, conversion validation, relocated loading, and one-step ACT
training compatibility reports. Source actions, timing, and video content are preserved.

Open the [dual-arm review index](docs/review/dual_arm/index.html) after cloning and
running `git lfs pull`. See the [dual-arm dataset guide](docs/DUAL_ARM_DATASETS.md).
