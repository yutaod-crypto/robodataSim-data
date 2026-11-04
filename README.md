# robodataSim-data

Private robot-learning dataset collection. Organization:
`data/<category>/<single_arm|dual_arm>/<task>/`.
Each task directory is an independent, standard LeRobot v3 dataset root.
Reserved folders contain no data until listed in `catalog.json`.

## Category 1 single-arm datasets

The four conditional tasks each contain **50 complete episodes**: **200 episodes,
648,723 timesteps and 600 MP4s** in total. Each camera has a separate video for
each episode. The full LeRobot v3.0 datasets include metadata, statistics,
instructions, provenance, validation and training compatibility reports.
These replace the earlier 10/10/10/12-episode versions at the same task paths.
See [Category 1 details](docs/CATEGORY_ONE.md).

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
commands; filter installation uses eight-dimensional absolute joint-target/gripper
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

[Open the four-task review index](docs/review/index.html). Each gallery uses the dishwasher display format with numbered examples, starting-layout thumbnails, three camera views, seeking and 1×/2×/4× playback.

GitHub displays HTML source. After cloning and `git lfs pull`, open `docs/review/index.html` in your browser. Keep the repository folders together. See the [template and generation guide](docs/REVIEW_GALLERIES.md).


## Dual-arm datasets

Categories 1 and 2 contain eight complete dual-arm tasks with **50 episodes each**:
**400 episodes and 2,000 separate camera videos**. Each view uses 480 x 360 at 20 Hz.
Categories 3-5 retain 12 one-episode samples. Total dual-arm inventory: **412 episodes
and 2,060 videos across 20 tasks**.

Every task README documents its action and observation contract. The complete datasets
include camera guides, conversion validation, relocated loading, and one-step ACT
training compatibility reports. Source actions, timing, and video content are preserved.

Open the [dual-arm review index](docs/review/dual_arm/index.html) after cloning and
running `git lfs pull`. See the [dual-arm dataset guide](docs/DUAL_ARM_DATASETS.md).
