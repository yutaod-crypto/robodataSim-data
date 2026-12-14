# robodataSim-data

Private robot-learning dataset collection. Organization:
`data/<category>/<single_arm|dual_arm>/<task>/`.
Each task directory is an independent, standard LeRobot v3 dataset root.
Reserved folders contain no data until listed in `catalog.json`.

## Evaluation plan

The current **OpenVLA / pi0.5 campaign** uses a frozen seed-20261203 grouped
**40 train / 10 test split per task**, not the last ten episodes. See the
[40-task split index](docs/FROZEN_TRAIN_TEST_SPLIT_20261203.md) and each task's
`meta/splits/horizonlogic_20261203.{json,csv}` for explicit episode labels.
The [current campaign evaluation rules](docs/FROZEN_CAMPAIGN_EVALUATION.md) define
success-first stopping and training-derived step/wall limits for all 40 tasks.

The separate [proposed evaluation budgets](docs/EVALUATION_BUDGET.md) describe a
last-ten split, per-task robot/time limits, and VLA, WAM, CaP-Agent0 and ASPIRE
settings. That proposal is not the split used by the current trained checkpoints;
it remains pending development validation, not completed benchmark results.

## Single-arm evaluation runtime

The [all-20-task evaluation guide](docs/SINGLE_ARM_EVALUATION.md) provides
installation, native environments/controllers, current scoring, context restoration,
three-camera observations and a bounded policy runner for all **200 selected
single-arm test starts**. No training recordings are needed.

## AMP agent evaluation

The [portable AMP setup](evaluation/amp/README.md) includes the simulator adapter,
account/API transports, caching/context settings, descriptions, recordings and a
configurable **150-call** limit. Label memory has campaign-parity validation;
the shared bridge has bounded checks across all 20 single-arm tasks.
The [dual-arm adaptation guide](evaluation/amp/DUAL_ARM.md) explains how to extend
this setup; dual-arm execution is not yet validated by this package.

## Test scene examples

The [single-arm test initial states](docs/SINGLE_ARM_INITIAL_STATES.md) provide
the **200 frozen test starts (10 per task)** using the same per-task provenance
organization as the dual-arm data. They include object poses, physics states,
task context, scene XML, shared assets and a reset-loading example.

The separate [test scene example](test%20scene%20example/README.md) folder contains
80 Category 1 single-arm initial states, their required assets and frozen simulator
code, three-camera previews, installation instructions, and a policy evaluation
interface. These are development scenes with human review pending, not additional
training demonstrations or measured policy results. The package has its own
integrity manifest and can be downloaded without the training-video collection.

## Single-arm datasets

Updated 24 November 2026: **20 tasks × 50 episodes = 1,000 episodes,
5,307,167 timesteps and 3,000 separate camera videos**. The updated trajectories
shorten unnecessary travel and pauses while retaining successful task completion.
All use LeRobot v3.0, three synchronized 480 × 360 RGB streams at 20 Hz,
with numeric statistics recomputed from the final trajectories.

All 1,000 episodes passed fresh final-state task scoring and exact binding to
successful prior action replay. All-row format/source checks, all-video boundary
checks and three-camera ACT training compatibility checks passed. Human visual
review is separate from automated scoring.

See [single-arm datasets and validation](docs/SINGLE_ARM_DATASETS.md).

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

The `data/` folders contain training observations, actions and conversion provenance;
they are not self-contained MuJoCo scene/replay installations. The separate
[test scene example](test%20scene%20example/README.md) package supplies the simulator
and assets for its 80 Category 1 starts. Source recordings and simulator setups for
other tasks remain separate. Selected training demonstrations do not establish a
policy success rate or held-out generalization.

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

## Versioned single-arm evaluation rules

The current default is `single_arm_scoring_v6`. [Surface placement v3](evaluation/surface_placement_v3/README.md) removes unnecessary centering in boba, burger, lunchbox and connector discard, and removes brush orientation in pizza. [Fridge contact v3](evaluation/fridge_contact_v3/README.md) removes staging orientation/point targets, cleaning-pad centering/flatness and sponge-return orientation. [Mapping free choice](evaluation/mapping_free_choice_v1/README.md), [battery main-axis v2](evaluation/battery_main_axis_v2/README.md), and the other [supported placement](evaluation/supported_placement_v2/README.md) amendments remain active. See the [20-task rule review](evaluation/RULE_REVIEW_20261214.md) for restrictions still under review.

Use `from evaluation import configure; configure(env, task)` after restoring a fresh environment, then deliver `env.evaluation_instruction` for revised tasks. The portable task runtime is in [test scene example](test%20scene%20example/README.md). Record the rule profile with each result; do not mix historical and revised scores. Training trajectories and historical trial evidence are unchanged.
