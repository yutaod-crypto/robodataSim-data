# Single-arm test initial states

**20 tasks × 10 starts = 200 initial states**, matching the existing
`horizonlogic_20261203` split. These are the explicitly selected test episodes,
not the last ten episodes and not the older development examples.

The data follows the dual-arm datasets' per-task provenance organization:

```text
data/<category>/single_arm/<task>/
  provenance/initial_states.json                 # episode-to-file index
  provenance/source_evidence/
    conditions/demo_0007.json                    # task context at reset
    scenes/demo_0007.xml                         # matching MuJoCo scene
    initial_states/demo_0007.npz                 # exact saved physics state
    initial_states/demo_0007.json                # readable world poses/joints
    camera_calibration/demo_0007.json            # three original cameras
```

`demo_0007` means LeRobot `episode_index=6`. Every manifest also records the
original `source_demo`; do not infer that source name from the new filename.
Only the ten test episodes per task are included. LeRobot tables, videos,
training data and split assignments are unchanged.

Shared mesh/texture assets are in
[`splits/horizonlogic_20261203/single_arm_initial_states/assets`](../splits/horizonlogic_20261203/single_arm_initial_states/assets).
XML references are relative. Keep these assets when copying the reset data.
There is no dependency on the author's recordings, home directory or T7 mount.

## Download and check

The repository is private: use an account granted access. The following sparse
checkout downloads reset files and documentation without the training videos.
All initial-state files and assets are ordinary Git files, not LFS pointers.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --sparse \
  https://github.com/yutaod-crypto/robodataSim-data.git
cd robodataSim-data
git sparse-checkout set --no-cone '/evaluation/' '/docs/' \
  '/splits/horizonlogic_20261203/single_arm_initial_states/' \
  '/data/*/single_arm/*/provenance/initial_states.json' \
  '/data/*/single_arm/*/provenance/source_evidence/'

python -m venv .venv-reset
. .venv-reset/bin/activate
pip install mujoco==3.9.0 numpy pillow
python evaluation/load_initial_state.py --verify-all
MUJOCO_GL=egl python evaluation/load_initial_state.py \
  --task battery_orientation --episode 6 --render-dir /tmp/battery-start
```

The last command creates separate `robot0_eye_in_hand.png`, `wrist_lower.png`
and `ego.png` images at 480×360. Rendering requires a working OpenGL backend;
`MUJOCO_GL=egl` is for headless Linux. The non-rendering validation does not
require a GPU. Validated with Python 3.14 and MuJoCo 3.9.0.

## Use in a test

```python
from evaluation.load_initial_state import load

model, data, context, record = load("battery_orientation", 6)
# model/data are at the exact frozen initial physics state.
# Connect your simulator controller here; no successful trajectory is loaded.
```

The saved vector is `[time, qpos, qvel, act]`, in the accompanying XML's model
order. Readable body poses use world metres and **wxyz** quaternions.
`initial_state.npz` also preserves task-specific arrays where present, such as
stain opacity and liquid amounts. The loader restores stain opacity; liquid
transfer and other semantic updates require the task environment below.

**For scored benchmark rollouts, use the matching native task environment and
controller.** This addition supplies reset data, assets and a physics loader;
it does not add a replacement environment or scorer for all 20 tasks. As with
the dual-arm source contract, the LeRobot dataset alone is not a full simulator
evaluation installation. The existing portable `test scene example` runtime
only covers four Category 1 tasks, not all 20 tasks.

Integration order for an existing task environment:

1. Construct the matching task variant using the condition JSON. Load the
   packaged XML through `reset_from_xml_string`; `resolved_xml(record)` in the
   loader resolves its assets for an XML-string API.
2. Reset the simulator, apply the saved flattened state and call `forward()`.
3. Restore task context: `frame_zero_context` takes precedence over
   `initial_context`. Most tasks use `restore_episode_context`; burger uses
   `restore_context`. Fridge also restores `original_slots` and `FridgeHistory`
   from `history_context`; lunchbox restores `active_scraps`, `LunchboxHistory`
   and `stain_alpha`. These histories are necessary for correct task scoring.
4. Refresh/reset robot controllers before applying a new policy's actions.
   Battery, dishwasher and delivery use 7-D OSC commands; the other tasks use
   8-D absolute joint-target/gripper commands. **Do not write those commands
   directly into MuJoCo `data.ctrl`.**
5. Use the published [scoring defaults](../evaluation/defaults.json) and
   [campaign budgets](FROZEN_CAMPAIGN_EVALUATION.md). Reset files do not change
   the success rules or supply a success result.

Condition files preserve reset-time context for the trusted evaluator. They
may contain hidden labels, memory targets or historical instruction wording.
They are **not automatically permitted policy observations**. Use the current
scoring/scene descriptions for policy instructions, and do not show privileged
context to the agent.

## Validation

See the [validation report](../splits/horizonlogic_20261203/single_arm_initial_states/validation.json)
and [complete episode/asset manifest](../splits/horizonlogic_20261203/single_arm_initial_states/manifest.json).
Checks cover source hashes, published split membership, exact physics state,
world body poses, repeated reset, relative asset resolution and cameras. They
are reset-portability checks, not policy success or end-to-end evaluation results.
