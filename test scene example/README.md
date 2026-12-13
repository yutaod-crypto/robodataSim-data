# HorizonLogic single-arm evaluation runtime

**All 20 tasks are now available through `HeldoutScene` and the `single_arm` CLI.**
See the [all-20-task guide](../docs/SINGLE_ARM_EVALUATION.md) for the selected 200
held-out starts, installation, policies, recording and scoring. The runtime and
constructor snapshots are in `runtime/custom_tasks/`.

The section below documents the original 80 Category 1 **development examples**.
Their `TestScene` API and example IDs remain separate from the held-out evaluator.

## Legacy Category 1 development examples

This package contains **80 frozen initial states: 20 each for battery orientation,
dishwasher loading, delivery-box packing V2, and filter installation**. It includes
the Panda meshes, textures, task assets, environment code, controllers, success
predicates, and all three training camera views. No files from the author's
computer or training HDF5 recordings are needed to load and run these scenes.

This is a **development evaluation collection**, not a final held-out benchmark
or a measured policy result. Human scene review is pending. The original 80 starts
are preserved; this release does not expand the collection to 100 starts per task.

## Included tasks

| Task | Starts and camera previews |
| --- | --- |
| Battery orientation | [20 scenes](scenes/battery_orientation/) |
| Dishwasher loading | [20 scenes](scenes/dishwasher/) |
| Delivery-box packing V2 | [20 scenes](scenes/delivery_box/) |
| Filter installation | [20 scenes](scenes/filter_installation/) |

Example dishwasher initial state, ego camera:

![Dishwasher test scene](scenes/dishwasher/scene_000/ego.jpg)

## Download just the evaluation package

The repository currently requires authorized GitHub access. This entire package,
including its small saved-state files, is stored in ordinary Git and **does not
require Git LFS**. Install Git, then run:

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --sparse https://github.com/yutaod-crypto/robodataSim-data.git
cd robodataSim-data
git sparse-checkout set "test scene example"
cd "test scene example"
```

For an existing clone, pull the repository and enter the package folder. Keep the
entire folder together when moving it. GitHub ZIP downloads also include the full
test package; extract `test scene example` with all its subfolders. The separate
training datasets under `data/` still use Git LFS and may have different download
requirements or quota restrictions.

## Install the simulator

The recorded simulator uses **Linux, Python 3.14 and MuJoCo 3.9.0**. Use a dedicated
environment: its frozen robosuite 1.5.2 code is included in `runtime/robosuite`.
Do not install a different robosuite over it. Python 3.12 training environments
can use a separate process to exchange observations/actions with this simulator;
an interprocess training-policy bridge is not provided in this release.

```bash
python3.14 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip setuptools
python -m pip install -e .
python -m horizonlogic_eval verify
python -m horizonlogic_eval list
```

Use the editable install above and retain this checkout: scenes and provenance
live beside the runtime, not inside a standalone wheel. Python dependencies are
pinned in `requirements.lock.txt`; the machine also needs working OpenGL drivers.
For headless NVIDIA rendering use `MUJOCO_GL=egl PYNPUT_BACKEND=dummy`. OSMesa
(`MUJOCO_GL=osmesa`) requires the host's OSMesa libraries and has not been tested
for this release. Bitwise image agreement across different GPUs is not promised.

## Inspect and validate

Open `scenes/index.html` in a browser for the 240 separate initial-camera previews
and per-task layout galleries. They are static reset previews, not rollout videos.

On a desktop with a display, open an interactive **static** MuJoCo viewer:

```bash
python -m horizonlogic_eval view --scene scenes/dishwasher/scene_000
```

The viewer lets you inspect geometry and cameras; it does not advance physics.
Do not set `PYNPUT_BACKEND=dummy` for interactive keyboard use.

Run the provided headless integrity/reset/camera/action checks for all 80 scenes:

```bash
MUJOCO_GL=egl PYNPUT_BACKEND=dummy python -m horizonlogic_eval validate --output /tmp/horizonlogic-validation.json
```

Validation checks native relative XML loading, frozen-state reconstruction, exact
same-machine reset repeatability, three camera observations, invalid actions and
step-budget enforcement. It is not a full task-solving or policy-performance test.

## Connect a policy

```python
from pathlib import Path
from horizonlogic_eval import TestScene

with TestScene(Path("scenes/dishwasher/scene_000"), max_steps=20000) as env:
    observation, info = env.reset()
    # action = policy(observation)
    # observation, reward, terminated, truncated, info = env.step(action)
```

The observation contains only:

| Key | Format |
| --- | --- |
| `task` | Task instruction string |
| `observation.state` | float32 `[9]`: seven arm joints, then two finger joints |
| `observation.velocity` | float32 `[9]`, same joint order |
| `observation.images.robot0_eye_in_hand` | RGB float32 `[3, 360, 480]`, range `[0, 1]` |
| `observation.images.wrist_lower` | RGB float32 `[3, 360, 480]`, range `[0, 1]` |
| `observation.images.ego` | RGB float32 `[3, 360, 480]`, range `[0, 1]` |

Control rate is 20 Hz. Apply the trained policy's state/action normalization
separately. The three video views remain separate; there is no combined camera
image. Seeds, object poses, scene identifiers and success labels are excluded from
policy observations. Reset/step `info` is evaluator metadata, not a policy input.

| Task | Action contract |
| --- | --- |
| Battery orientation | 7D OSC: six pose-delta commands plus gripper |
| Dishwasher | 7D OSC: six pose-delta commands plus gripper |
| Delivery box V2 | 7D OSC: six pose-delta commands plus gripper |
| Filter installation | 8D: seven absolute joint targets plus gripper |

The original controller implementations and configurations are bundled. Do not
mix OSC and joint-position actions or reinterpret them as torques.

For a complete bounded evaluation, implement an importable factory such as
`my_policy:make_policy`. It must take no arguments and return a callable
`policy(observation)` that returns one action vector. A fresh policy instance is
created for each scene so recurrent state does not carry across episodes.

```bash
MUJOCO_GL=egl PYNPUT_BACKEND=dummy python -m horizonlogic_eval evaluate \
  --task dishwasher --policy my_policy:make_policy --max-steps 20000 \
  --output /tmp/dishwasher-policy-results.json
```

This development protocol runs every selected scene to the explicit step budget,
without stopping on a transient success. **Final success** is the selected task
predicate at the final step. `ever_success` is a separate diagnostic. Exceptions
count as failures and are recorded; incomplete runs are marked incomplete. The
reported rate uses all requested scenes as denominator. Results record the policy
factory, step budget and package manifest hash. Use identical budgets and scenes
when comparing policies. **20,000 is an example, not an endorsed benchmark limit**;
final per-task benchmark budgets and holdout splits remain to be established.

## What is preserved and what changed

Object identities, task physics, reset states, controllers, task success functions,
camera poses and image resolution match the original collection. Candidates were
drawn from the original task samplers and restricted to observed training support:
recorded pose/joint ranges, orientation families, staging assignments and nearby
layouts. This constrains distribution shift; it does not prove equal sampling
distributions or complete manipulation feasibility.

Only packaging changed: absolute asset references became relative, dependencies
were collected, and a standalone loader/evaluation CLI was added. At runtime the
loader resolves paths relative to the downloaded folder, in memory. Scene XML/state
hashes and all bundled source/assets are checked by the package manifest.

`scenes/*/source_manifest.original.json` records historical source hashes. Paths
beginning `original-source-checkout/` in provenance are historical labels, never
runtime file dependencies. `provenance/source-files.json` maps bundled code to
source files, and `provenance/asset-map.json` maps the robot assets. Original XML
hashes are retained alongside the new portable XML hashes. Saved state files and
preview images are unchanged. Original candidate attempts and rejection reasons
are included. The reset builder and its training HDF5 inputs are not needed to use
this fixed collection and are not included as a regeneration tool.

For the measured release checks and their limits, see `validation/release-check.json`.
Training datasets and website videos are separate and are not replaced by this
package. The legacy example collection covers Category 1 only. All 20 single-arm selected tasks use the new HeldoutScene API; dual-arm environments are outside this runtime release.

## Attribution

The frozen robosuite code and its selected Panda/arena assets are from the local
robosuite 1.5.2 checkout, based on ARISE-Initiative/robosuite. Its original license
is preserved in `licenses/ROBOSUITE-LICENSE.txt`. Custom task source and geometry
are from this project's original Category 1 implementation. This packaging does
not assign a new redistribution license to the project's custom content.

## Current scoring release

The default scoring release is `single_arm_scoring_v3`. Battery uses
`battery_main_axis_v2`: battery inside, correct main-axis polarity, and cap on;
there is no separate battery roll/upright requirement. The other three Category 1
tasks retain native checks. The loader records the selected task profile and
protocol in output, and provides the revised battery instruction in observations.
See [the battery rule](../evaluation/battery_main_axis_v2/README.md).

## Mapping-memory rule update (2026-12-13)

The current mapping-memory default is `mapping_free_choice_v1`: freely choose packing order and one ingredient per drawer, then retrieve from memory without searching in bread–filling–filling–bread order. See [the complete rules](../evaluation/mapping_free_choice_v1/README.md) and [ten-reset loader/replay validation](../evaluation/mapping_free_choice_v1/validation.json). Historical validation reports retain their original scoring version. The runtime now accommodates requested camera sizes above the source XML framebuffer size, including 800×512.
