# Evaluate all 20 single-arm tasks

This release supplies the custom environments, native controllers, assets,
semantic state restoration, published scorers, and three separate camera streams
for **all 20 single-arm tasks × 10 selected test starts**.
The selected episodes are those in `horizonlogic_20261203`, not simply 40–49.
The older 80 Category 1 examples remain separate development scenes.

## Download and install

The repository is private; collaborators need repository read access. Runtime,
assets and selected initial states are ordinary Git files, so downloading training
videos or using Git LFS is not necessary for this evaluation package.

```bash
GIT_LFS_SKIP_SMUDGE=1 git clone --filter=blob:none --sparse \
  https://github.com/yutaod-crypto/robodataSim-data.git
cd robodataSim-data
git sparse-checkout set --no-cone '/test scene example/' '/evaluation/' '/docs/' \
  '/splits/horizonlogic_20261203/single_arm_initial_states/' \
  '/data/*/single_arm/*/provenance/initial_states.json' \
  '/data/*/single_arm/*/provenance/source_evidence/'
python3.14 -m venv .venv-eval
source .venv-eval/bin/activate
python -m pip install -e './test scene example'
export MUJOCO_GL=egl PYNPUT_BACKEND=dummy
python -m horizonlogic_eval.single_arm list
```

Keep the checkout together: this is an editable repository installation, not a
standalone wheel. The pinned runtime is Linux/Python 3.14/MuJoCo 3.9.0. NVIDIA EGL
is the tested headless renderer; other OpenGL backends need appropriate host
libraries. Use a separate model process if a training framework needs another
Python version. No pretrained policy or model-process bridge is bundled.

## Validate the installation

```bash
# Quick: one selected start from each task (no policy inference).
python -m horizonlogic_eval.single_arm validate --limit-per-task 1 \
  --output /tmp/quick-check.json --render-dir /tmp/initial-camera-previews

# Complete: all 200 starts, native control, reset/context/replay and budget checks.
python -m horizonlogic_eval.single_arm validate \
  --output /tmp/full-check.json --render-dir /tmp/initial-camera-previews
```

These are bounded runtime checks, not task-solving evaluations. They execute
three diagnostic hold actions per reset and verify exact repeatability. They do
not load successful demonstrations. Release verification:

| Check | Result |
|---|---|
| Selected starts: load, native steps, exact reset/context/replay, step limit | 200/200 passed |
| Original local environment vs portable runtime: short physics/context/scoring comparison | 20/20 passed |
| Separate cameras rendered | 60 views: 3 for each task |
| Recording, inference timeout, invalid action handling | 3/3 diagnostic cases passed |
| Existing scorer/reporting regression tests | 5/5 passed |

Tests hid the original project/home directory and T7, and disabled networking.
Only the exported repository and installed simulator dependencies were available.
These checks establish runtime portability, not successful task completion by a
policy. Reports: [all 200 starts](../test%20scene%20example/validation/single-arm-runtime.json),
[native parity](../test%20scene%20example/validation/single-arm-native-parity.json),
[runner](../test%20scene%20example/validation/single-arm-runner.json), and
[camera previews](../test%20scene%20example/validation/single-arm-camera-previews.jpg).

## Connect your policy

```python
from horizonlogic_eval import HeldoutScene

# Use an episode printed by `single_arm list` for the selected task.
with HeldoutScene("delivery_box", 1) as env:
    observation, evaluator_info = env.reset()
    env.start()  # Start wall clock BEFORE first policy inference, after model setup.
    while True:
        action = policy(observation)
        observation, reward, terminated, truncated, evaluator_info = env.step(action)
        if terminated or truncated:
            break
```

| Input/action | Contract |
|---|---|
| `task` | Public task and scoring instruction |
| `observation.state` | float32 `[9]`: 7 arm joints, 2 fingers |
| `observation.velocity` | float32 `[9]`, same order |
| `observation.images.robot0_eye_in_hand` | RGB float32 `[3,360,480]`, `[0,1]` |
| `observation.images.wrist_lower` | Separate RGB stream, same format |
| `observation.images.ego` | Separate RGB stream, same format |
| Battery / dishwasher / delivery action | 7-D native OSC pose delta + gripper |
| Other 17 task actions | 8-D native absolute joint targets + gripper |
| Control rate | 20 Hz |

Use your model's own normalization. Dataset/controller gripper commands use the
native robosuite convention, not AMP's `[0,1]` wire convention. Do not send native
actions directly to `mujoco.data.ctrl`. `render=False` omits camera observations
and is intended only for host validation.

The default visual profile changes lights/materials only and retains collision
geometry and the selected reset. `visual_profile="original"` uses the original
materials/lighting. Record the profile used for comparisons. This generic
portable enhancement is a separately named profile; it is not a claim of pixel
identity with earlier task-specific AMP/ASPIRE previews.

## Run and record an evaluation

Provide an importable Python module containing `make_policy()`. It returns a
callable that accepts **only** the observation dictionary and returns **one**
native action per call. For action chunks, keep the unexecuted actions inside
your policy wrapper and return them one at a time; the evaluator checks budgets
and success after each native control step. A fresh policy is created per start.

```bash
python -m horizonlogic_eval.single_arm evaluate \
  --task delivery_box --policy my_policy:make_policy --output ./results-delivery
# Omit --task to run all 20 tasks; --episode selects one published episode.
```

The runner uses the published [frozen campaign budgets](FROZEN_CAMPAIGN_EVALUATION.md),
including the wall clock beginning before the first inference. Linux main-thread
signal handling bounds policy inference. Success after the wall deadline does
not count. The public API exposes the same budget check, but callers implementing
their own loop must bound a blocked policy call themselves. The runner stops on
infrastructure errors and preserves their evidence; it does not automatically
retry them.

Each result folder contains the selected reset/protocol identity, explicit result
and termination reason, native diagnostics, three MP4s, and a compressed JSONL
journal containing the initial boundary followed by every executed action and
resulting physics/semantic state. Thus N executed actions yield N+1 boundaries.
Policy errors/timeouts are failures; simulator/recording errors remain incomplete.
Runtime integration tests do not establish a model's success rate.

## Scoring, history, and leakage

`evaluation/defaults.json` selects the current `single_arm_scoring_v3` profiles:
battery main-axis/cap scoring, supported-placement amendments for their listed
tasks, and native scoring for the others. No success rules are relaxed by this
packaging. Memory history, leftovers/stain state, and resource/liquid context are
restored from the published reset files before rollout; physics state alone is
insufficient for these tasks.

Reset conditions, `env.env`, evaluator `info`, scorer diagnostics and recorded
physics/semantic state are privileged host data. Do not pass them to the policy.
The runner is an evaluator API, **not a security sandbox**: run untrusted/agentic
policy code in an isolated process that can receive only approved observations.
The repository includes no expert demonstration actions or successful programs
inside the runtime package. Training data elsewhere in the repository must remain
outside an agent's permitted filesystem.

## Where the code is

| Component | Path |
|---|---|
| Custom task environments | `test scene example/runtime/custom_tasks/` |
| Frozen constructor snapshots | `test scene example/runtime/custom_tasks/_snapshots/` |
| Selected-state environment wrapper | `test scene example/runtime/horizonlogic_eval/heldout.py` |
| Validation and evaluation CLI | `test scene example/runtime/horizonlogic_eval/single_arm.py` |
| Native controller implementations | `test scene example/runtime/robosuite/controllers/` |
| Current scoring amendments | `evaluation/` |
| Selected-state/assets manifest | `splits/horizonlogic_20261203/single_arm_initial_states/manifest.json` |

Frozen constructor snapshots retain the source environment/assets required for
compatibility with the selected states, rather than silently swapping in a newer
asset variant. Public task modules are also included for inspection. The package
preserves the existing robosuite license and custom-content attribution; it does
not grant a new license to third-party assets.

## Mapping-memory scoring update (2026-12-13)

Current evaluation uses [`mapping_free_choice_v1`](../evaluation/mapping_free_choice_v1/README.md): choose any one-ingredient-per-drawer assignment and any packing order; close all drawers, then retrieve from memory in bread–filling–filling–bread order without searching. Stable supported stacking remains required. The published loader applies this version automatically; historical training trajectories and reports are unchanged.
