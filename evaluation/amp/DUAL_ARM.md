# Adapting the current setup to dual arm

This release publishes the setup actually used for single-arm evaluation. **It is not a tested dual-arm evaluator.** Reuse the model transport, caching, AMP context policy, run isolation and recording design; implement and validate the robot/task bridge below before reporting dual-arm scores. `run.py` deliberately selects only published single-arm starts.

## What can stay the same

| Component | Reuse |
|---|---|
| Model access | Your Codex account or supported OpenAI-compatible API; credentials remain local |
| Calls | 150 total model decisions per episode, including report calls |
| Context | `context_headroom.py`; login session continuation and exact-image deduplication |
| Episode isolation | Fresh conversation and Python program for every reset; no successful examples |
| Results | Frozen protocol, actual instruction, applied actions, physics states, semantic context and independent replay |
| Runtime | Pinned AMP revision and policy sandbox; one task environment hosts both arms |

## What must change

| Area | Current single-arm code | Required dual-arm port |
|---|---|---|
| Task/reset | `portable_scene.py`, `run_policy.py`, `run.py` use the single-arm registry | Supply the dual task constructor, its matching assets, reset context and selected test manifest. Do not reuse the single-arm split. |
| Robot model | `horizon_adapter.py` exports robot0 and one Panda arm | Export both kinematic trees in one declared common frame; unique arm, joint and hand names. Use AMP `ArmSpec`, `EndEffectorSpec` and `ActionSegment` for both. |
| Actions | Seven absolute joint targets + one gripper value | Explicitly map each arm and gripper to its simulator controller. For two seven-joint Pandas using this controller, use 16 values: `[q0(7), grip0, q1(7), grip1]`. This is a proposed AMP control layout, **not the dataset action layout**. |
| Observations | Seven q values and one hand pose | Both joint vectors, both hand poses and independent gripper readings; consistent arm order and common coordinate frame. |
| Cameras | Three single-arm cameras | Read the task's camera-rig metadata. Category 1 dual datasets describe `overview`, `robot0_eye_in_hand`, `robot0_wrist_lower`, `robot1_eye_in_hand`, `robot1_wrist_lower`. Validate names, intrinsics, depth convention and extrinsics. |
| Gateway | `run_one.py` registers `horizonlogic_panda` and slot `panda` | Register the new two-arm embodiment, matching adapter name and slot. |
| Scoring | Native single-arm evaluator and label-specific failures | Use the native dual-arm task success/history checker; do not infer success from dataset annotations or borrow a single-arm checker. |
| Description | `descriptions/<task>.json` | Describe both robots, arm identity/reference directions, cameras and every scored rule; do not prescribe a demonstration solution. |
| Replay/video | `preflight.py` checks one FK chain; `verify_run.py` expects three videos | Check both chains and all declared cameras; record/replay both arms' commands and all task state. Remove assumptions about seven joints, eight actions and three videos. |

Dual-arm dataset actions can use OSC or other native controls. Inspect each task's metadata/source before converting them; concatenating dataset actions and sending them to a joint-position controller is incorrect. No demonstration actions are needed for a zero-shot AMP run.

The five published dual dataset streams are described as 480×360. The current AMP single-arm sensor input is 800×512 RGB-D. Training-video resolution is not a live-sensor specification: declare the chosen live dual-camera resolution and include it in comparisons. Do not resize RGB without updating camera intrinsics. Enhanced visuals must preserve physical geometry, calibration and meaningful colors/labels.

## Sources collaborators need

Start from the selected task under `data/<category>/dual_arm/<task>/`, including its split metadata, camera-rig metadata and provenance/initial-state files. Some dual-arm READMEs refer to a separate simulator/source delivery. A scene XML or saved-state video replay alone does not provide an interactive task constructor, semantic-state restoration and success checker. Obtain those components from the task maintainer before attempting scored evaluation.

The pinned AMP source has multi-arm embodiment contracts in `src/amp/contracts/embodiment.py` and the capgym bridge in `src/amp/robots/capgym/`. This identifies the interfaces to extend; it is not a claim that every AMP primitive has already been validated with this benchmark's two arms.

## Port acceptance checks

1. Restore each selected reset twice; compare full physics and task context.
2. Compare forward kinematics for **both** hands against the simulator in the common frame.
3. Inspect every RGB/depth view; validate projection and metric-depth conventions.
4. On development scenes, move one arm at a time and operate each gripper independently; verify the other arm is not commanded accidentally. Then validate coordinated motion.
5. Replay a bounded two-arm action sequence and reproduce every state, semantic event and final score.
6. Check scoring rules against the public description; inspect enhanced visuals; run one fresh-agent development smoke test before freezing the port.
7. Report dual-arm results separately with the exact port revision, controller, sensor configuration and budgets. Use 150 calls as the configurable default; choose robot/wall budgets from the dual-task protocol, not the single-arm values.

Publish the port and its evidence before calling it a reproducible dual-arm evaluation setup.
