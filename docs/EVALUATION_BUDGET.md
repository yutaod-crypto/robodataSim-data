# HorizonLogic evaluation budgets

**Version 0.1 — proposed, 6 December 2026.** These are recommended settings for
the first 20-task single-arm comparison. Development checks and full runner
enforcement must pass before the configuration is frozen. This document does not
report completed benchmark results. Dual-arm budgets are not set yet.

> **Scope clarification (9 December 2026):** this proposed last-ten protocol
> is separate from the [frozen 40-task OpenVLA / pi0.5 campaign split](FROZEN_TRAIN_TEST_SPLIT_20261203.md).
> The current checkpoints were trained on that fixed-seed grouped split, so
> episodes 40–49 cannot be assumed held out for them. Use the published per-task
> assignments for this campaign; this proposal has not changed those assignments.

For the current grouped-split trained-model campaign, including dual-arm tasks,
use [frozen-campaign execution limits](FROZEN_CAMPAIGN_EVALUATION.md). The older
last-ten proposal and its table below remain a separate comparison protocol.

## Recommended limits

| Item | Budget |
|---|---|
| Test set | Episodes **40–49**, zero-based: **10 starts per task, 200 per method** |
| Attempt | **One continuous rollout per start**; no reset after task failure |
| Robot execution | **1.5 × longest development episode**, rounded up to a whole control step |
| Wall-clock limit | **max(1,000 seconds, 3 × allowed simulation seconds)** per episode |
| CaP-Agent0 | **11 code blocks**, with **9 candidates + 1 synthesis** per generation; visual feedback |
| VLA / WAM | Predict actions until success or the shared limits; no code-block limit |
| ASPIRE development | **Up to 60 debug + 30 validation rollouts and 4 hours per task**; stop at the first applicable cap |
| ASPIRE test | Frozen program/skills; same 10 starts and robot/wall limits; no program repairs |

The 4-hour ASPIRE cap includes reasoning, perception, simulation and validation.
It is a maximum allocation, not an estimate of how long learning will take.
These ASPIRE limits are our proposed bounded profile, not claimed paper defaults.
All methods stop earlier on verified success or an unrecoverable task failure.

The wall cap includes model calls, perception, control and in-episode recovery.
It starts after model/service loading and verified scene reset, and excludes final
video encoding. Record setup and artifact-processing time separately. It is a
resource limit on declared hardware, not a claim that methods use equal compute.
Tune it on development starts only if it cuts off otherwise valid inference; then
publish the revision before any held-out run. Do not extend limits after test failures.

## Per-task robot limits

The table uses only **episode-length metadata for indices 0–39**, verified against
the published dataset payloads. It does not use test lengths. All tasks run at
20 native control steps/second. Count every executed step inside action chunks,
robot API calls, gripper waits and recovery moves. Model thinking does not advance
simulation time in this offline evaluation; real-time control is a separate track.

| Task | Control steps | Simulation minutes | Wall-clock cap (minutes) |
|---|---:|---:|---:|
| battery_orientation | 2,868 | 2.39 | 16.67 |
| delivery_box | 9,185 | 7.65 | 22.97 |
| dishwasher | 6,971 | 5.81 | 17.43 |
| filter_installation | 3,668 | 3.06 | 16.67 |
| fridge_memory | 31,257 | 26.05 | 78.15 |
| label_memory | 9,590 | 7.99 | 23.98 |
| mapping_memory | 16,598 | 13.83 | 41.50 |
| purse_memory | 8,883 | 7.40 | 22.22 |
| connector_recovery | 2,177 | 1.81 | 16.67 |
| lunchbox_cleanup | 11,118 | 9.26 | 27.80 |
| table_setting | 2,586 | 2.16 | 16.67 |
| water_recovery | 2,249 | 1.87 | 16.67 |
| boba_tea_allocation | 15,954 | 13.29 | 39.90 |
| burger_allocation | 20,094 | 16.75 | 50.25 |
| flower_vase_allocation | 15,261 | 12.72 | 38.17 |
| pizza_allocation | 12,855 | 10.71 | 32.15 |
| bench_assembly | 3,522 | 2.94 | 16.67 |
| individual_packaging | 11,982 | 9.99 | 29.97 |
| picture_frame_assembly | 10,043 | 8.37 | 25.12 |
| shelf_assembly | 6,671 | 5.56 | 16.68 |

Exact values, metadata SHA-256 hashes and machine-readable settings are in
[budget_v0.1.json](evaluation/budget_v0.1.json). Dataset baseline: commit `6c083c3d`.
The duration rule is a HorizonLogic recommendation, not a universal benchmark standard.

## Method settings

| Method | Before testing | During testing |
|---|---|---|
| VLA | Train/fine-tune on permitted development demonstrations; select on development validation | Freeze weights and normalization |
| WAM / Fast-WAM | Pin checkpoint and any training, planning and sampling settings | Freeze settings; count all executed control steps |
| CaP-Agent0 / Astra | Freeze audited generic skills, API, model and prompts | Generate and repair code within the same episode; fresh memory at each start |
| ASPIRE / Astra | Learn from its own development executions; select programs on validation | Execute frozen programs; live sensor-based branching allowed |

For VLA/WAM, record the exact checkpoint, precision, action chunk size, executed
chunk length, input views and applicable denoising/planning iterations. Their
numerical inference settings remain model-specific and must be fixed before test
execution. This protocol does not prescribe training epochs or claim equal training cost.

For ASPIRE, use indices **0–29 for debugging and 30–39 for validation**. Repeated
debug attempts count toward the 60-rollout cap. Select at most three finalists
using debug results, then evaluate each on the validation set (at most 30 validation
rollouts total). No candidate edits after validation starts. If validation cannot
finish within four hours, retain the incomplete record and do not cherry-pick a
partially validated candidate. Freeze every task program and any shared skill
library globally before testing starts. Record development task order and shared-skill
provenance. An iterative-debugging-only implementation must not be called full
ASPIRE with evolutionary search.

For CaP-Agent0, use exact `gpt-6-astra`, medium reasoning effort and no model
fallback. The target is the nine-candidate single-model profile. The upstream batch
runner has a 1,000-second timeout; our longer task-dependent wall caps are a
disclosed HorizonLogic adaptation because some tasks allow over 1,000 simulated
seconds. Codex login transport cannot enforce the upstream sampling temperatures
or exact output-token limits, and candidate requests are serialized in our adapter.
Report those differences and actual cost; this is not an exact API reproduction.
The prior three-block, single-candidate development pilot is not the main evaluation.

## Split, observations and scoring

| Rule | Requirement |
|---|---|
| Known overlap | For `connector_recovery`, exclude development episodes **15, 16, 17, 38**, which duplicate test episode 49 |
| ASPIRE overlap adjustment | Connector has 27 debug starts and 9 validation starts; at most 27 validation runs for three finalists |
| Training statistics | Recompute using the permitted training subset only; existing all-50 statistics are not the evaluation training statistics |
| Agent inputs | Live observations, instruction and permitted API/skills only; no expert trajectories/videos, terminal states or collection solvers |
| Sensors | Record all inputs; RGB-D/tool-assisted agents and RGB-only policies are separate observation tracks |
| Success | Trusted simulator task predicate at termination; model-declared completion alone is insufficient |
| Primary metric | Successes / 10 per task; category and overall task-macro means |
| Other metrics | Wilson 95% interval per task, executed steps, wall time, tokens/model calls, GPU time and failure reason |
| Failure | Task failure, code error, robot-step exhaustion and policy timeout count as unsuccessful attempts |
| Infrastructure | At most one documented rerun for a verified external service/process failure, using the identical configuration and seed; preserve both records |

Infrastructure retries must never be triggered merely by an unsuccessful task.
An unresolved infrastructure failure makes the campaign incomplete; report its
count and coverage instead of silently removing it from the denominator or
presenting it as a completed policy comparison. Ordinary budget exhaustion is not
an infrastructure failure.

Ten starts per task give an initial comparison, with 10-percentage-point score
increments. Full initial-state overlap checks and checkpoint-exposure audits remain
required; the known duplicate exclusion alone does not certify complete independence.
The dataset's existing `train: 0:50` metadata is unchanged: evaluators must explicitly
apply this split and the exclusions. The separate `test scene example` package is
not automatically the same set of starts as this last-ten protocol.

Before the main run, archive the configuration/hash, code and model versions,
seeds, hardware, controller mapping, observation track and success-check version.
Publish every selected start's outcome. Any later budget variant needs a separate
label; it must not replace unsuccessful results in the main table.

## Reference setups

| Reference | Relevant convention |
|---|---|
| [CaP-X paper](https://arxiv.org/html/2603.22435v1) | 100 trials per core task; one continuous episode; nine-candidate single-model reasoning |
| [Pinned CaP-X trial loop](https://github.com/capgym/cap-x/blob/acac62fcb1b6f9e02975004a2c729a65e11bffed/capx/envs/trial.py) | `MULTITURN_LIMIT = 10`; zero-based loop permits up to 11 code blocks |
| [Pinned CaP-X runner](https://github.com/capgym/cap-x/blob/acac62fcb1b6f9e02975004a2c729a65e11bffed/capx/envs/runner.py) | 1,000-second trial timeout; our task-dependent wall rule differs |
| [OpenVLA LIBERO evaluator](https://github.com/openvla/openvla/blob/main/experiments/robot/libero/run_libero_eval.py) | 50 rollouts/task; suite-specific action-step limits |
| [ASPIRE](https://research.nvidia.com/labs/gear/aspire/) | Separate development and held-out evaluation; 100 Robosuite, 50 LIBERO-PRO and 25 BEHAVIOR seeds/task |
