# Current frozen-campaign evaluation rules

**Version 1, 9 December 2026.** This protocol supplies execution limits for all
40 tasks in the current OpenVLA / pi0.5 campaign, including dual-arm toolbox.
It applies the previously documented 1.5-times duration rule to this campaign's
actual permitted training episodes. It does not adopt the separate last-ten split.

## Test membership and inputs

Use the existing [seed-20261203 frozen grouped split](FROZEN_TRAIN_TEST_SPLIT_20261203.md):
40 training / 10 test episodes per task, with the exact published zero-based
`episode_index` lists. Do not redraw, substitute episodes 40–49, or change trained
weights/normalization. Reconstruct and verify the original held-out initial states.
The separately sampled `test scene example` starts are not replacements.

The frozen trained-model observation contract determines policy inputs. Scorer
state, expert actions, terminal reference states and recording-only simulator
state must never reach the policy. Use the pinned repository scoring contract
where supported; record the actual native scorer/simulator version. Missing
scene/controller mappings remain pending and do not become fabricated failures.
A numeric limit here does not establish that a task has a runnable evaluation interface.

## Stops and results

Each declared start gets one continuous rollout. Stop immediately after a native
scorer confirms success, or the environment reports an unrecoverable terminal
failure, or a declared limit is exhausted. A false success predicate on an
intermediate step is not a terminal failure.

- Maximum control steps: `ceil(1.5 * longest of the 40 training episodes)`.
  Count every executed native step, including steps inside predicted action chunks;
  stop partway through a chunk when necessary. Do not use held-out episode lengths.
- Maximum wall seconds: `max(1000, ceil(3 * maximum_control_steps / control_fps))`.
  Start after model loading and verified scene setup. Include inference, perception,
  control, and in-episode recovery; exclude final artifact encoding/validation.
  Stop dispatching new actions at the deadline. If a native call returns after the
  deadline, retain its actual elapsed time and resulting state, and count the case
  as timeout failure; a late success cannot rescue that timeout.
- Success means the native success condition is met before timeout. Native terminal
  failure, exhausted control steps, or policy wall timeout means failure. Preserve
  the final scorer and explicit termination reason for every case.
- Simulator crashes, decoder crashes, disk exhaustion and other infrastructure
  errors are incomplete cases with unknown policy outcome. Preserve artifacts and
  the original exception. At most one documented retry for an external failure
  under the same configuration/seed; never retry an ordinary failed policy attempt.

The limits are resource caps, not a required rollout length. Toolbox is capped at
**2,756 control steps (137.8 simulated seconds at 20 Hz), or 1,000 wall seconds**;
a successful attempt may finish much earlier.

## Retained evidence and scoring

Save every actually executed control action, N+1 state/observation boundaries,
predicted action chunks, initial-state identity, native scorer output and terminal
reason. Keep the episode's success/failure result separately from artifact
validation so media-processing errors cannot erase the execution record.
Record setup, execution and artifact-processing times separately. Recording-only
privileged state is not a model input. Media and storage guards never change limits.

Report every selected start and coverage. Compute a task success rate over its
10 cases only when all 10 are completed; incomplete coverage has no official task
success rate. Overall 40-task success is task-macro averaged only at full coverage.

## Version boundary

The previous local attempt used a blanket 12,000-step limit and did not stop on
first success. Its incomplete artifacts remain under their original protocol;
do not relabel or rescore them as executions of this version. New attempts use a
new frozen evaluation plan/output directory. This is a disclosed user-requested
protocol correction, with no checkpoint selection, retraining, per-test-case
limit adjustment or claim of completed results.

The older [proposed single-arm budget](EVALUATION_BUDGET.md) and its exact numerical
table used training indices 0–39 for a last-ten comparison. That separate proposal
is preserved. Here the formula is applied to each task's actual frozen training
membership, so some numbers differ. This document only defines the trained-model
campaign; it does not silently change CaP-Agent0/ASPIRE development settings.

## Frozen limits

The [machine-readable table](evaluation/frozen_campaign_v1.json) records all
training episode lengths, metadata hashes, model-protocol hashes and limits.
The cake task retains its original 60 Hz timing; unsupported physical closed-loop
interfaces still require validation before any model trial.

| Task | Arms | Hz | Longest training episode | Max control steps | Max wall seconds |
|---|---|---:|---:|---:|---:|
| battery_orientation | single | 20 | 1912 | 2868 | 1000 |
| bench_assembly | single | 20 | 2348 | 3522 | 1000 |
| boba_tea_allocation | single | 20 | 10636 | 15954 | 2394 |
| burger_allocation | single | 20 | 13538 | 20307 | 3047 |
| connector_recovery | single | 20 | 1450 | 2175 | 1000 |
| delivery_box | single | 20 | 6123 | 9185 | 1378 |
| dishwasher | single | 20 | 4740 | 7110 | 1067 |
| filter_installation | single | 20 | 2445 | 3668 | 1000 |
| flower_vase_allocation | single | 20 | 10174 | 15261 | 2290 |
| fridge_memory | single | 20 | 20838 | 31257 | 4689 |
| individual_packaging | single | 20 | 7988 | 11982 | 1798 |
| label_memory | single | 20 | 6393 | 9590 | 1439 |
| lunchbox_cleanup | single | 20 | 8241 | 12362 | 1855 |
| mapping_memory | single | 20 | 11065 | 16598 | 2490 |
| picture_frame_assembly | single | 20 | 6695 | 10043 | 1507 |
| pizza_allocation | single | 20 | 8164 | 12246 | 1837 |
| purse_memory | single | 20 | 5922 | 8883 | 1333 |
| shelf_assembly | single | 20 | 4447 | 6671 | 1001 |
| table_setting | single | 20 | 1724 | 2586 | 1000 |
| task13_container_transfer | dual | 20 | 1927 | 2891 | 1000 |
| task14_weight_sorting | dual | 20 | 5169 | 7754 | 1164 |
| task15_display_restore | dual | 20 | 6589 | 9884 | 1483 |
| task16_batch_delivery | dual | 20 | 1931 | 2897 | 1000 |
| task21_table_cleaning | dual | 20 | 6943 | 10415 | 1563 |
| task22_lamp_clamping | dual | 20 | 3014 | 4521 | 1000 |
| task23_candy_packing | dual | 20 | 6095 | 9143 | 1372 |
| task24_jam_jars | dual | 20 | 10294 | 15441 | 2317 |
| task28_plant_repotting | dual | 20 | 4314 | 6471 | 1000 |
| task29_cake_decoration | dual | 60 | 10528 | 15792 | 1000 |
| task30_shelf_display | dual | 20 | 5592 | 8388 | 1259 |
| task31_repair_kit | dual | 20 | 4624 | 6936 | 1041 |
| task37_tea_storage | dual | 20 | 2823 | 4235 | 1000 |
| task38_toy_bridge | dual | 20 | 2561 | 3842 | 1000 |
| task39_picture_frame | dual | 20 | 3774 | 5661 | 1000 |
| task40_bento_packing | dual | 20 | 2658 | 3987 | 1000 |
| task5_toolbox_sorting | dual | 20 | 1837 | 2756 | 1000 |
| task6_tool_retrieval | dual | 20 | 4343 | 6515 | 1000 |
| task7_breakfast_table | dual | 20 | 10502 | 15753 | 2363 |
| task8_vacuum_dustcup | dual | 20 | 3605 | 5408 | 1000 |
| water_recovery | single | 20 | 1499 | 2249 | 1000 |

## Battery scoring amendment (December 9, 2026)

New runs use [`battery_main_axis_v2`](../evaluation/battery_main_axis_v2/README.md) within `single_arm_scoring_v3`: battery inside, correct main-axis polarity and cap on; no independent battery roll constraint. Budgets and frozen splits in this document are unchanged. Already running frozen trials retain original execution instructions and code, with any retrospective rescoring reported separately under the amended profile.
