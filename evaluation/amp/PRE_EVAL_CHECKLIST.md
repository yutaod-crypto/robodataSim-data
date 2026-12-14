# HorizonLogic: before every evaluation

**Read this file before launching or resuming an evaluation.** Applies to AMP,
ASPIRE, CaP-X, VLA and WAM experiments, including development trials.

## 1. Read the actual evaluation rules first

- [ ] Read the task's success-checker code, task documentation and selected protocol.
- [ ] List every required condition: placement, containment, contact/release,
      ordering, cleaning, articulation, termination and any irreversible failures.
- [ ] Check that the rules are reasonable: physically achievable, consistent with
      the task goal, and understandable from the permitted observations and instructions.
- [ ] Check for arbitrary target poses, excessively tight tolerances, ambiguous
      directions, hidden requirements and disagreement between code and documentation.
- [ ] **Report unreasonable or unclear rules before running the affected test.**
      Explain the issue and proposed correction; do not silently relax the checker.

Use the **original benchmark checks by default**. A user-authorized exception
must have a separate protocol name and result label. Never change scoring midway
through a trial or overwrite an old result with a new rule's score.

## 2. Describe the scene and explain the rules

- [ ] Describe the workspace, relevant objects, fixtures, available tools and task goal.
- [ ] State every scored requirement in the public task description, including
      assigned compartments, required order, release conditions and sticky failures.
- [ ] Define spatial terms using a clear reference, such as “from the robot,
      facing the lid hinge.” Do not assume camera-left means robot-left.
- [ ] Separate required outcomes from optional methods. Do not prescribe an
      unnecessary grasp, path, exact pose or orientation.
- [ ] Verify the **actual instruction delivered to the model**, not just a local
      draft. Save it with the run configuration.

Descriptions explain the task; they must not reveal expert trajectories,
successful action sequences, hidden object poses or investigation-derived hints.
Describe possible scene contents without pretending all randomized instances
have identical contents. For VLA/WAM methods, use the method's supported input
interface and record exactly what task information it receives.

## 3. Use and verify the enhanced scene

- [ ] Select the task's validated enhanced visual profile and record its version.
- [ ] Render the initial state and inspect all observation cameras: RGB, depth
      where used, resolution, orientation, intrinsics and extrinsics.
- [ ] Confirm relevant objects and visual state cues are visible, including
      liquid or stain visualization when applicable.
- [ ] Confirm visual enhancement preserves the intended initial state, robot,
      collision geometry, dynamics and task semantics.

If the enhanced profile is unavailable or fails validation, report that limitation;
do not silently substitute the original scene. Physics changes are a separate
benchmark variant, not merely a visual enhancement.

## 4. Protect the split and prevent solution leakage

- [ ] Verify task IDs and episode IDs against the frozen split manifest.
      Do not infer “last 10” from an arbitrary filesystem listing.
- [ ] Keep development and held-out evaluation separate. Freeze the method,
      instructions and adapter before held-out testing.
- [ ] For agentic runs, prevent access to successful demonstration trajectories,
      expert programs and privileged host diagnostics.
- [ ] For trained models, restrict training/fine-tuning to the declared training
      split; never use held-out demonstrations for tuning or recovery.
- [ ] Start independent tests with fresh model/session/program state. Reuse is
      permitted only when explicitly part of the declared method/protocol.
- [ ] Label a continuation separately; preserve its original state, history,
      scoring rules and prior budget usage. It is not a new independent sample.

## 5. Validate the adapter and freeze the budget

- [ ] Confirm action units, coordinate frames, gripper convention, control rate,
      joint limits and simulator-step accounting.
- [ ] Confirm reset reproduces the intended initial state and task history.
- [ ] Use development smoke checks to verify observations, motion, contacts and
      scoring integration. Do not debug the adapter by tuning against held-out results.
- [ ] Record model/checkpoint, reasoning effort, harness/adapter versions,
      perception configuration, seeds and enabled tools.
- [ ] Set budgets before launch: control steps/simulated time, wall time,
      model/tool calls, retries and development revisions, as applicable.
- [ ] Keep task/environment budgets comparable across methods. Record justified
      method-specific compute budgets separately; identical model-call limits
      are not meaningful for every architecture.

Re-use existing validation evidence when the relevant configuration is unchanged.
Repeat checks when code, assets, cameras, controllers or unexplained failures
invalidate that evidence. Do not increase a held-out trial's budget after seeing
failure; report any authorized extension as a separate experiment.

## 6. Save evidence and monitor the run

- [ ] Save a preflight record using the template below, with protocol and source
      versions/hashes, delivered instructions and validation evidence paths.
- [ ] Enable logs, tool/action traces, per-condition scoring and camera recordings
      where supported. State any recording limitations before launch.
- [ ] Set up durable progress reporting and detect completion, crashes, stalls
      and budget exhaustion. Do not say a trial is running without checking.
- [ ] Preserve failures and update the results/progress document after completion.

## 7. Verify results before reporting success

- [ ] Use the evaluator's result; the agent's own success claim is not sufficient.
- [ ] Report failed conditions, terminal state, termination reason and budget used.
- [ ] Inspect visual evidence and investigate any disagreement with the checker.
- [ ] Distinguish task failure, perception/manipulation failure, adapter/simulator
      defect, and unclear scoring. Do not assign a cause without evidence.
- [ ] Keep post-hoc audits separate from the policy and original result.

### Lesson from the lunchbox trial

The instruction said to discard leftovers before wiping, but the agent labeled
a failed peel removal as successful. Replay showed the peel still on the lunchbox
floor when cleaning began. Closing the lid later did not undo the ordering failure.
The original instruction also omitted assigned food compartments. Future runs
must communicate those assignments and all other rules explicitly. The temporary
“any compartment” exception is **not the default benchmark protocol**.

## Preflight record — save for each run

| Field | Record |
|---|---|
| Run ID / method / model | |
| Stage / task / episode IDs / seed | |
| Split manifest / version | |
| Checker / protocol / source hash | |
| Rules reviewed; issues and resolution | |
| Exact delivered scene/task instruction path | |
| Enhanced profile / assets version | |
| Camera configuration / initial render paths | |
| Adapter validation evidence | |
| Data access and prior-program reuse policy | |
| Step / wall / call / retry budgets | |
| Logs / videos / status / results paths | |
| Outstanding limitations | |
| Ready to run? State evidence or unresolved blocker | |

Do not mark an item complete without evidence. Report missing information plainly.

## Placement-rule review follow-up — 2026-12-14

A native rule or a rule already described to the model is not automatically reasonable.
For each effective checker (including selected overrides and history gates), record:
condition, source, physical/task justification, public wording, and decision.
Test off-center/rotated but physically supported states as well as invalid states.
A successful reset/adapter test is not approval of scoring semantics. Keep unresolved
questions visible; report them before the affected trial. See the 20-task review in
`evaluation/RULE_REVIEW_20261214.md`; only its three requested fridge amendments
are approved in this revision. Do not silently change other tasks or mix rule versions.
