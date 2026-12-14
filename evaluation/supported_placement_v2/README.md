# Supported placement scoring v2

This default evaluator revision removes unnecessary centering and heading requirements in eight single-arm HorizonLogic tasks. It replaces pose proxies with region membership and physical support while retaining native memory, ordering, insertion, quantity and closure requirements.

**Historical protocol ID: `supported_placement_v2`.** Current defaults extend this version with [surface placement v3](../surface_placement_v3/README.md). In particular, v2 changed connector table staging but retained the damaged-part discard-center circle; the newer profile corrects that separate omission.

**Protocol ID: `supported_placement_v2`.** Original task source, recorded trajectories, historical results are unchanged. The current aggregate release is `single_arm_scoring_v3`; its separate [battery amendment](../battery_main_axis_v2/README.md) applies to Category 1 battery. Do not combine success rates from different scoring versions.

| Task | Revised placement rule | Retained requirements |
|---|---|---|
| Table setting | Objects supported on their physical placemat, coaster, napkin or trivet; no spoon heading or decorative-outline constraint | Correct object/target; face-up or upright within 15°; initially correct settings protected; serving bowl last |
| Water recovery | Upright cup supported on the mat; no 25 mm centering circle | Correct recovery branch; recover before pouring; at least 60 ml received; at most 10 ml spilled; bottle upright |
| Label memory | Supported, stable package stack on the pad; no 15 mm center alignment | Inspect/conceal, weighing and remembered sorting order; native scale/tray checks |
| Sandwich memory (`mapping_memory`) | Supported ingredient stack anywhere on the board; no 28 mm board-center or 12 mm layer-center gate | Drawer recall and search restrictions; bread–filling–filling–bread sequence; layers face up |
| Purse memory | Purse footprint fits its assigned cabinet bay and rests on its floor; arbitrary horizontal heading allowed | Upright purse; closed storage; retained token; correct recall |
| Connector recovery | Removed bridge rests on the table clear of the housing, with 10 mm clearance; no hidden staging point | Extraction, pillar repair dependencies, socket alignment and lid closure |
| Bench assembly | Four foot footprints inside the marked destination and supported by the table | Connections, exposed-underside assembly, turnover order and release |
| Picture frame | Final upright assembly may face any horizontal heading | Frame-relative layer fit, picture-facing-front, retaining tabs, stand, support and sequence |

The four audit candidates—dishwasher, boba, burger and pizza—retain native rules pending additional physical evidence. Seven other audited tasks retain native rules; battery now uses the separately versioned main-axis rule. The lunchbox any-compartment diagnostic is not adopted by this revision.

## Physical checks

For revised mat placement, the object's center of mass must be at least 2 mm inside the physical supporting surface, with actual supporting contact, no gripper contact, and low motion: linear speed below 0.03 m/s and angular speed below 0.3 rad/s. This is an instantaneous settled-state check, not a new timed hold requirement. Target-contact separation may be at most 1 mm; penetrations beyond 3 mm are rejected. Rim/handle or utensil overhang alone is not a failure.

For stacks, adjacent layers must have supporting contact, the upper load's center of mass must project at least 2 mm inside the lower collision footprint, and the stack must be supported by the board/pad. Sandwich interfaces additionally check the combined center of mass of all layers above that interface. Native upright and release requirements remain. This is a quasi-static support criterion, not proof against external disturbances.

Purse bay containment uses collision geometry and actual divider/back-wall bounds with a 1 mm numerical allowance. Bench foot-region checks use a 2 mm numerical allowance. Assembly insertion tolerances are unchanged. The picture-frame change removes only the global heading term from its native upright test.

## Use with an existing task environment

`placement_rules_v2.py` is a host-side extension to the original HorizonLogic environment classes. It requires their MuJoCo/robosuite runtime, NumPy and SciPy. It is **not a standalone simulator or a full release of Category 2–5 scene assets**. The repository's existing `test scene example` package contains Category 1 only; battery uses the separate main-axis rule, and the other three tasks retain native checks.

Place the repository root on the Python import path, then apply the current default after restoring a fresh frozen initial state and task context:

```python
from evaluation import configure

# env is the original task environment, already reset and restored.
configure(env, task="table_setting")
public_instruction = env.evaluation_instruction
# Deliver this instruction through the policy's declared input interface.
success = bool(env._check_success())
```

Select this profile before any policy action. Never switch scoring inside a trial. To use original scoring, create a fresh environment without applying the extension. Reapply to each newly constructed/restored environment. Table-setting support currently targets asset version 5.

Use `instructions.json` as the authoritative public task wording for this revision. Preserve the ordinary phase cues and observable task assignments. Keep object poses, geometry diagnostics, histories, validation fixtures and successful demonstration trajectories out of agent inputs. Apply the same scoring version to AMP, ASPIRE, CaP-X, VLA and WAM comparisons; do not alter their action or observation interface merely to select a scorer.

For provenance, record the protocol ID, `env.evaluation_scoring_sha256`, native environment source hashes, reset ID/hash, exact delivered instruction, visual profile, cameras and budgets. Status diagnostics include the selected scoring profile. The module supports canonical and frozen environment instances; editing a canonical source file alone is insufficient when a loader imports frozen copies.

## Initial branch changes

The validation covers development episode 0 and held-out episodes 40–49 for each of the eight affected tasks: **88 frozen starts**. These checks do not run held-out policies or access demonstration trajectories.

Two table-setting starts, episodes 42 and 45, contain a spoon originally labelled `disoriented` that is now correctly placed. The extension derives the effective `correct` label, protects that setting under the native leave-correct-items-alone rule, and exposes the original labels and reclassification as host provenance. The original reset files are not edited. No entire task starts completed under the revised checks.

This is a changed task contract, not identical difficulty under a new name. Report branch composition with results; do not compare directly against the old orientation-repair task without disclosing this difference. Additional starts require their own initial-semantics audit.

## Validation and limitations

See `validation/` for native-simulator positive/negative predicate tests, all 88 reset checks, and the enhanced table adapter's three-camera, exact-reset, forward-kinematics and recording checks. Predicate fixtures construct diagnostic placements and park the uncommanded arm clear; they are **not policy trajectories or measured robot success**. The frame tests verify heading invariance while preserving its other conditions; they do not demonstrate a complete physical frame-assembly solution.

The source hash in each validation report identifies the tested checker. No earlier trial has been relabelled as successful. A fresh development trial is required to measure policy performance under this revision, followed by a frozen protocol before held-out evaluation. Training video/action files need no replacement merely to introduce this evaluator; changed task text or labels must be versioned separately.
