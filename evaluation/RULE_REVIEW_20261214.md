# Single-arm placement-rule review — 2026-12-14

Scope: all 20 single-arm tasks, using the selected runtime constructors/snapshot variants and the default scoring wrappers. This is a source audit of placement/orientation and related return rules, not a claim that every rule has been physically validated. The fridge changes and the five surface-placement amendments below are authorized and applied; the remaining review items are not changed.

## Why the earlier review missed this

The prior supported-placement revision changed eight tasks, while several others retained native rules. Its own README left dishwasher, boba, burger and pizza as candidates. The later preflight checked that instructions matched the existing checker, but did not finish the separate question of whether every condition was reasonable. Fridge's tray orientation, cleaning-pad centering and sponge orientation were disclosed yet wrongly treated as acceptable. An existing/native condition is not a justification for keeping it.

## Changes applied now

| Fridge condition | New requirement |
|---|---|
| Groceries on staging tray | All three together, contacting the tray floor with their centers of mass over it; any heading/tilt, no assigned spots |
| Shelf on cleaning pad | Shelf touches the pad; no centering or flatness/orientation gate |
| Sponge return | Any orientation; existing 6 cm return region retained and flagged below |

History/order, empty-shelf cleaning, actual wiping, 80% coverage, remembered final grocery regions/supports, shelf installation, release and drawer closure remain. Profile: `fridge_contact_v3`, aggregate defaults: `single_arm_scoring_v5`. Do not pool old-rule and new-rule trials as one score.

## Approved amendments and remaining review items

| Priority | Task | Restriction still active | Proposed change | Keep |
|---|---|---|---|---|
| Applied v3 | Boba | Cup center within **2.3 cm** of mat center | Actual mat support/region; no center point | Upright liquid cups, mixture, amount, spill and order |
| Applied v3 | Burger | Bread base within **2.5 cm** of plate center | Support on plate without a center-point requirement | Food support/stack, portions, actual meat cut |
| Applied v3 | Lunchbox | Sponge return within **4 cm** of a fixed point even with sponge-tray contact | Released sponge on its tray, no center point | Waste disposal, cleaning, packed food, lid |
| Applied v3 | Pizza | Brush must have local up-axis cosine **>0.9**, just like the liquid containers | Brush may rest on table in any orientation | Table contact/release; upright containers if needed for spill containment |
| Applied v3 | Connector recovery | Damaged connector must be within **5 cm** of discard center | Inside/supported by discard tray | Correct replacement, sockets and lid |
| Review | Dishwasher | Large vessels upright within **5.7°**, small within **11.5°**; fixed height windows **8 mm** | Validate tilted-but-supported placements; score rack fit/support rather than such tight pose proxies | Capacity, separate bays, rack/door closure |
| Review | Purse memory | Stored purse upright within **8.1°**, despite footprint fit and support | Consider fit/support sufficient, with token retained | Assigned bay, closed storage, recall |
| Review | Fridge | Sponge within **6 cm** of original point; shelf removal latched only after **20 cm** X travel | Consider a visible return region/table support; detect actual shelf extraction from the fridge | Clearing before cleaning and restoring the shelf |
| Review | Table setting | Spoon is still subject to the shared **15°** face-up rule | Consider arbitrary utensil roll if stably supported; retain vessel uprightness | Correct mat and leave-correct-items-alone branch |
| Review | Flower vases | Stem insertion depth at least **45%** of vase depth | Test supported shallower placements before choosing a depth requirement | Stems inside, flower heads outside, water and allocation |

These are not all equivalent: arbitrary center points and brush/sponge orientation are strong relaxation candidates. Rack tilt, insertion depth and mechanical fit require physical counterexamples before changing thresholds. The five rows marked Applied v3 are now implemented in `surface_placement_v3` (aggregate default `single_arm_scoring_v6`). Rows marked Review still require a decision and physical evidence.

## Overview of all 20 tasks

| Category | Task | Placement/orientation finding | Status |
|---|---|---|---|
| Conditional | Battery orientation | Main-axis/polarity, seated battery and cap closure; prior decorative orientation rule already revised | Keep current main-axis profile |
| Conditional | Delivery box | Whole object bounds inside box; lid closed and released; no assigned XY point or object heading | No centering change found necessary |
| Conditional | Dishwasher | Actual bay bounds, but unusually tight upright/height tests | Flagged above |
| Conditional | Filter installation | Millimeter socket seating and keyed lock angles | Mechanical fit; retain pending physical evidence |
| Memory | Purse | Bay containment/any horizontal heading already revised; strict vertical tilt remains | Flagged above |
| Memory | Mapping | Free drawer assignment; supported sandwich stack anywhere on board; face-up layers | Retain memory/assembly rules; no center point remains |
| Memory | Label | Supported stack already revised; scale/tray footprint bounds and label-down orientation remain | Retain containment/concealment; height windows merit physical validation |
| Memory | Fridge | Tray orientation/coordinates, pad center/flatness, sponge orientation | Changed as requested; return region/extraction distance flagged |
| Branching | Water recovery | Mat centering removed; cup upright within 10°, support and liquid checks | Uprightness functional; no center point remains |
| Branching | Table setting | Physical mat support replaces decorative outline/heading; face-up rule remains shared by utensils | Utensil roll flagged |
| Branching | Lunchbox | Assigned food compartments with containment/contact, not exact food pose; sponge center restriction | Sponge centering flagged; compartment assignment is a separate task-rule decision |
| Branching | Connector recovery | Repair staging point already removed; damaged-part discard circle remains | Discard centering flagged; socket tolerances retained |
| Resource | Boba | Cup mat-center circle and upright source containers | Cup centering flagged |
| Resource | Burger | Plate-center gate during assembly; food overlap and cut geometry | Center gate flagged; mechanical/support checks retained |
| Resource | Flower vases | Physical vase membership/contact, depth floor, head clearance; no bouquet target point | Depth threshold flagged for evidence |
| Resource | Pizza | No tool return point, but brush shares container orientation rule | Brush orientation flagged |
| Ordering | Shelf assembly | Parts within 12 mm and 0.12 rad of fixed-base assembly targets, with required supports | Assembly alignment, not decorative centering; retain pending fit evidence |
| Ordering | Individual packaging | Contents fit case volumes, cases fit outer box, closure/order | No assigned center or explicit heading; shape-fit constraints retained |
| Ordering | Picture frame | Frame-relative layers, clips/stand, support; global horizontal heading already removed | Keep assembly checks; upright/roll thresholds require physical evidence if challenged |
| Ordering | Bench assembly | Socket assembly then all four feet supported inside destination; tabletop target-point gate already removed | No center-point change needed |

## Evidence and release handling

- Constructor selection: `test scene example/runtime/horizonlogic_eval/constructors.json`; burger and connector each select more than one frozen source variant.
- Effective defaults: `evaluation/defaults.json`; do not audit native source alone when a wrapper replaces its predicate.
- Fridge source: `custom_tasks/fridge_memory/envs/metrics.py`; amendment: `evaluation/fridge_contact_v3/__init__.py`.
- Boba: snapshot `s2dbb6eb7aa12e33dc3fe`, `envs/allocation.py`.
- Burger: snapshots `s61423d0c7005c1cf0112` and `sfaa2980013a3ed4743cc`, `envs/cucumber_task.py` and `envs/whole_food.py`. The inherited `resources.py` sauce-center test is overridden by physical droplet contact accounting and is not an active finding.
- Lunchbox: canonical `custom_tasks/lunchbox_cleanup/envs/metrics.py`, with assets from snapshot `s9e0c9a2df41cb3c34216`.
- Pizza: snapshot `sacda02057b75465649f7`, `envs/scene.py`.
- Flower: snapshot `s4da825fd387b5f68c21d`, `envs/scene.py`.
- Connector: canonical `custom_tasks/connector_recovery/envs/scene.py`, plus supported-placement wrapper; asset snapshots `s423d448372189016b15a` and `sb0386b51b140492754db`.
- Other amended placement predicates: `evaluation/supported_placement_v2/placement_rules_v2.py` and separate battery/mapping profiles.

Source audit and native predicate-test evidence are retained on T7 under the versioned fridge-contact-v3 and surface-placement-v3 integration directories. Old trials, instructions and scores remain preserved. Re-scoring an old trajectory is only a diagnostic under new rules, not a new policy trial. Public GitHub publication is a separate status from these local changes.

## Required pre-evaluation review

1. Read the effective checker and frozen constructor variants, including intermediate history gates and failure conditions.
2. List every spatial, orientation, stability and ordering restriction. Explain why each is necessary for the actual task. Flag unexplained thresholds even when they are native or already documented.
3. Match the public scene description to the accepted rules. Distinguish temporary staging from final placement.
4. Test legal off-center/rotated placements and illegal unsupported/outside placements in the native simulator. Verify initial states and all camera streams with enhanced visuals.
5. Freeze the scorer, description and source hashes before evaluation. Record pending rule questions explicitly; do not label them resolved merely because preflight loads successfully.

## Validation completed

- 16 native simulator predicate assertions passed: sideways grocery staging, floating/outside rejection, inverted sponge return, off-center tilted shelf/pad contact, real wiping credit, and rejection without staging or pad contact. Other final native predicates remained unchanged.
- All 10 published fridge resets passed exact reset, three RGB-D camera, enhanced-visual-profile, forward-kinematics and four-step deterministic replay checks.
- Default-profile routing and legacy-selection unit checks passed. These checks do not establish policy success or physically validate the other 19 tasks' flagged rules.

## Follow-up correction — approved five-task amendment

The current defaults include all five high-priority replacements in `surface_placement_v3`; the table above records their original restrictions for traceability. See [current rules and validation](surface_placement_v3/README.md). The original eight-task change covered connector table staging but missed damaged-part discard centering. The published description did not expose that remaining condition. The selected ten connector resets contain no damaged-branch examples, so new validation adds a native damaged-branch fixture as well as regression coverage for the earlier staging fix. No benchmark sample or original result is altered.

The enhanced AMP loader also restores a fresh lunchbox history after selecting the scorer. A restoration hook is now used to retain the authorized sponge amendment after that reload; positive/negative tests run through this loader. Loading a scene successfully alone is insufficient evidence that its amended predicates are active.
