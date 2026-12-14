# Reviewed surface-placement rules v3

Default in `single_arm_scoring_v6`, authorized 2026-12-14. Five amendments extend the prior placement revision; the original source and historical profiles remain available for reproduction. The fridge amendment remains separately versioned as `fridge_contact_v3`.

| Task | New rule | Removed rule | Retained |
|---|---|---|---|
| Boba | Cup supported on its own physical mat, center of mass over the mat | 2.3 cm center circle and proxy height window | Uprightness, release, retrieval, recipe, order, allocation, conservation and spill limits |
| Burger | Bottom bread supported on plate floor, center of mass over that floor | 2.5 cm plate-center circle | Face-up bread, food support/overlap, precut variant semantics, meat cutting, portions, release and spill limits |
| Lunchbox | Used sponge released and supported on its tray, center of mass over the tray | 4 cm fixed return-point circle | Waste containment, cleaning, compartment membership, lid and irreversible order rules |
| Pizza | Brush released and touching/supporting on the table in any orientation | Brush uprightness | Sauce/cheese containers upright, all tools released/on-table, allocation, coverage and conservation |
| Connector | Removed damaged bridge released and supported on discard floor, center of mass over that floor | 5 cm discard-center circle | Earlier table-staging amendment, extraction, pillar/bridge seating, repair sequence and lid rules |

Surface support uses actual contacts (up to 1 mm numerical separation; penetrations over 3 mm rejected), with center of mass over the physical support footprint (1 mm allowance). It introduces no target orientation, velocity threshold or timed hold. Existing native orientation/release conditions remain where listed. The older connector table-staging amendment still includes its original settled-state check and 1 cm housing clearance.

Use `evaluation.configure(env, task)` after restoring each fresh environment and deliver `env.evaluation_instruction`. Current public AMP descriptions and runtime task instructions match this profile. If a loader replaces task history after configuration, call `env.evaluation_after_restore()` when provided; the AMP enhanced-scene loader now does so. This is necessary for the lunchbox amendment to survive its enhanced XML/history restoration.

The implementation changes exactly the reviewed predicates, with a guarded source transformation that refuses to apply if the expected expression is missing or duplicated. Burger's precut subclass metadata and both frozen source variants are retained. Native physics, assets, reset states and demonstration trajectories are unchanged.

## Connector correction and coverage

Commit `90163c98` changed connector **table staging only**. Its damaged-part discard condition still used a 5 cm center circle, although the public description simply said to use the tray. This was an incomplete audit, not an older evaluator being loaded. The current release adds the separate discard amendment while preserving the staging wrapper.

The ten selected connector initial states contain no damaged-part cases. Therefore loading all ten is insufficient to test this branch. Validation additionally constructs a native damaged-branch scene and checks accepted off-center support, rejected floating/outside placements, retained extraction, and unchanged other final conditions. These constructed tests are not policy trajectories, held-out successes or extra benchmark samples.

## Release validation

See `validation/summary.json`, `validation/native/`, and `validation/reset-checks.json` for the exact assertions and frozen reset checks. Positive/negative simulator fixtures cover all five changes and the previous connector staging behavior. All selected resets are checked through the actual enhanced AMP loader, including three RGB-D cameras, exact reset, forward kinematics and four-step deterministic replay. Tests do not establish agent success or validate all untouched scoring rules.

Preserve historical scores and report the profile for new evaluations. Do not change scoring inside an episode, count rescoring as a new policy trial, or mix old and revised scores without labeling the protocols. No successful demonstrations or test fixtures are supplied to the agent.

Run unit checks with `python -m unittest evaluation.test_surface_rules evaluation.test_defaults`. With the documented AMP/simulator dependencies installed, run a native fixture with `python evaluation/surface_placement_v3/validate_native.py connector_recovery 1 --repository . --output /tmp/connector-rule-check`. This uses the published initial state for staging, then a separate native damaged-branch constructor. It makes no model calls and does not load expert demonstrations. Use `--package` for a frozen task-specific AMP package.
