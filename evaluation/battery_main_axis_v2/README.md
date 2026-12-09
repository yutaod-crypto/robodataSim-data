# Battery main-axis and cap-closure rule (v2)

**Profile: `battery_main_axis_v2`. Default release: `single_arm_scoring_v3`. Adopted December 9, 2026.** Applies to the single-arm `battery_orientation` task only.

The goal is to put the battery inside with the correct main direction/polarity and put the cap on. Exact battery roll orientation is not required.

| Requirement | Success check |
|---|---|
| Battery inside | Existing slot footprint and seating-height tolerances |
| Main direction / polarity | Battery local +X dot compartment local +X >= 0.7 |
| Cap on | Cap covers the compartment within existing XY tolerances, is at closed height (within 15 mm), and is roughly level (up-axis dot >= 0.8) |
| Battery roll / right side up | No separate requirement |

All three required conditions must hold together at the scored final state. A cap placed beside the compartment, left open, or held high fails. A closed cap with a missing battery or reversed terminal polarity also fails. This amendment removes only the old battery local-Z/up-axis threshold of 0.7; it does not remove cap closure or insertion checks. The retained cap check is a position/height/level predicate, not a new contact or latch sensor.

## Task description supplied to the policy

See [instructions.json](instructions.json) for the exact public wording. It explicitly allows roll about the correctly aligned main axis and requires the cap to cover the compartment.

## Use

```python
from evaluation import configure
configure(env, task="battery_orientation")  # fresh restored environment
instruction = env.evaluation_instruction
success = bool(env._check_success())
```

The downloadable `test scene example` package also uses this battery rule by default, including its sparse success reward. Its other three task predicates are unchanged. For legacy reproduction, use a fresh environment and `configure(env, task="battery_orientation", profile="original")`. Select the rule before actions; do not change it during a rollout.

## Provenance and comparisons

This change was authorized after reviewing a failed original-score rollout: the battery was inside with correct main-axis polarity and the cap closed, but its roll failed the original upright gate. That episode passes this revised rule. Re-score **every** comparable battery episode consistently, retain the original score, and label retrospective results as post-hoc rescoring. Do not present them as results of agents originally instructed under this rule. The running December 9 batch retains its frozen original instructions and code; a host-only reporter computes amended scores separately. Subsequent campaigns must deliver the revised instruction before starting.

Training videos/actions, frozen split assignments, initial states, cameras, physics and budgets are unchanged. This revision affects no dual-arm task. Pin the repository commit, scoring profile, instruction and reset hashes when reporting results.

## Validation

`test_battery_rules.py` checks cap closure, insertion, polarity, unrestricted roll, legacy scoring and invalid profile selection. `validation.json` records eight native-simulator predicate checks and checks that all 20 portable battery starts remain unsolved. Constructed predicate fixtures validate the checker, not robot manipulation success.
