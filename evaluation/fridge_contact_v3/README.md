# Fridge exterior placement rules v3

This revision changes scoring only. Robot physics, initial states and training trajectories stay unchanged. Use the same rule version for AMP, ASPIRE, CaP-X, VLA and WAM evaluation.

| Check | Previous rule | Current rule |
|---|---|---|
| Groceries staged outside | Tray contact, fixed XY limits, upright | Tray-floor contact and center of mass over its physical floor; any orientation, no assigned spots |
| Shelf while cleaning | Pad contact, within 4 cm of pad center, nearly flat | Contact with the cleaning pad; no center or orientation test |
| Returned sponge | Within 6 cm of its original position and upright | Within 6 cm of its original position, any orientation |

All three groceries must still be staged simultaneously before shelf removal. Cleaning still requires an empty removed shelf, actual sponge/glass contact and 80% coverage. The shelf must be returned to its ledges. Groceries must return to their remembered support/region, upright. Drawer closure and final gripper release remain required. Outer-door closure is not scored; reinspection is allowed.

The sponge's **6 cm return region remains**: the requested amendment removed its orientation restriction, not its return-location rule. It is explicitly flagged for further review in `../RULE_REVIEW_20261214.md`.

Apply `evaluation.configure(env, 'fridge_memory')` after restoring a fresh environment and history, before any policy action. `profile='original'` reproduces the old checker on a fresh environment. `evaluation_instruction` contains the matching public rules. Never switch profiles during a trial; preserve old outcomes and record `fridge_contact_v3` for new results. The original native source is unchanged.

Validation uses constructed physical positive/negative states and exact-reset/replay checks. Such fixtures are checker tests, not robot success demonstrations or benchmark scores. No successful trajectories are supplied to the policy.
