# Mapping memory: freely chosen drawers

Protocol: `mapping_free_choice_v1`. Default in `single_arm_scoring_v4`, authorized 2026-12-13.

| Stage | Requirement |
|---|---|
| Pack | Choose any packing order and any drawer assignment. One ingredient per drawer. Both breads are interchangeable. |
| Conceal | All four ingredients fully contained and released; close all four drawers. |
| Recall | Remember the chosen mapping. Open a drawer with a legal next ingredient; no searching another drawer before placement. |
| Assemble | Bread → either filling → other filling → bread. Retrieve and release one ingredient at a time. |
| Finish | Stable, face-up stack supported on the board with adequate overlap. No exact centering. |

The checker learns the actual one-to-one mapping once all ingredients are contained and released. If packing resumes before concealment is complete, it can capture a revised arrangement. Once retrieval begins, the mapping is frozen. Old assignment and packing-order observations retain their array shape but return zeros; no privileged mapping or object poses are exposed during recall.

Wrong first-drawer choice, searching another drawer before placement, multiple new ingredients placed together, wrong layer order or retrieval without the correct drawer choice remain irreversible memory violations. Native stack/containment/release checks apply with the published supported-placement relaxation. Final drawer closure after retrieval is not required. This profile changes no assets, poses, physics, camera configuration, selected test IDs or training trajectories.

Use the published `HeldoutScene` normally; it selects this default after each reset. For a custom native integration:

```python
from evaluation import configure
configure(env, 'mapping_memory')  # fresh restored environment, before actions
print(env.instruction())
```

Original assigned-drawer supported-placement behavior remains reproducible with `profile='supported_placement_v2'`; `profile='original'` selects the original prototype checks. Do not combine scores from different profiles. Existing reports are historical and have not been rescored. The dataset's older demonstration instructions describe its original assigned-mapping collection; use the runtime's current instruction for this evaluation.
