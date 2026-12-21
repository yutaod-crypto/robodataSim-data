# Selected background baseline — selected-v1

Approved by the user on 2026-12-19, promoted from shared-environments/v3. This is the canonical selected background package. Make further edits in versioned working copies. Selection covers visual design, not task reachability or policy success. See SELECTION.json.

# Shared environments v3 — marble kitchen and removable boards

Open `index.html` for the current review. Built 2026-12-19. This changes the shared kitchen backgrounds; the selected dishwasher task scene, evaluation rules and datasets remain untouched. Packing-station textures and window-clearance fixes from v2 are retained.

## Kitchen changes
- Eight countertop sections (including main worktop, side counter, sink surround and return) now use white/grey marble. World-XY UVs share a 1.5 m scale across sections. The dining table stays wood.
- Both the older side-counter board and the prep board are independent rigid bodies with free joints, gravity, collision and friction. They can be lifted or pushed; they are not welded to the counter.
- Density assumption 650 kg/m³ gives approximately 1.05 kg for the small board and 2.15 kg for the larger board. Density is editable in `kitchen_options.json`; these are modeling assumptions, not measured assets.
- `kitchen_dining_without_boards.xml` and `kitchen_prep_without_boards.xml` remove the board bodies AND collision geoms.

## Use
Run from this directory with Python, mujoco==3.9.0, numpy and Pillow:

```bash
python view.py kitchen_prep
python view.py kitchen_prep_without_boards
```

To omit boards from the default kitchen files, set `include_cutting_boards` to `false` in `kitchen_options.json`, then rebuild:

```bash
python build.py --source seed --out .
MUJOCO_GL=egl python render.py .
```

To validate the movable-board configuration (with include_cutting_boards=true):

```bash
MUJOCO_GL=egl python check_kitchen.py .
python verify.py .
```

`check_kitchen.py` lets the boards settle, applies a temporary upward test force, releases it, and checks they return to the counter. This is a physics diagnostic, not a robot grasp demonstration. Robot reachability and manipulation are not yet validated. Background fixtures remain static.

`kitchen_validation.json` records lift distances (~7.9 cm), return-height errors and absence of ghost collision geometry in board-free variants. `validation.json`, `support_validation.json` and `rebuild_validation.json` cover smoke tests, support/relocation and reproducibility.

## Material provenance
Marble012 from [ambientCG](https://ambientcg.com/view?id=Marble012), CC0, procedural PBR material. Downloaded color, normal and roughness maps are bundled under `assets/marble/` with SOURCE.json and hashes. Native MuJoCo uses the color map and scalar highlights; downloaded normal/roughness maps are retained for future external rendering. The countertop collision geometry has not changed.

Cutting-board wood reuses the v2 texture library. Native robot assets retain LICENSE.robosuite. Kitchen source provenance is unchanged from v1. See PACKING_MATERIALS.md for the retained packing material configuration, and packing_materials.html for that comparison.
