# Shared environments v2 — packing-station surface materials

Current review: `index.html`. This revision responds to the request for realistic textures, not more objects. The packing station uses the original v1 object set. The unselected geometry-expansion experiment is stored separately at `../archive/geometry-expansion-not-selected`.

## Changes
- Pegboard ends 49 cm before the window sill; shelf begins 12 cm after it. The same layout correction applies to the repair workbench because it shared that error.
- Packing station: downloaded wood, blue painted metal, clean metal, cardboard, plaster and concrete surface color maps. No additional equipment or task props.
- Cubic texture mapping with texuniform=false avoids the starburst distortion seen with unit-object mapping. Contrast/exposure adjustments and a seam-free crop of painted metal are reproducible in `apply_materials.py`.
- Focused shadow bounds and an 8192-pixel shadow map reduce jagged shadow artifacts.
- Less intense headlight/key fill preserves visible surface detail. Other rooms retain their previous materials.
- Original and corrected geometry remain archived; no datasets or benchmark runs changed.

## Run / reproduce
From this folder, with mujoco==3.9.0, numpy and Pillow installed:

```bash
python view.py packing_station
python build.py --source seed --out .
MUJOCO_GL=egl python render.py .
MUJOCO_GL=egl python compare_materials.py .
python verify.py .
```

The builder reapplies material changes automatically. `packing_station_flat.xml` is the corrected layout with original materials; `packing_station.xml` is the material revision. Camera viewpoints and physical geometry are identical between these two. `appearance.json` controls baseline lighting; final packing overrides are in `apply_materials.py`.

## Evidence and limits
`material_validation.json` compares physical arrays and a 1-second controlled rollout between flat and textured versions, plus explicit window clearance. `validation.json` records smoke tests, and `support_validation.json` records portable loading and surface support. These are background checks, not task reachability/success certification. Background furniture remains static.

MuJoCo native rendering uses the diffuse/color maps plus scalar specular/shininess settings. It does not implement the downloaded PBR normal and roughness maps. Those source maps are retained for future external-renderer integration; no Blender or other renderer was substituted for these previews. Primitive geometry and hard shadows remain visible; this is a material improvement, not a claim of photographic realism.

## Materials / provenance
See `assets/real-surfaces/SOURCES.json` for URLs, licenses and hashes. Poly Haven supplied Wood Table 001, Blue Metal Plate, White Plaster 02 and Concrete Floor 02. ambientCG supplied Cardboard004 and Metal041A, which are procedural PBR materials, not photographic scans. All these sources declare CC0. The downloaded rusty Metal Plate candidate was inspected and rejected for the shelf; it is retained as an unused source, not applied.

Derived PNGs are under `assets/derived/`. Downloaded masters also live at `../../shared-materials/real-surfaces-v1`; the complete runtime copy is bundled here for portability. Native Panda and existing kitchen provenance remains under LICENSE.robosuite and the v1 documentation. This does not change project-level asset licensing.
