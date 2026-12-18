# Dishwasher kitchen scene and lighting (v3)

This is an authored Blender kitchen-environment study based on visual references from the Embodied First Exam task gallery. The kitchen cabinetry, counters, wall tiles, wood surfaces, and lighting were built for this project; no EFE scene assets were copied. The reference gallery is at <https://www.embodied-first-exam.ai/tasks/>.

## Files

- `kitchen_layout.blend`: self-contained editable Blender scene with the kitchen layout, materials, lights, original task/robot geometry used for visual composition, and the overview camera.
- `preview.png`: 1600 × 1000 Cycles render of that scene.
- `render_scene.py`: re-renders the saved scene with Blender's Cycles CPU renderer (160 samples).

Open the `.blend` file in Blender to inspect or edit the modeled kitchen and light sources. To render from a shell, run `blender -b -t 8 --python render_scene.py` from any directory; the script resolves its files relative to itself.

## Scope and provenance

The kitchen background is constructed from Blender geometry and procedural materials: an L-shaped counter, lower and upper cabinets, a tall pantry cabinet, tiled backsplash, trim, and cabinet lighting. Window daylight, room fill, ceiling bounce and warm cabinet lights are scene light sources. The task objects, robot, and their pose are included only to show the kitchen in context and are inherited from the source benchmark scene; this file does not replace or modify their model files.

This is a static visual scene. The added kitchen background has not been converted into MuJoCo collision geometry, and this preview has not been validated for robot reachability or collision, nor integrated into training or evaluation rendering. The Blender render is not a dataset sample.

The packaged scene and render are provided by this project for reuse under the repository's license. Task/robot geometry remains attributable to its original source benchmark and is included only in the editable preview context.
