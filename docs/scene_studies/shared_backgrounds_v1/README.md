# Reusable HorizonLogic MuJoCo backgrounds

Four primary layouts with additional variants. These are working MuJoCo scenes with Panda, lighting, materials, cameras and collision geometry—not background images.

| Main layout | XML | Preview |
|---|---|---|
| Kitchen preparation | `kitchen_prep.xml` | ![Kitchen](kitchen_prep_overview.jpg) |
| [Workshop corner v4](workshop-corner-v4/README.md) | [workshop.xml](workshop-corner-v4/workshop.xml) | ![Workshop](workshop-corner-v4/overview.jpg) |
| Repair workbench | `repair_workbench.xml` | ![Workbench](repair_workbench_overview.jpg) |
| Packing station | `packing_station.xml` | ![Packing](packing_station_overview.jpg) |

Optional layouts: `kitchen_dining.xml` and `home_storage.xml`. Kitchen variants without cutting boards are also included. The robot, fixtures and authored geometry are in the XML; mesh and texture assets are bundled using relative paths. No original workstation paths are required.

[Eight workshop task scenes with reset states and loading code](workshop-corner-v4/tasks/README.md)

For Workshop v4, enter `workshop-corner-v4/` and follow its [setup and coordinate conversion notes](workshop-corner-v4/README.md). The wall-facing robot uses a rotated frame. The instructions below cover the top-level XML files.

## Download and view

Clone this repository, then enter this folder:

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python view.py kitchen_prep
python view.py repair_workbench
python view.py packing_station
```

The interactive viewer needs a desktop OpenGL display. Headless rendering on a compatible Linux GPU uses `MUJOCO_GL=egl python render.py .`. The camera poses, field of view and intrinsic-calibration formula are also available in `MUJOCO_INFO.json`.

## Physics and integration

Units are metres, kilograms and seconds. `MUJOCO_INFO.json` records timestep, gravity, joint/actuator counts, camera poses and field of view, and dynamic objects for every variant. `robot_initial.json` sets the robot's starting joint positions. Robot motion is not a benchmark policy or a demonstrated grasp.

Fixtures are static collision geometry. The kitchen cutting boards are free rigid bodies and can be disabled with the provided `*_without_boards.xml` variants. Their masses are assumptions, not measured real objects. Scene support and movable-board tests are described in [DESIGN_AND_VALIDATION.md](DESIGN_AND_VALIDATION.md). Load/collision tests do not establish reachability or task success for every added object.

To add a task, integrate its bodies, joints, actuators and cameras into the chosen XML, check name uniqueness and initial contacts, then validate its controller and success checker. Keep object placements in the robot's reachable workspace. Backgrounds themselves contain no task instructions, reward functions, demonstration trajectories or evaluation splits.

## Tunable lighting/materials and rebuild

Lighting settings are in `appearance.json`, packing materials in `PACKING_MATERIALS.md`, and kitchen options in `kitchen_options.json`. The original builder, source seed and postprocessing helpers are included. See `REBUILD.md` for the tested end-to-end rebuild command. Native MuJoCo uses texture color and scalar material highlights; bundled PBR normal/roughness maps are not equivalent to a full PBR shader.

Run the portability/support checks with `python verify.py .` and the board checks with `MUJOCO_GL=egl python check_kitchen.py .`. The publication validation in `PUBLICATION_VALIDATION.json` was produced from a relocated copy.

## Licensing and scope

Retain `LICENSE.robosuite` with reused robot assets. Texture source/license records are under `assets/`; marble and real-surface textures are documented as CC0 in their SOURCE metadata and material notes. [REUSE_RESEARCH.md](REUSE_RESEARCH.md) lists external projects considered; their scenes were not imported here. Visual selection is recorded in `SELECTION.json`; it is not task-performance approval.

No new redistribution license is assigned to original HorizonLogic content by this upload; the repository’s existing terms remain applicable. Third-party assets retain their documented licenses.
