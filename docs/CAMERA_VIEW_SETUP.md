# Reproducing the three-camera observations

This is the approved camera specification for the dishwasher dataset. Use it when
generating compatible observations for training or policy evaluation. Camera
layout approved on18 October2026; export uses LeRobot0.4.4, formatv3.0.

## What the robot sees

Each panel below shows **default wrist → lower wrist → ego**, left to right.
These are sampled source-state renders, not additional demonstrations. Labels
appear only in these documentation images; training videos have no overlays.

![Initial layout: default wrist, lower wrist, ego](figures/dishwasher_initial.jpg)

![Mid-trajectory: default wrist, lower wrist, ego](figures/dishwasher_middle.jpg)

The fixed ego camera is above and to one side of the arm, looking downward. The
wrist views move with the hand. A view can be temporarily occluded; these examples
do not establish visibility of every object at every timestep.

## Exact camera rig

All distances are **metres**. Positions and look-at targets below are expressed
in the named parent frame, not all in the world frame. `fovy` is the vertical
field of view in degrees. MuJoCo camera local **−Z looks forward**, **+Y is up**.
Quaternion order in MuJoCo XML is **w, x, y, z**.

| Camera / image-key suffix | Parent frame | Position | Orientation | fovy |
|---|---|---|---|---:|
| `robot0_eye_in_hand` | `robot0_right_hand` | `(0.05, 0, 0)` | Quaternion `(0, 0.707107, 0.707107, 0)` |75°|
| `wrist_lower` | `robot0_right_hand` | `(-0.085, 0, 0.065)` | Look at `(0, 0, 0.23)`, up reference `(1, 0, 0)` |85°|
| `ego` | World | `(-0.76, -0.6375, 1.7875)` | Look at `(-0.04, 0, 1.00)`, up reference `(0, 0, 1)` |66°|

**Keep the recorded default wrist camera unchanged.** Add only `wrist_lower` and
`ego`. The added cameras have no collision shapes, mass or physical attachment
objects. Other cameras may remain in the XML but are not exported image features.
The fixed ego pose assumes the original scene/world placement; moving the robot
base or table changes the framing even if this camera definition stays identical.

For look-at cameras, the implementation computes:

```text
forward = normalize(target − position)
right   = normalize(cross(forward, up_reference))
up      = cross(right, forward)
MuJoCo xyaxes = [right, up]
```

Use the [exact exported camera helper](../data/01_conditional/single_arm/dishwasher/provenance/cameras.py)
instead of retyping these transforms. The standalone
[camera_rig.json](camera_rig.json) contains intrinsics, parent frames and axes
extracted from the export. These calibration values were checked to be identical
across the original 10-episode pilot. The expanded 50-episode export retains
its per-episode calibration records in
[conversion.json](../data/01_conditional/single_arm/dishwasher/provenance/conversion.json).

The JSON intrinsics use the nominal image-center convention `cx=width/2`,
`cy=height/2` and `fx=fy=(height/2)/tan(fovy/2)`, with zero distortion. The XML
and camera helper are authoritative for MuJoCo rendering; account for pixel-center
conventions if implementing projection with another renderer.

## Rendering and synchronization contract

| Setting | Required value |
|---|---|
| Resolution | **480 wide ×360 high** for every camera |
| Frequency | **20Hz**, one frame per control step per camera |
| Raw image | RGB uint8, shape `(360,480,3)` |
| LeRobot decoded image | Float tensor in[0,1], shape `(3,360,480)` |
| Orientation | `mujoco.Renderer.render()` output, no extra vertical flip or BGR conversion |
| Render visibility | `MjvOption.geomgroup[0]=0` to hide duplicate collision geometry |
| Frame alignment | All three images and robot state from **s[t] before action a[t]** |
| Timestamp | `t/20` seconds within each episode |
| Video | H.264, written through the pinned official LeRobot writer; lossy encoding |

The converter uses MuJoCo3.6.0 and the source records robosuite1.5.2. Use the
recorded model/assets and restore its flattened state, then call `mj_forward`;
do not advance physics between rendering the three cameras. Do not reuse the
frame stride or fast playback speed from a browser review video.

For N commands there are N observation/action rows. The separate final simulator
state is retained as provenance, not an extra row with a fabricated action.
Robosuite's camera observable can apply its own image-convention flip; configure
the evaluation adapter to match these exported RGB images explicitly.

## Minimal rendering example

Run from the root of this data repository in an environment with `numpy`, `h5py`
and `mujoco==3.6.0` installed. On a headless Linux renderer, set `MUJOCO_GL=egl`
before importing MuJoCo. Supply the original HDF5 and matching scene assets:
**this data-only repository does not include that simulator installation**.
Absolute mesh/texture paths in a recorded XML must resolve on the receiving
computer before compilation.

```python
from pathlib import Path
import sys
import h5py
import mujoco

dataset_root = Path("data/01_conditional/single_arm/dishwasher")
sys.path.insert(0, str(dataset_root / "provenance"))
from cameras import CAMERAS, WIDTH, HEIGHT, augment_xml, set_state

with h5py.File("/path/to/original/demo.hdf5", "r") as source:
    episode = source["data/demo_1"]
    xml = episode.attrs["model_file"]
    recorded_state = episode["states"][0]

model = mujoco.MjModel.from_xml_string(augment_xml(xml))
data = mujoco.MjData(model)
set_state(model, data, recorded_state)  # Restores time/qpos/qvel/act; calls mj_forward.
option = mujoco.MjvOption()
option.geomgroup[0] = 0
images = {}
with mujoco.Renderer(model, height=HEIGHT, width=WIDTH) as renderer:
    for camera in CAMERAS:
        renderer.update_scene(data, camera=camera, scene_option=option)
        images["observation.images." + camera] = renderer.render().copy()
```

For online policy evaluation, augment the environment model once, then render
from its current live simulation state before sending each action. The nine
robot joint values alone cannot reconstruct the scene: object and articulated
fixture states are needed too. For another robot, map the hand frame explicitly
and validate framing; renaming a different robot's camera is not equivalent.

## Preserve the same training-data schema

| Feature | Contents |
|---|---|
| `observation.images.robot0_eye_in_hand` | Unmodified default wrist view |
| `observation.images.wrist_lower` | Added lower wrist view |
| `observation.images.ego` | Fixed above-arm side view |
| `observation.state` | Float32[9]: `robot0_joint1`…`robot0_joint7`, then `gripper0_right_finger_joint1`, `gripper0_right_finger_joint2` |
| `observation.velocity` | Float32[9], same joint order |
| `action` | Float32[7]: `[dx,dy,dz,rx,ry,rz,gripper]` normalized OSC pose-delta commands |
| Task language | Written via `task`; mapped by the official writer to the task table/index |

Arm positions/velocities use radians and rad/s; fingers use metres and m/s.
Actions are **not joint targets**. Use the copied
[controller.json](../data/01_conditional/single_arm/dishwasher/provenance/controller.json):
OSC_POSE with delta input in the robot base frame, configured input range[-1,1],
translation scale±0.05m and axis-angle component scale±0.5rad. Gripper−1 opens,
+1 closes. Keep20Hz control timing and record commands without silently rescaling.

The [actual feature schema](../data/01_conditional/single_arm/dishwasher/meta/info.json)
is authoritative. Write through `LeRobotDataset.create`/`add_frame`/`save_episode`
and `finalize`, with camera feature dtype`video` and raw shape`(360,480,3)`.
The original [converter snapshot](../data/01_conditional/single_arm/dishwasher/provenance/export_dishwasher.py)
shows the complete writer settings. Its CLI paths target the original simulation
workspace; adapt paths rather than running it unmodified inside this data checkout.

## Checks before adding another dataset

1. Check original wrist attributes against the source XML and render representative
   early/middle/late frames from each camera. Human framing review is separate
   from automatic task metrics.
2. Keep each episode's row count, action/state alignment and20Hz timestamps.
3. Decode every video; verify dimensions, frame counts and presentation timestamps.
4. Compare actions and robot joint observations against the source float32 cast.
5. Load episode boundaries with the official LeRobot loader and construct a batch.

The published dishwasher export passed these technical checks where applicable;
see [validation.json](../data/01_conditional/single_arm/dishwasher/validation.json).
Raw default-camera pixels also matched the unchanged source model in the three
previewed initial states. H.264 decoded frames are not expected to match raw
renders byte-for-byte. Camera positions and image schema can be reproduced;
pixel-identical results additionally depend on the original scene, state and
rendering stack. Conversion validation does not establish trained-policy success.
