# Replicating the picture frame assembly camera and observation format

Use the unchanged default wrist plus lower wrist and ego cameras. The approved
rig is shared with the dishwasher data. Each camera produces RGB480×360 at20Hz.
Images use MuJoCo renderer output without vertical flips or RGB/BGR swaps;
duplicate collision geoms in group0 are hidden. Images contain no UI overlays.

| Camera | Parent | Position (m) | Orientation | Vertical FOV |
| --- | --- | --- | --- | --- |
| `robot0_eye_in_hand` | `robot0_right_hand` | (0.05,0,0) | Source quaternion wxyz=(0,0.707107,0.707107,0) | 75° |
| `wrist_lower` | `robot0_right_hand` | (−0.085,0,0.065) | Look at local (0,0,0.23), up=local +X | 85° |
| `ego` | World | (−0.76,−0.6375,1.7875) | Look at (−0.04,0,1.00), up=world +Z | 66° |

The source wrist attributes are authoritative. Per-episode calibration is in
[conversion.json](../provenance/conversion.json); a common copy is in
[camera_rig.json](camera_rig.json). The exact helper is
[cameras.py](../provenance/cameras.py). Camera intrinsics use image centre
(240,180), zero distortion, and focal length180/tan(FOV/2) in pixels.

For N commands, render N pre-action states, giving timestamps0,0.05,…,(N−1)/20.
Read the seven arm joints and two finger joints from that same state, then pair
them with the recorded8D absolute joint-target/gripper command. Do not advance
physics between cameras. Preserve the separate terminal state as provenance,
without appending a fabricated action. LeRobot loads RGB tensors as float32 in
[0,1] with shape(3,360,480); source writer images are uint8(360,480,3).

## Render from the portable simulator bundle

The helper below adds or refreshes the two extra cameras while preserving
the default wrist camera, and resolves the portable scene's relative asset paths. This example needs only MuJoCo, h5py and the exported camera helper:

```python
from pathlib import Path
import sys
import h5py
import mujoco

dataset = Path("/path/to/lerobot/picture_frame_assembly")
bundle = Path("/path/to/success_tasks/picture_frame_assembly")
sys.path.insert(0, str(dataset / "provenance"))
from cameras import CAMERAS, HEIGHT, WIDTH, set_state, augment_xml
import xml.etree.ElementTree as ET

scene = (bundle / "scenes/demo_1.xml").resolve()
xml = ET.parse(scene).getroot()
for element in xml.iter():
    if "file" in element.attrib:
        element.set("file", str((scene.parent / element.get("file")).resolve()))
model = mujoco.MjModel.from_xml_string(augment_xml(ET.tostring(xml, encoding="unicode")))
data = mujoco.MjData(model)
with h5py.File(bundle / "data/successes.hdf5") as source:
    state = source["data/demo_1/states"][0]
set_state(model, data, state)
options = mujoco.MjvOption()
options.geomgroup[0] = 0
with mujoco.Renderer(model, HEIGHT, WIDTH) as renderer:
    images = {}
    for camera in CAMERAS:
        renderer.update_scene(data, camera=camera, scene_option=options)
        images[camera] = renderer.render().copy()
```

On headless Linux set `MUJOCO_GL=egl` before importing MuJoCo. Check the actual
OpenGL renderer: EGL can also use software rendering. This export used an RTX4060
GPU and MuJoCo3.6.0; the recorded simulation/action replay used MuJoCo3.9.0.
Copying the camera specification alone does not guarantee identical pixels on a
different rendering stack. Keep the scene coordinates and visual assets too.

For live policy use, add the rig once, then capture observations before applying
each action. Match the JOINT_POSITION controller in
[controller.json](../provenance/controller.json). Metric success, human review,
and conversion validity are separate labels.
