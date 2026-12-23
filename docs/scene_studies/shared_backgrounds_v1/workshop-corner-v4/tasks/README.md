# Single-arm workshop scenes

These eight MuJoCo snapshots include the updated lathe and rounded workshop furniture. Each scene has one review reset. Official test splits, scoring logic and LeRobot demonstrations remain separate. The backgrounds are decorative. No full task replay is claimed.

Keep the entire workshop-corner-v4 directory together. Install the parent requirements and run these commands from the tasks directory.

```sh
python -m pip install -r ../requirements.txt
python load_scene.py
```

To render a reset with the task's visualization groups, use the following Python code. On headless Linux with EGL available, set MUJOCO_GL=egl before starting Python.

```python
import mujoco as mj
from PIL import Image
from load_scene import load

model, data, options = load("individual_packaging")
with mj.Renderer(model, 480, 640, max_geom=8000) as renderer:
    renderer.update_scene(data, camera="room_preview", scene_option=options)
    Image.fromarray(renderer.render()).save("preview.jpg")
```

The loader restores qpos and qvel. For control, initialize your controller before stepping. The individual packaging mailer has revised rigid grip wings and different lid inertia. The fingers were tested in a guided fixture. Full arm reach and replay need separate testing.

| Scene | Reset | Preview |
|---|---|---|
| [Battery Orientation](battery_orientation/scene.xml) | [JSON](battery_orientation/initial.json) | [Room](battery_orientation/room.jpg) |
| [Bench Assembly](bench_assembly/scene.xml) | [JSON](bench_assembly/initial.json) | [Room](bench_assembly/room.jpg) |
| [Connector Recovery](connector_recovery/scene.xml) | [JSON](connector_recovery/initial.json) | [Room](connector_recovery/room.jpg) |
| [Filter Installation](filter_installation/scene.xml) | [JSON](filter_installation/initial.json) | [Room](filter_installation/room.jpg) |
| [Individual Packaging](individual_packaging/scene.xml) | [JSON](individual_packaging/initial.json) | [Room](individual_packaging/room.jpg) |
| [Label Memory](label_memory/scene.xml) | [JSON](label_memory/initial.json) | [Room](label_memory/room.jpg) |
| [Picture Frame Assembly](picture_frame_assembly/scene.xml) | [JSON](picture_frame_assembly/initial.json) | [Room](picture_frame_assembly/room.jpg) |
| [Shelf Assembly](shelf_assembly/scene.xml) | [JSON](shelf_assembly/initial.json) | [Room](shelf_assembly/room.jpg) |
