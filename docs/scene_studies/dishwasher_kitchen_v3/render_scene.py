"""Re-render the self-contained dishwasher-kitchen Blender preview with Cycles."""
from pathlib import Path
import bpy

root = Path(__file__).resolve().parent
scene_file = root / "kitchen_layout.blend"
bpy.ops.wm.open_mainfile(filepath=str(scene_file))
scene = bpy.context.scene
scene.render.engine = "CYCLES"
scene.cycles.device = "CPU"
scene.cycles.samples = 160
scene.cycles.use_denoising = False
scene.render.resolution_x = 1600
scene.render.resolution_y = 1000
scene.render.resolution_percentage = 100
scene.render.image_settings.file_format = "PNG"
scene.render.filepath = str(root / "preview.png")
bpy.ops.render.render(write_still=True)
