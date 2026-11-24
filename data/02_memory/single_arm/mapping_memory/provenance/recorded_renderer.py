"""Render recorded appearance without incremental GPU mesh uploads.

On the tested NVIDIA / MuJoCo 3.6 renderer, uploading the flower model's
meshes into an existing context makes ellipsoids disappear (water and petals).
Recreate the complete renderer when recorded mesh vertices change. This also
handles deformed food meshes without changing physics, camera calibration,
or any recorded visual state.
"""
import mujoco


class RecordedRenderer:
    def __init__(self, model, height, width):
        self.model, self.height, self.width = model, height, width
        self.renderer = None
        self.rebuilds = 0

    def prepare(self, mesh_changed=False):
        if self.renderer is None or mesh_changed:
            if self.renderer is not None:
                self.renderer.close()
            self.renderer = mujoco.Renderer(self.model, height=self.height, width=self.width)
            self.rebuilds += 1

    def update_scene(self, *args, **kwargs):
        if self.renderer is None:
            raise RuntimeError('Restore the recorded state and call prepare before rendering')
        return self.renderer.update_scene(*args, **kwargs)

    def render(self):
        return self.renderer.render()

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
