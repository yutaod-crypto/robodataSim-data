"""Exclude robot diagnostic sites from RGB-D, retaining every physical geom.

Robosuite calls grip_site and grip_site_cylinder human visualization sites.
MuJoCo's depth pass can include them even when transparent in the RGB pass.
Do not disable all sites: task visualizations may use them.
"""
import numpy as np

class SensorRenderer:
    def __init__(self, renderer, model):
        self.renderer = renderer
        self.model = model
        self.marker_ids = [i for i in range(model.nsite)
                           if (model.site(i).name or '').startswith('gripper')
                           and (model.site(i).name or '').endswith(('grip_site', 'grip_site_cylinder'))]
        other_groups = {int(model.site_group[i]) for i in range(model.nsite) if i not in self.marker_ids}
        self.hidden_group = next((g for g in reversed(range(6)) if g not in other_groups), None)
        if self.marker_ids and self.hidden_group is None:
            raise ValueError('No free diagnostic-site render group; refusing to hide task sites')

    def __getattr__(self, name):
        return getattr(self.renderer, name)

    def update_scene(self, data, camera=-1, scene_option=None, **kwargs):
        if not self.marker_ids:
            return self.renderer.update_scene(data, camera=camera, scene_option=scene_option, **kwargs)
        if scene_option is None:
            import mujoco
            scene_option = mujoco.MjvOption()
        old = self.model.site_group[self.marker_ids].copy()
        old_visible = int(scene_option.sitegroup[self.hidden_group])
        try:
            self.model.site_group[self.marker_ids] = self.hidden_group
            scene_option.sitegroup[self.hidden_group] = 0
            return self.renderer.update_scene(data, camera=camera, scene_option=scene_option, **kwargs)
        finally:
            self.model.site_group[self.marker_ids] = old
            scene_option.sitegroup[self.hidden_group] = old_visible
            assert np.array_equal(self.model.site_group[self.marker_ids], old)
