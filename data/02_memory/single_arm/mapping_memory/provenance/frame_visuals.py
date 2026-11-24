"""Restore recorded auxiliary visuals without exposing them as policy features."""
import json
from pathlib import Path
import sys
import mujoco
import numpy as np
from expansion_registry import DYNAMIC, ROOT


class FrameVisuals:
    def __init__(self, task, group, model, trace_path=None):
        self.task, self.trace, self.volumes, self.stains = task, None, None, None
        if task in DYNAMIC:
            if trace_path is None or not Path(trace_path).is_file():
                raise ValueError(f'{task} requires full-rate recorded visual context; bake it before conversion')
            sys.path.insert(0, str(ROOT / 'custom_tasks/portable_tools'))
            from visual_trace import VisualTrace
            self.trace = VisualTrace(trace_path)
            np.testing.assert_array_equal(self.trace.indices, np.arange(len(group['actions'])))
        if task == 'water_recovery':
            self.volumes = group['volumes_ml'][:len(group['actions'])]
            self.volume_keys = json.loads(group.attrs['volume_keys'])
            branch = group.attrs['branch']
            self.liquid_surfaces = []
            for name, prefix, radius, height in (
                ('bottle', 'water_bottle', .030, .11),
                ('primary', 'primary_cup', .029, .063),
                ('spare', 'spare_cup', .029, .063),
            ):
                gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, prefix + '_liquid_surface')
                if name == 'primary' and branch == 'missing':
                    assert gid == -1, 'Missing-cup branch unexpectedly contains the primary cup'
                    assert np.all(self.volumes[:, self.volume_keys.index(name)] == 0)
                    continue
                assert gid >= 0, f'Required liquid surface missing: {prefix}, branch={branch}'
                self.liquid_surfaces.append((name, gid, radius, height))
        if task == 'lunchbox_cleanup':
            self.stains = group['stain_alpha'][:len(group['actions'])]
            self.stain_ids = [model.geom(f'lunchbox_stain{i}').id for i in range(self.stains.shape[1])]

    def apply(self, model, data, index):
        mesh_changed = self.trace.apply(model, index) if self.trace else False
        if self.stains is not None:
            model.geom_rgba[self.stain_ids, 3] = self.stains[index]
        if self.volumes is not None:
            volumes = dict(zip(self.volume_keys, self.volumes[index]))
            for name, gid, radius, height in self.liquid_surfaces:
                volume = volumes[name]
                model.geom_pos[gid, 2] = .005 + min(height, volume * 1e-6 / (np.pi * radius**2))
                model.geom_rgba[gid, 3] = .85 if volume > .1 else 0.
        if self.task == 'label_memory':
            joint = model.joint('label_station_scale_slide').id
            mass = max(0., (-float(data.qpos[model.jnt_qposadr[joint]]) * 450 / 9.81 - .025) * 1000)
            segments = [(0,2,3,4,5,6),(4,6),(0,1,2,4,5),(0,1,2,4,6),(1,3,4,6),
                        (0,1,2,3,6),(0,1,2,3,5,6),(0,4,6),tuple(range(7)),(0,1,2,3,4,6)]
            for i, digit in enumerate(f'{min(999,int(round(mass))):03d}'):
                for j in range(7):
                    model.geom_rgba[model.geom(f'label_station_digit_{i}_{j}').id] = (
                        (.52,.76,.65,1) if j in segments[int(digit)] else (.055,.16,.14,1))
        mujoco.mj_fwdPosition(model, data)
        if self.trace and index in self.trace.checkpoints:
            np.testing.assert_allclose(data.geom_xpos, self.trace.checkpoints[index], atol=1e-8, rtol=0)
        return mesh_changed


def set_recorded_state(model, data, state):
    assert len(state) == 1 + model.nq + model.nv + model.na
    data.time = state[0]
    data.qpos[:] = state[1:1 + model.nq]
    data.qvel[:] = state[1 + model.nq:1 + model.nq + model.nv]
    if model.na:
        data.act[:] = state[-model.na:]
    mujoco.mj_fwdPosition(model, data)
