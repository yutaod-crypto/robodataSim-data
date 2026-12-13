"""Restore the published scenes using only assets in this package."""
import hashlib
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np

PACKAGE = Path(__file__).resolve().parents[2]
SCORING_PROTOCOL = json.loads((PACKAGE.parent / 'evaluation/defaults.json').read_text())['protocol']
SCORING_PROFILES = {task: 'original' for task in ('dishwasher', 'delivery_box', 'filter_installation')}
SCORING_PROFILES['battery_orientation'] = 'battery_main_axis_v2'
TASKS = ('battery_orientation', 'dishwasher', 'delivery_box', 'filter_installation')
CAMERAS = ('robot0_eye_in_hand', 'wrist_lower', 'ego')
ROBOT_JOINTS = [f'robot0_joint{i}' for i in range(1, 8)] + [
    'gripper0_right_finger_joint1', 'gripper0_right_finger_joint2'
]


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def verify_package(root=PACKAGE):
    """Check all published payloads, including vendored code and robot assets."""
    root = Path(root).resolve()
    manifest = json.loads((root / 'manifest.json').read_text())
    for name, expected in manifest['files'].items():
        path = (root / name).resolve()
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError(f'Missing or external package file: {name}; download the complete test scene example folder.')
        if digest(path) != expected:
            raise ValueError(f'Package checksum mismatch: {name}; download the complete test scene example folder.')
    return manifest


def resolved_xml(scene):
    """Resolve relative references in memory; published files remain relocatable."""
    scene = Path(scene).resolve()
    root = ET.parse(scene / 'scene.xml').getroot()
    for element in root.iter():
        name = element.get('file')
        if name is None:
            continue
        if Path(name).is_absolute():
            raise ValueError(f'Nonportable asset reference: {name}')
        asset = (scene / name).resolve()
        if not asset.is_relative_to(PACKAGE) or not asset.is_file():
            raise ValueError(f'Missing or external asset: {name}; download the complete test scene example folder.')
        element.set('file', str(asset))
    return ET.tostring(root, encoding='unicode')


def make(task, seed):
    # Same constructor settings as the original scene builder. No training HDF5,
    # collection scripts, unrelated tasks, or original checkout are imported.
    common = dict(seed=seed, has_renderer=False, has_offscreen_renderer=False,
                  use_camera_obs=False, ignore_done=True)
    if task == 'battery_orientation':
        from custom_tasks.battery_orientation.envs.task01_battery_orientation import BatteryOrientationClosure
        return BatteryOrientationClosure(**common)
    if task == 'dishwasher':
        from custom_tasks.dishwasher.envs.capacity import DishwasherCapacityLoading
        return DishwasherCapacityLoading(initialization_noise=None, **common)
    if task == 'delivery_box':
        from custom_tasks.delivery_box.v2.envs.packing import DeliveryBoxPackingV2
        return DeliveryBoxPackingV2(initialization_noise=None, **common)
    if task == 'filter_installation':
        from custom_tasks.filter_installation.envs.installation import FilterInstallation
        return FilterInstallation(control_mode='joint', initialization_noise=None, **common)
    raise ValueError(f'Unknown task: {task}')


class TestScene:
    """Three RGB streams and robot proprioception; explicit rollout step budget.

    Success is reported in info, without ending a rollout. The evaluator reports
    final success and ever-success separately. This is not a registered Gym env.
    """
    def __init__(self, scene, *, max_steps, verify=True):
        if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
            raise ValueError('max_steps must be a positive integer')
        if mujoco.__version__ != '3.9.0':
            raise RuntimeError('This release requires mujoco==3.9.0 for recorded-state compatibility.')
        if verify:
            verify_package()
        self.path = Path(scene).resolve()
        self.record = json.loads((self.path / 'scene.json').read_text())
        for name, key in [('scene.xml', 'xml_sha256'), ('initial_state.npz', 'state_sha256')]:
            if digest(self.path / name) != self.record[key]:
                raise ValueError(f'Scene integrity mismatch: {name}')
        self.max_steps = max_steps
        self.renderer = None
        self.env = None
        self.closed = False
        try:
            self.xml = resolved_xml(self.path)
            with np.load(self.path / 'initial_state.npz', allow_pickle=False) as data:
                self.initial_state = data['state'].copy()
            self.env = make(self.record['task'], self.record['seed'])
            self.env.reset()
            if self.env.action_dim != self.record['action_dimension']:
                raise ValueError('Action contract mismatch')
            self.reset()
        except BaseException:
            self.close()
            raise

    def reset(self, *, seed=None, options=None):
        if self.closed:
            raise RuntimeError('Scene is closed')
        if seed is not None and seed != self.record['seed']:
            raise ValueError('Frozen initial state: select another scene to change its seed.')
        if options:
            raise ValueError('Frozen scenes do not accept reset options')
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        self.env.reset_from_xml_string(self.xml)
        self.env.sim.reset()
        self.env.sim.set_state_from_flattened(self.initial_state)
        self.env.sim.forward()
        for robot in self.env.robots:
            for controller in robot.composite_controller.part_controllers.values():
                controller.update(force=True)
            robot.composite_controller.reset()
        self.renderer = mujoco.Renderer(self.env.sim.model._model, height=360, width=480)
        self.steps = 0
        self.ever_success = False
        return self.observation(), {'scene_index': self.record['scene_index'],
                                    'seed': self.record['seed'],
                                    'scoring_protocol': SCORING_PROTOCOL,
                                    'scoring_profile': SCORING_PROFILES[self.record['task']]}

    def observation(self):
        if self.closed:
            raise RuntimeError('Scene is closed')
        model, data = self.env.sim.model._model, self.env.sim.data._data
        joints = [model.joint(name).id for name in ROBOT_JOINTS]
        obs = {
            'observation.state': data.qpos[model.jnt_qposadr[joints]].astype(np.float32).copy(),
            'observation.velocity': data.qvel[model.jnt_dofadr[joints]].astype(np.float32).copy(),
            'task': self.record['instruction'],
        }
        option = mujoco.MjvOption()
        option.geomgroup[0] = 0
        for camera in CAMERAS:
            self.renderer.update_scene(data, camera=camera, scene_option=option)
            obs['observation.images.' + camera] = self.renderer.render().transpose(2, 0, 1).astype(np.float32) / 255.
        return obs

    def step(self, action):
        if self.closed:
            raise RuntimeError('Scene is closed')
        if self.steps >= self.max_steps:
            raise RuntimeError('Step budget exhausted; call reset before stepping again')
        action = np.asarray(action, dtype=float)
        if action.shape != (self.record['action_dimension'],) or not np.isfinite(action).all():
            raise ValueError('Action must have the task dimension and contain finite values')
        _, reward, _, _ = self.env.step(action)
        self.steps += 1
        state = self.env.sim.get_state().flatten()
        if not np.isfinite(state).all():
            raise RuntimeError('Nonfinite simulation state')
        success = bool(self.env._check_success())
        self.ever_success |= success
        return self.observation(), float(reward), False, self.steps >= self.max_steps, {
            'success': success, 'ever_success': self.ever_success, 'steps': self.steps,
            'scoring_protocol': SCORING_PROTOCOL, 'scoring_profile': SCORING_PROFILES[self.record['task']],
        }

    def close(self):
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None
        if self.env is not None:
            self.env.close()
            self.env = None
        self.closed = True

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
