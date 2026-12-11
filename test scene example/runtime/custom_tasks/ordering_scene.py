"""Shared robosuite wrapper for design-only ordering assets.

Assigned assembly states are for visual/mechanical inspection, never demonstrations.
Success deliberately remains false until robot execution/history are implemented.
"""
import json
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from robosuite.models.objects import MujocoXMLObject
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from custom_tasks.base_env import CustomTaskEnv


class EmptyPlacement:
    def sample(self):
        return {}


class OrderingDesignScene(CustomTaskEnv):
    task_folder = None

    def __init__(self, root_override=None, **kwargs):
        self.root = Path(root_override) if root_override else Path(__file__).parent/'categories/05_ordering'/self.task_folder
        self.design = json.loads((self.root/'assets/design.json').read_text())
        self.instruction=self.design['instruction']
        kwargs.setdefault('table_full_size', (.9, 1., .05))
        kwargs.setdefault('controller_configs', dict(type='BASIC', body_parts=dict(right=dict(
            type='JOINT_POSITION', input_type='absolute', input_max=4., input_min=-4.,
            output_max=4., output_min=-4., kp=150, damping_ratio=1,
            impedance_mode='fixed', interpolation=None, ramp_ratio=.2, gripper=dict(type='GRIP')))))
        super().__init__(robots='Panda', **kwargs)

    def _create_task_objects(self):
        self.parts = [MujocoXMLObject(str(self.root/'assets'/f'{name}.xml'), name=name,
                     joints=None if spec.get('fixed') else 'default', obj_type='all',
                     duplicate_collision_geoms=False) for name, spec in self.design['parts'].items()]
        for obj in self.parts:
            if self.design['parts'][obj.name].get('fixed'):
                obj.get_obj().set('pos', ' '.join(map(str, self.design['parts'][obj.name]['initial'])))
                obj.get_obj().set('quat', ' '.join(map(str,self.design['parts'][obj.name].get('initial_quat',[1,0,0,0]))))
        return self.parts

    def _task_placement_initializer(self, objects):
        return EmptyPlacement()

    def _load_model(self):
        super()._load_model()
        # Reset parking posture: hand above and behind the assembly, no prop contact.
        # Offline IK target (-.34, 0, 1.30), not an executed approach trajectory.
        self.robots[0].init_qpos = np.array([-.0007671884, -.9562833853, .0005867371,
                                          -2.7160760537, .0004880191, 1.7597799221, .7853702304])

    def edit_model_xml(self, xml):
        import xml.etree.ElementTree as E
        tree = E.fromstring(super().edit_model_xml(xml))
        for resource in tree.find('asset'):
            file = resource.get('file')
            if file and (self.root/'assets'/Path(file).name).is_file():
                resource.set('file', str(self.root/'assets'/Path(file).name))
        return E.tostring(tree, encoding='unicode')

    def put(self, name, pos, quat=(1, 0, 0, 0)):
        obj = next(o for o in self.parts if o.name == name)
        joint = next(j for j in obj.joints if isinstance(self.sim.model.get_joint_qpos_addr(j), tuple))
        self.sim.data.set_joint_qpos(joint, np.r_[pos, quat])
        self.sim.data.set_joint_qvel(joint, np.zeros(6))

    def _reset_internal(self):
        ManipulationEnv._reset_internal(self)
        if not self.deterministic_reset:
            self.reset_manifest = {}
            for name, spec in self.design['parts'].items():
                if spec.get('fixed'):
                    continue
                p = np.array(spec['initial'], dtype=float)
                jitter=np.asarray(spec.get('xy_jitter',[.005,.005]))
                p[:2] += self.rng.uniform(-jitter,jitter)
                yaw_jitter=float(spec.get('yaw_jitter',.04))
                angle = float(self.rng.uniform(-yaw_jitter,yaw_jitter))
                r = Rotation.from_euler('z', angle)*Rotation.from_quat(np.roll(spec.get('initial_quat', [1,0,0,0]), -1))
                q = np.roll(r.as_quat(), 1)
                self.put(name, p, q)
                self.reset_manifest[name] = dict(position=p.tolist(), quaternion=q.tolist())
        self.sim.forward()

    def assigned_stage(self, index):
        """Explicit diagnostic pose assignment; forbidden as a demonstration controller."""
        for name in self.design['stages'][index]['installed']:
            spec = self.design['parts'][name]
            self.put(name, spec['target'], spec.get('target_quat', [1,0,0,0]))
        for joint, value in self.design['stages'][index].get('joints', {}).items():
            self.sim.data.set_joint_qpos(joint, value)
        self.sim.forward()

    def _check_success(self):
        return False

    def status(self):
        return dict(success=False, stage='design_prototype', human_review='pending',
                    robot_execution_verified=False, history_verifier_implemented=False)
