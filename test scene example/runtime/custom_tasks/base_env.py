"""
Reusable base environment for the custom task-design catalog (Tasks_Design(Draft).md).

Every task scene in this catalog is: single table, single/dual Panda arm(s),
a small set of injected objects, and a programmatic success check on top of
the raw sim state (same pattern robosuite's own Lift/Door/etc. envs use).
This class factors out the boilerplate (arena + robot placement + object
injection + reset-time placement sampling) so each task file only has to
define *what* objects it needs and *what* counts as success.
"""
from typing import List

import numpy as np

from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask
from robosuite.utils.placement_samplers import UniformRandomSampler


class CustomTaskEnv(ManipulationEnv):
    """
    Base class for custom single/dual-arm task scenes on a TableArena.

    Subclasses implement:
      - `_create_task_objects(self) -> List[MujocoObject]`: build and return the
        objects for this task (assign them to `self.<name>` as needed for later
        reference in `_setup_references`/success checks).
      - `_task_placement_initializer(self) -> ObjectPositionSampler`: how those
        objects get randomized at each reset. A simple per-object default is
        provided by `_uniform_sampler_for` as a convenience.
      - `_check_success(self) -> bool`: the task's success condition.

    Args:
        robots (str or list of str): robot(s) to instantiate, e.g. "Panda" or
            ["Panda", "Panda"] for a two-arm scene.
        table_full_size (3-tuple): (x, y, z) size of the table.
        table_offset (3-tuple): world position of the table center.
        **kwargs: forwarded to ManipulationEnv (has_renderer, control_freq, etc.)
    """

    def __init__(
        self,
        robots,
        table_full_size=(0.8, 0.8, 0.05),
        table_offset=(0, 0, 0.8),
        table_friction=(1.0, 5e-3, 1e-4),
        **kwargs,
    ):
        self.table_full_size = np.array(table_full_size)
        self.table_offset = np.array(table_offset)
        self.table_friction = table_friction
        super().__init__(robots=robots, **kwargs)

    def _uniform_sampler_for(self, obj, x_range, y_range, rotation=None, z_offset=0.01, name=None):
        """Convenience: a small-range uniform placement sampler for a single object."""
        return UniformRandomSampler(
            name=name or f"{obj.name}Sampler",
            mujoco_objects=obj,
            x_range=x_range,
            y_range=y_range,
            rotation=rotation,
            ensure_object_boundary_in_range=False,
            ensure_valid_placement=True,
            reference_pos=self.table_offset,
            z_offset=z_offset,
            rng=self.rng,
        )

    def _create_task_objects(self):
        raise NotImplementedError

    def _task_placement_initializer(self, objects):
        raise NotImplementedError

    def _load_model(self):
        super()._load_model()

        # place robot base(s) relative to the table, matching robosuite's own convention
        for robot in self.robots:
            xpos = robot.robot_model.base_xpos_offset["table"](self.table_full_size[0])
            robot.robot_model.set_base_xpos(xpos)

        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0, 0, 0])

        self.task_objects: List = self._create_task_objects()

        # _load_model() runs on every reset() (hard_reset defaults to True) and
        # _create_task_objects() returns fresh MujocoObject instances each time,
        # so the placement initializer must be rebuilt fresh too rather than
        # reused -- SequentialCompositeSampler in particular can't have objects
        # re-added to it after construction.
        self.placement_initializer = self._task_placement_initializer(self.task_objects)

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=self.task_objects,
        )

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            object_placements = self.placement_initializer.sample()
            for obj_pos, obj_quat, obj in object_placements.values():
                self.sim.data.set_joint_qpos(obj.joints[0], np.concatenate([np.array(obj_pos), np.array(obj_quat)]))

    def reward(self, action=None):
        return 1.0 if self._check_success() else 0.0
