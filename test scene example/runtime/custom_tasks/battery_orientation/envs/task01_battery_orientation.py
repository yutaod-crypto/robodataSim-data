"""
Task 1 (Tasks_Design(Draft).md, category 1 "conditional", single-arm):
电池朝向条件式闭合 / Battery-orientation conditional closure.

Real-world scenario: inserting a battery into a compartment -- the lid can
only close flat if the battery was inserted with the correct polarity, not
merely "a battery is present." Mechanism variable: orientation.

Uses a 9V-style rectangular battery (NineVoltBatteryObject) rather than a
cylindrical one -- a box resting on a flat face can't roll away the way a
cylinder can (a real problem hit with the first design, see PROGRESS.md), and
its two terminal studs on one end give a natural, simpler shape-key than a
cylinder+cap.

Success = battery resting in the compartment slot, terminal end facing the
compartment's marked end (main-axis polarity; roll about that axis is allowed), AND the lid placed
on top (see custom_tasks/objects.py's CompartmentBaseObject docstring for why
this is a separate pick-and-place lid rather than a hinged one, and for how
the slot itself now physically blocks a backwards-inserted battery).
"""
import numpy as np

from custom_tasks.base_env import CustomTaskEnv
from custom_tasks.objects import CompartmentBaseObject, LidObject, NineVoltBatteryObject
from robosuite.utils.observables import Observable, sensor
from robosuite.utils.placement_samplers import SequentialCompositeSampler, UniformRandomSampler
from robosuite.utils.transform_utils import convert_quat, quat2mat


class BatteryOrientationClosure(CustomTaskEnv):
    """
    Single-arm task: insert a 9V-style battery into a compartment with
    correct polarity, then place the lid on top to close it.
    """

    def __init__(self, robots="Panda", **kwargs):
        # thresholds for the success check, exposed here so they're easy to tune
        self.polarity_alignment_thresh = 0.7  # cos(angle), terminal-end facing check
        self.right_side_up_thresh = 0.7  # cos(angle), not-flipped-upside-down check
        self.slot_xy_margin = 0.008  # meters of slack beyond the slot half-extents
        # tightened from 0.012: that was looser than the physical gap the compartment's
        # backwards-insertion block leaves (a blocked, reversed battery settles ~7-8mm
        # proud of flush, not the ~12mm this used to assume) -- meaning battery_in_slot()
        # alone could read True for a battery that was still physically blocked, even
        # though the *overall* _check_success() was always correctly saved by the
        # separate polarity check. Tightened so this check reflects the real geometry.
        self.slot_z_tolerance = 0.006  # meters
        self.lid_z_tolerance = 0.015  # meters, slack on expected resting height
        self.lid_level_thresh = 0.8  # cos(angle) off vertical for "resting flat"
        super().__init__(robots=robots, **kwargs)

    def _create_task_objects(self):
        self.battery = NineVoltBatteryObject(name="battery")
        # slot is shape-matched to this exact battery's dimensions, so the two
        # stay in sync automatically if battery sizing ever changes
        self.compartment = CompartmentBaseObject(
            name="compartment",
            battery_half_length=self.battery.half_length,
            battery_half_width=self.battery.half_width,
            battery_half_height=self.battery.half_height,
            battery_key_protrusion=self.battery.key_tab_protrusion,
            battery_key_half_width=self.battery.terminal_span_half_width,
            battery_key_y=self.battery.key_tab_y,
        )
        # lid is a simple oversized flat cap on purpose -- no interlocking
        # lip/insert (would demand precise alignment to seat, more
        # manipulation effort, exactly what the user asked to avoid). The
        # small overhang beyond the slot's own footprint makes it a
        # forgiving, easy-to-land-roughly-on-top target, while keeping the
        # already-tuned thickness (LidObject's default half_height) that
        # made it reliably graspable (see PROGRESS.md -- a too-thin lid was
        # once effectively ungraspable via a straight top-down grasp).
        lid_overhang = 0.004
        self.lid = LidObject(
            name="lid",
            half_length=self.compartment.slot_half_length + lid_overhang,
            half_width=self.compartment.slot_half_width + lid_overhang,
        )
        return [self.battery, self.compartment, self.lid]

    def _task_placement_initializer(self, objects):
        # Note: the battery stays at real 9V scale, but the compartment's
        # `tolerance` (see CompartmentBaseObject) was made much more generous
        # per user request ("make the black box bigger so there are more
        # tolerance for the battery to fit in, not for the battery") -- an
        # earlier attempt scaled the *battery* itself 2x instead, which made
        # it exceed the gripper's ~8cm max opening in some orientations
        # (confirmed empirically); reverted, this way only the compartment
        # grew, the battery stays reliably graspable in any orientation.
        # robosuite's placement sampler checks minimum separation using each
        # object's `horizontal_radius` (a single circular bound around its
        # center) -- for the compartment specifically this is larger than its
        # footprint alone since it's an elongated shape approximated as a
        # circle, so ranges need real, computed margin between them. After
        # shortening the key tab / notch (Round 11), the compartment shrank
        # a lot (radius 0.087 -> 0.055), so these same ranges now have even
        # more slack than the (>=0.169m compartment+lid, >=0.114m
        # compartment+battery) margins they were originally sized for --
        # left as-is since they're still comfortably valid (verified via
        # 10/10 clean resets), no need to tighten them back up.
        sampler = SequentialCompositeSampler(name="BatteryTaskSampler")
        sampler.append_sampler(
            UniformRandomSampler(
                name="CompartmentSampler",
                mujoco_objects=self.compartment,
                x_range=[-0.13, -0.09],
                y_range=[-0.10, -0.05],
                rotation=0.0,  # compartment stays axis-aligned with the table for now
                rotation_axis="z",
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                z_offset=0.001,
                rng=self.rng,
            )
        )
        sampler.append_sampler(
            UniformRandomSampler(
                name="LidSampler",
                mujoco_objects=self.lid,
                x_range=[-0.13, -0.09],
                y_range=[0.14, 0.19],  # off to the side of the compartment, not on top of it
                rotation=0.0,
                rotation_axis="z",
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                z_offset=self.lid.half_height + 0.002,
                rng=self.rng,
            )
        )
        sampler.append_sampler(
            UniformRandomSampler(
                name="BatterySampler",
                mujoco_objects=self.battery,
                x_range=[0.08, 0.15],
                y_range=[-0.05, 0.05],
                # full random yaw -- correct polarity is not given for free. The
                # battery is a box resting on its flat bottom by default (unlike
                # the earlier cylinder, no extra tip rotation needed to lie flat).
                rotation=None,
                rotation_axis="z",
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                z_offset=self.battery.half_height + 0.002,
                rng=self.rng,
            )
        )
        return sampler

    def _setup_references(self):
        super()._setup_references()
        self.battery_body_id = self.sim.model.body_name2id(self.battery.root_body)
        self.compartment_body_id = self.sim.model.body_name2id(self.compartment.root_body)
        self.lid_body_id = self.sim.model.body_name2id(self.lid.root_body)

    def _setup_observables(self):
        observables = super()._setup_observables()
        modality = "object"

        @sensor(modality=modality)
        def battery_pos(obs_cache):
            return np.array(self.sim.data.body_xpos[self.battery_body_id])

        @sensor(modality=modality)
        def battery_quat(obs_cache):
            return convert_quat(np.array(self.sim.data.body_xquat[self.battery_body_id]), to="xyzw")

        @sensor(modality=modality)
        def compartment_pos(obs_cache):
            return np.array(self.sim.data.body_xpos[self.compartment_body_id])

        @sensor(modality=modality)
        def lid_pos(obs_cache):
            return np.array(self.sim.data.body_xpos[self.lid_body_id])

        @sensor(modality=modality)
        def lid_quat(obs_cache):
            return convert_quat(np.array(self.sim.data.body_xquat[self.lid_body_id]), to="xyzw")

        for s in [battery_pos, battery_quat, compartment_pos, lid_pos, lid_quat]:
            observables[s.__name__] = Observable(name=s.__name__, sensor=s, sampling_rate=self.control_freq)
        return observables

    def _compartment_rotmat(self):
        return quat2mat(convert_quat(np.array(self.sim.data.body_xquat[self.compartment_body_id]), to="xyzw"))

    def _battery_rotmat(self):
        return quat2mat(convert_quat(np.array(self.sim.data.body_xquat[self.battery_body_id]), to="xyzw"))

    def _polarity_alignment(self):
        """cos(angle) between battery's terminal end (local +X) and the compartment's marked end (local +X)."""
        return float(np.dot(self._battery_rotmat()[:, 0], self._compartment_rotmat()[:, 0]))

    def _right_side_up(self):
        """cos(angle) between battery's local +Z (terminal-stud side) and world/compartment up -- rejects a battery
        that's flipped upside down (terminal end technically facing the right way, but studs facing the floor)."""
        return float(np.dot(self._battery_rotmat()[:, 2], self._compartment_rotmat()[:, 2]))

    def _battery_in_slot(self):
        """Whether the battery's position falls within the compartment slot footprint."""
        rel = self.sim.data.body_xpos[self.battery_body_id] - self.sim.data.body_xpos[self.compartment_body_id]
        local = self._compartment_rotmat().T @ rel
        within_x = abs(local[0]) <= self.compartment.slot_half_length + self.slot_xy_margin
        within_y = abs(local[1]) <= self.compartment.slot_half_width + self.slot_xy_margin
        expected_z = self.compartment.base_half_height + self.battery.half_height
        within_z = abs(local[2] - expected_z) <= self.slot_z_tolerance
        return within_x and within_y and within_z

    def _lid_closed(self):
        """Whether the lid has been placed on top of the compartment (covering the battery), roughly level."""
        compartment_rotmat = self._compartment_rotmat()
        rel = self.sim.data.body_xpos[self.lid_body_id] - self.sim.data.body_xpos[self.compartment_body_id]
        local = compartment_rotmat.T @ rel
        within_x = abs(local[0]) <= self.compartment.slot_half_length + self.slot_xy_margin
        within_y = abs(local[1]) <= self.compartment.slot_half_width + self.slot_xy_margin
        # lid physically rests on the compartment's (uniform-height) walls, not
        # directly on the battery/terminal studs
        expected_z = self.compartment.base_half_height + 2 * self.compartment.wall_half_height + self.lid.half_height
        within_z = abs(local[2] - expected_z) <= self.lid_z_tolerance

        lid_rotmat = quat2mat(convert_quat(np.array(self.sim.data.body_xquat[self.lid_body_id]), to="xyzw"))
        is_level = np.dot(lid_rotmat[:, 2], compartment_rotmat[:, 2]) >= self.lid_level_thresh

        return within_x and within_y and within_z and is_level

    def _check_success_original(self):
        return (
            self._battery_in_slot()
            and self._polarity_alignment() >= self.polarity_alignment_thresh
            and self._right_side_up() >= self.right_side_up_thresh
            and self._lid_closed()
        )

    def _check_success(self):
        """battery_main_axis_v2: cap on, battery inside, correct main polarity."""
        return (
            self._battery_in_slot()
            and self._polarity_alignment() >= self.polarity_alignment_thresh
            and self._lid_closed()
        )
