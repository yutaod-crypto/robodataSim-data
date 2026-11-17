"""Capacity-based spatial loading: two large vessels below, one small vessel above.

Separate environment name preserves the older bowl/cup task and its saved recordings.
Large vessels can occupy either bay; no arbitrary ordering or color assignment.
"""
import numpy as np
from custom_tasks.base_env import CustomTaskEnv
from custom_tasks.dishwasher.assets.robosuite_object import DishwasherObject
from custom_tasks.dishwasher.assets.capacity_objects import CapacityBoxObject
from custom_tasks.dishwasher.assets.build_capacity_model import BAY_X, BAY_Y, BAY_HALF, FLOOR_Z, SHELF_Z
from robosuite.utils.placement_samplers import SequentialCompositeSampler, UniformRandomSampler
from robosuite.utils.observables import Observable, sensor


class DishwasherCapacityLoading(CustomTaskEnv):
    def __init__(self, robots='Panda', **kwargs):
        # Longer pull corridor also moves Panda's table-relative pedestal back.
        kwargs.setdefault('table_full_size', (1.2, 1.2, .05))
        super().__init__(robots=robots, **kwargs)

    def _create_task_objects(self):
        self.dishwasher = DishwasherObject(variant='capacity')
        self.dishwasher.set_pos(self.table_offset + [.20, 0, 0])
        self.dishwasher.get_obj().set('quat', '.70710678118 0 0 -.70710678118')
        self.large_vessels = [CapacityBoxObject(
            f'large{i}', half_width=.080, body_height=.222,
            rgba=(.30+i*.28, .5, .7-i*.2, 1)) for i in range(2)]
        self.small_vessel = CapacityBoxObject(
            'small', half_width=.043, body_height=.070,
            neck_height=.024, neck_half_width=.019, rgba=(.8,.65,.35,1))
        self.vessels = self.large_vessels + [self.small_vessel]
        return [self.dishwasher] + self.vessels

    def _task_placement_initializer(self, objects):
        sampler = SequentialCompositeSampler(name='CapacityLoadingSampler')
        # Randomly assign all three identities to distinct tabletop areas.
        # Both sides stay clear of the fixture and extended-rack corridor;
        # conservative footprint rejection also separates same-side boxes.
        areas = [(xs, ys) for ys in ([.385, .47], [-.47, -.385])
                 for xs in ([-.43, -.34], [-.18, -.10])]
        regions = [areas[i] for i in self.rng.permutation(len(areas))[:3]]
        for obj, (xs, ys) in zip(self.vessels, regions):
            sampler.append_sampler(UniformRandomSampler(
                name=obj.name+'Sampler', mujoco_objects=obj,
                x_range=xs, y_range=ys, rotation=(0, 2*np.pi),
                ensure_object_boundary_in_range=False, ensure_valid_placement=True,
                reference_pos=self.table_offset, z_offset=.002, rng=self.rng))
        return sampler

    def _setup_references(self):
        super()._setup_references()
        self.basket_body_id = self.sim.model.body_name2id(self.dishwasher.basket_body_name)
        self.vessel_body_ids = [self.sim.model.body_name2id(o.root_body) for o in self.vessels]
        self.door_addr = self.sim.model.get_joint_qpos_addr(self.dishwasher.hinge_joint_name)
        self.rack_addr = self.sim.model.get_joint_qpos_addr(self.dishwasher.rack_joint_name)

    def _reset_internal(self):
        if not self.deterministic_reset and not self.hard_reset:
            # Soft resets must also resample which large identity uses each area.
            self.placement_initializer = self._task_placement_initializer(self.task_objects)
        super()._reset_internal()
        if not self.deterministic_reset:
            self.sim.data.qpos[self.door_addr] = np.pi/2
            self.sim.data.qpos[self.rack_addr] = 0
        self.sim.forward()

    def _setup_observables(self):
        observables = super()._setup_observables()
        def position_sensor(index):
            @sensor(modality='object')
            def position(obs_cache):
                return self.sim.data.body_xpos[self.vessel_body_ids[index]].copy()
            return position
        for i, obj in enumerate(self.vessels):
            name = obj.name+'_pos'
            observables[name] = Observable(name=name, sensor=position_sensor(i), sampling_rate=self.control_freq)
            def quaternion_sensor(index):
                @sensor(modality='object')
                def quaternion(obs_cache):
                    return self.sim.data.body_xquat[self.vessel_body_ids[index]][[1,2,3,0]].copy()
                return quaternion
            name = obj.name+'_quat'
            observables[name] = Observable(name=name, sensor=quaternion_sensor(i), sampling_rate=self.control_freq)
        @sensor(modality='object')
        def door_angle(obs_cache):
            return np.array([self.sim.data.qpos[self.door_addr]])
        @sensor(modality='object')
        def rack_extension(obs_cache):
            return np.array([self.sim.data.qpos[self.rack_addr]])
        for fn in [door_angle,rack_extension]:
            observables[fn.__name__] = Observable(name=fn.__name__, sensor=fn, sampling_rate=self.control_freq)
        return observables

    def _relative_state(self, index):
        rot = self.sim.data.body_xmat[self.basket_body_id].reshape(3,3)
        body = self.vessel_body_ids[index]
        pos = rot.T @ (self.sim.data.body_xpos[body] - self.sim.data.body_xpos[self.basket_body_id])
        axis = rot.T @ self.sim.data.body_xmat[body].reshape(3,3)[:,2]
        speed = np.linalg.norm(self.sim.data.get_joint_qvel(self.vessels[index].joints[0])[:3])
        return pos, axis[2], speed

    def placement_status(self):
        """Footprint-aware support checks; either large vessel may use either bay."""
        bays = []
        for i, obj in enumerate(self.large_vessels):
            pos, upright, speed = self._relative_state(i)
            bay = None
            if upright > .995 and speed < .03 and abs(pos[2] - FLOOR_Z - obj.grip_height) < .008:
                low, high = self.footprint_bounds(i)
                for j,y in enumerate(BAY_Y):
                    center = np.array([BAY_X, y])
                    if np.all(low >= center-BAY_HALF-.001) and np.all(high <= center+BAY_HALF+.001):
                        bay = j
            bays.append(bay)
        pos,upright,speed = self._relative_state(2)
        low, high = self.footprint_bounds(2)
        small_ok = (upright > .98 and speed < .03 and
                    np.all(low >= [-.232, -.197]) and np.all(high <= [.022, .197]) and
                    abs(pos[2]-SHELF_Z-self.small_vessel.grip_height) < .008)
        return {'large_bays': bays, 'both_large_loaded': set(bays)=={0,1}, 'small_on_shelf': bool(small_ok)}

    def footprint_bounds(self, index):
        """Actual rotated body bounds in the rack frame, including small tilts."""
        rack_rot = self.sim.data.body_xmat[self.basket_body_id].reshape(3,3)
        body = self.vessel_body_ids[index]
        relative_rot = rack_rot.T @ self.sim.data.body_xmat[body].reshape(3,3)
        obj = self.vessels[index]
        pos = rack_rot.T @ (self.sim.data.body_xpos[body]-self.sim.data.body_xpos[self.basket_body_id])
        center = pos + relative_rot@obj.body_center_offset
        extent = np.abs(relative_rot)@obj.body_half_size
        return (center-extent)[:2], (center+extent)[:2]

    def _check_success(self):
        status = self.placement_status()
        return bool(abs(self.sim.data.qpos[self.door_addr]) < .03 and
                    abs(self.sim.data.qpos[self.rack_addr]) < .008 and
                    status['both_large_loaded'] and status['small_on_shelf'])
