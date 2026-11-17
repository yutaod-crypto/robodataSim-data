"""Dishwasher fixture adapter for this repository's robosuite 1.5.2."""
from pathlib import Path

from robosuite.models.objects import MujocoXMLObject


class DishwasherObject(MujocoXMLObject):
    """Fixed-base, passive articulated dishwasher; optional fixed display dishes.

    Set root position with get_obj().set('pos', 'x y z') before task assembly.
    The root origin is at countertop level; the opening faces local -Y.
    Internal joints remain passive so the robot can move the door and basket.
    """

    def __init__(self, name="dishwasher", loaded=False, variant="standard"):
        if variant not in {"standard", "capacity"}:
            raise ValueError(f"Unknown dishwasher variant: {variant}")
        if variant == "capacity" and loaded:
            raise ValueError("Capacity loading uses separate movable vessels, not fixed display dishes")
        filename = ("robosuite_dishwasher_capacity.xml" if variant == "capacity" else
                    "robosuite_dishwasher_loaded.xml" if loaded else "robosuite_dishwasher.xml")
        super().__init__(
            str(Path(__file__).with_name(filename)), name=name, joints=None,
            obj_type="all", duplicate_collision_geoms=True,
        )

    @property
    def hinge_joint_name(self):
        return self.naming_prefix + "door_hinge"

    @property
    def rack_joint_name(self):
        return self.naming_prefix + "rack_slide"

    @property
    def door_body_name(self):
        return self.naming_prefix + "door"

    @property
    def basket_body_name(self):
        return self.naming_prefix + "basket"

    @property
    def important_sites(self):
        sites = super().important_sites
        sites.update(door_handle=self.naming_prefix + "door_handle_site",
                     basket_handle=self.naming_prefix + "basket_handle_site")
        return sites

    @property
    def important_geoms(self):
        geoms = super().important_geoms
        geoms.update(door_handle=[self.naming_prefix + "door_handle"],
                     basket_handle=[self.naming_prefix + "basket_handle"])
        return geoms
