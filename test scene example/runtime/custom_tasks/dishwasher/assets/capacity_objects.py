"""Large non-nesting vessel stand-ins with narrow necks for parallel-jaw grasping."""
import numpy as np
from robosuite.models.objects import CompositeBodyObject, CylinderObject, BoxObject


class CapacityBoxObject(CompositeBodyObject):
    """Solid cuboid with a square grasp post; origin is at the post center."""

    def __init__(self, name, half_width=.080, body_height=.222, neck_height=.055,
                 neck_half_width=.024, rgba=(.35, .55, .75, 1)):
        self.half_width = half_width
        self.body_height = body_height
        self.neck_height = neck_height
        self.grip_height = body_height + neck_height/2
        self.height = body_height + neck_height
        self.body_half_size = np.array([half_width, half_width, body_height/2])
        self.body_center_offset = np.array([0., 0., -(body_height+neck_height)/2])
        body = BoxObject(name='body', size=self.body_half_size, density=80,
                         rgba=rgba, joints=None)
        neck = BoxObject(name='neck', size=(neck_half_width, neck_half_width, neck_height/2),
                         density=160, rgba=(.8, .82, .84, 1), joints=None)
        super().__init__(name=name, objects=[body, neck],
                         object_locations=[self.body_center_offset, (0, 0, 0)], joints='default')

    @property
    def bottom_offset(self):
        return np.array([0, 0, -self.grip_height])

    @property
    def top_offset(self):
        return np.array([0, 0, self.neck_height/2])

    @property
    def horizontal_radius(self):
        return np.sqrt(2)*self.half_width


class CapacityVesselObject(CompositeBodyObject):
    """Origin at neck center; the body is solid to exclude nesting as a shortcut."""

    def __init__(self, name, radius=.09, body_height=.222, neck_height=.055,
                 neck_radius=.024, rgba=(.35, .55, .75, 1)):
        self.radius = radius
        self.body_height = body_height
        self.neck_height = neck_height
        self.grip_height = body_height + neck_height / 2
        self.height = body_height + neck_height
        body = CylinderObject(name='body', size=(radius, body_height / 2),
                              density=80, rgba=rgba, joints=None)
        neck = CylinderObject(name='neck', size=(neck_radius, neck_height / 2),
                              density=160, rgba=(.8, .82, .84, 1), joints=None)
        super().__init__(name=name, objects=[body, neck],
                         object_locations=[(0, 0, -body_height / 2 - neck_height / 2), (0, 0, 0)],
                         joints='default')

    @property
    def bottom_offset(self):
        return np.array([0, 0, -self.grip_height])

    @property
    def top_offset(self):
        return np.array([0, 0, self.neck_height / 2])

    @property
    def horizontal_radius(self):
        return self.radius
