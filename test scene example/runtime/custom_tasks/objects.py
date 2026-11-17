"""
Custom composite objects shared across the task-design catalog.
"""
import numpy as np

from robosuite.models.objects import BoxObject, CompositeBodyObject, CylinderObject


class NineVoltBatteryObject(CompositeBodyObject):
    """
    A 9V-style rectangular battery, modeled on real ANSI-1604A / PP3
    dimensions (48.5 x 26.5 x 17.5mm; confirmed via Energizer datasheet and
    Wikipedia: https://en.wikipedia.org/wiki/Nine-volt_battery,
    https://data.energizer.com/pdfs/522.pdf) rather than a cylindrical
    (AA-style) design -- a box resting on a flat face can't roll away the way
    a cylinder can (a real, physics-caused problem hit earlier, see
    PROGRESS.md), and grasping a box is more reliable than pinching a
    small-diameter cylinder.

    Simplified per user request: no terminal studs on top (an earlier version
    had them, matching a real 9V's look, but the user asked to drop them
    since the side key tab below already serves as the single distinguishing
    marker/mechanism -- both visually and functionally). Just the body plus
    one small key tab protruding near a bottom corner of one end.

    A small dedicated KEY TAB (a plain, body-colored nub) protrudes slightly
    past the body's edge near one bottom corner of the marked end -- this is
    what the compartment's shape-matched slot (see CompartmentBaseObject)
    physically keys against: correct orientation lets it nest into the
    slot's notch; backwards, it collides with the notch-less plain wall
    before the body can seat.

    Local-frame convention: +X points from the plain end toward the marked
    (key tab) end; +Z points from the bottom face upward (i.e., "up" when
    resting normally). A task's polarity check should require *both* the
    marked end facing the right way (+X alignment) AND the battery being
    right-side up (+Z alignment) -- see
    BatteryOrientationClosure._polarity_alignment()/_right_side_up().

    Args:
        name (str): object name
        half_length (float): body half-length (X), meters -- real 9V ~48.5mm long
        half_width (float): body half-width (Y), meters -- real 9V ~26.5mm wide
        half_height (float): body half-height (Z), meters -- real 9V ~17.5mm thick
        density (float): body material density, kg/m^3 (real 9V ~45g -> ~2000)
    """

    def __init__(self, name, half_length=0.02425, half_width=0.01325, half_height=0.00875, density=2000.0):
        self.half_length = half_length
        self.half_width = half_width
        self.half_height = half_height

        # key tab: a small, plain nub near one bottom corner of the marked
        # end, dedicated purely to physically keying the compartment slot.
        # Its half-length is DERIVED from the desired protrusion (rather than
        # set independently) so the tab always spans exactly from the body's
        # own edge out to the protrusion distance -- i.e. always flush/
        # touching the body, never floating detached from it. (A previous
        # version set both independently; increasing protrusion without
        # growing the tab to match left a visible gap between tab and body.)
        # shortened from an earlier 0.022 -- that was sized to clear the
        # compartment's generous *width/height* tolerance, but the tab's own
        # blocking role only ever needed to clear the compartment's much
        # smaller *length* tolerance (see CompartmentBaseObject's
        # length_tolerance vs tolerance split), so it can be this much
        # shorter and still block backwards insertion with real margin, while
        # looking more like an actual terminal nub than a second half-body.
        # Bumped 0.010 -> 0.013 to keep a real ~5mm blocking margin over
        # CompartmentBaseObject's length_tolerance=0.008 (also raised, for more
        # X-slack) -- length_tolerance=0.008 alone, without this compensating
        # bump, was tested and completely defeated the block (see PROGRESS.md).
        key_tab_protrusion = 0.013  # how far past the body edge it sticks out
        key_tab_half_length = key_tab_protrusion / 2.0
        # sized up a bit from 0.004/0.004 and given its own distinct color below --
        # user feedback: the tab needs to actually read as "the marker" at a glance, not
        # blend into the body
        key_tab_half_width = 0.005
        key_tab_half_height = 0.005
        # margin from the edge must leave room for the compartment's stub
        # wall on the far side of the notch once tolerance is added (too
        # close to the edge here previously produced a zero/negative-size
        # geom in CompartmentBaseObject's stub_pos -- confirmed by a crash)
        key_tab_y = half_width * 0.5
        key_tab_z = -half_height * 0.4
        key_tab_x = half_length + key_tab_half_length  # inner face flush with the body edge
        self.key_tab_half_length = key_tab_half_length
        self.key_tab_half_width = key_tab_half_width
        self.key_tab_protrusion = key_tab_protrusion
        self.key_tab_y = key_tab_y
        # how far past the body edge the key tab protrudes -- what the
        # compartment's shape-matched slot notch keys off of
        self.terminal_protrusion = key_tab_protrusion
        # half-width of the notch needed for the key tab
        self.terminal_span_half_width = key_tab_half_width + 0.002

        body = BoxObject(
            name="body",
            size=(half_length, half_width, half_height),
            rgba=(0.55, 0.16, 0.1, 1),  # coppertop-style body color
            density=density,
            joints=None,
        )
        key_tab = BoxObject(
            name="key_tab",
            size=(key_tab_half_length, key_tab_half_width, key_tab_half_height),
            rgba=(0.85, 0.85, 0.88, 1),  # distinct silver/metallic -- meant to stand out as the marker, not blend into the body
            density=density,
            joints=None,
        )

        objects = [body, key_tab]
        positions = [
            np.zeros(3),
            np.array([key_tab_x, key_tab_y, key_tab_z]),
        ]
        quats = [None] * len(objects)
        parents = [None] + [body.root_body] * (len(objects) - 1)

        super().__init__(
            name=name,
            objects=objects,
            object_locations=positions,
            object_quats=quats,
            object_parents=parents,
            joints="default",
        )

    @property
    def bottom_offset(self):
        return np.array([0, 0, -self.half_height])

    @property
    def top_offset(self):
        return np.array([0, 0, self.half_height])

    @property
    def horizontal_radius(self):
        return np.sqrt(self.half_length**2 + self.half_width**2)


class CompartmentBaseObject(CompositeBodyObject):
    """
    A shallow rectangular tray ("base") holding a slot shaped for one
    NineVoltBatteryObject, plus a visual-only polarity marker. Reusable for
    any "insert with correct orientation, then close lid" task (Task 1 in
    Tasks_Design(Draft).md, and structurally similar to #2-4).

    NOTE: an earlier version hinged the lid to the base via a MuJoCo hinge
    joint. That was dropped -- getting a lightweight lid to passively stay
    open (not swing shut under gravity) requires frictionloss to resist its
    own gravity torque, but empirically frictionloss had *zero* measurable
    effect on this system even at values ~100x the required torque (verified
    both in the full env and in an isolated raw-MuJoCo repro), for reasons
    not fully understood. Rather than fight that, the lid is now a separate,
    ordinary free-floating pick-and-place object (see `LidObject` below) that
    the robot picks up and sets on top of the base -- "closed" becomes a
    simple place-on-top position/orientation check, same pattern as any other
    stacking task.

    The base's local +X axis points toward the marked (correct-polarity/
    terminal) end of the slot.

    Shape-matched polarity enforcement (3rd design -- see PROGRESS.md for the
    two earlier attempts and why each was reworked): the pocket is a literal
    "keyhole"/T-shape tracing the battery's own silhouette, not just a plain
    rectangle -- a main rectangular recess sized to the body, with a
    narrower notch extending out from the terminal end sized to the
    terminal cluster, visually and physically matching the battery's outline
    (main body + protruding terminal cap) the way a foam tool-case cutout
    matches its tool. The notch only exists at the +X (terminal) end; the -X
    (plain) end is a plain flush wall. A correctly-oriented battery's
    terminal cap fits in the notch and the body seats flush in the main
    recess; inserted backwards, the terminal cap has no notch to enter at
    the -X end and collides with the plain wall there before the body can
    seat -- a real physical block, not just a programmatic check.

    Tolerance is split per-axis rather than one blanket value, since "easy to
    insert" and "still blocks backwards insertion" pull in opposite
    directions along X specifically:
    - `tolerance` (Y/width): generous, since side-to-side slack is what
      actually makes dropping the battery in feel easy and isn't involved in
      blocking anything.
    - `length_tolerance` (X/front-back): kept small, since this is what sets
      how far the plain end wall sits from the body -- the key tab's
      protrusion only has to clear *this* (with margin), not the generous
      width tolerance, which is what let the tab itself get shorter/more
      realistic without weakening the block.
    - `key_tolerance` (notch fit around the tab): small and independent of
      both, so the notch hugs the (now shorter) tab snugly rather than
      inheriting the generous width tolerance.
    - Z (wall/cavity depth) intentionally is not padded with a tolerance at
      all -- `wall_half_height` is derived directly from the battery's own
      height plus a small fixed clearance, since headroom above the battery
      isn't part of what makes insertion easier (that's an X/Y placement
      question), it just made the compartment look unnecessarily deep.

    Args:
        name (str): object name
        battery_half_length/half_width/half_height (float): the matching
            NineVoltBatteryObject's body half-dimensions
        battery_key_protrusion (float): how far the battery's key tab sticks
            out past the body's end face (NineVoltBatteryObject.key_tab_protrusion)
        battery_key_half_width (float): half-width of the key tab
            (NineVoltBatteryObject.terminal_span_half_width) -- sizes the notch's width
        battery_key_y (float): Y-offset of the key tab from centerline
            (NineVoltBatteryObject.key_tab_y) -- the notch is off-center to match,
            since the key tab sits near one corner, not centered like the terminals
        base_half_height (float): half-height (thickness) of the base tray, meters
        wall_z_clearance (float): headroom above the battery's own height used to
            derive wall_half_height, meters -- kept small since Z isn't a
            "make insertion easier" axis, just enough for the battery to settle
            and the lid to clear it
        tolerance (float): extra clearance added to the Y/width gap, meters --
            larger = easier to drop in correctly
        length_tolerance (float): extra clearance added to the X/front-back gap
            (main slot length only, not the notch), meters -- kept small since
            this is what the key tab's protrusion has to clear to still block
            a backwards insertion
        key_tolerance (float): extra clearance around the key tab within the
            notch specifically, meters -- kept small so the notch stays a snug
            fit for the (now shorter) tab rather than inheriting `tolerance`
    """

    def __init__(
        self,
        name,
        battery_half_length=0.02425,
        battery_half_width=0.01325,
        battery_half_height=0.00875,
        battery_key_protrusion=0.010,
        battery_key_half_width=0.007,
        battery_key_y=0.006625,
        base_half_height=0.008,
        wall_z_clearance=0.0025,
        tolerance=0.011,
        length_tolerance=0.008,
        key_tolerance=0.011,
    ):
        wall_t = 0.0025  # wall half-thickness, shorthand

        self.battery_half_length = battery_half_length
        self.battery_half_width = battery_half_width
        self.battery_half_height = battery_half_height
        self.tolerance = tolerance
        self.length_tolerance = length_tolerance
        self.key_tolerance = key_tolerance
        self.base_half_height = base_half_height
        # derived from the battery's own height, not an independent knob --
        # keeps the cavity just deep enough for the battery plus a small
        # clearance, instead of an arbitrary fixed depth that can drift out
        # of proportion whenever battery_half_height changes
        wall_half_height = battery_half_height + wall_z_clearance
        self.wall_half_height = wall_half_height

        main_half_length = battery_half_length + length_tolerance
        main_half_width = battery_half_width + tolerance
        notch_half_width = battery_key_half_width + key_tolerance
        notch_extra_length = battery_key_protrusion + key_tolerance
        notch_x_far = main_half_length + notch_extra_length
        notch_y = battery_key_y  # notch is off-center, matching the key tab's position

        # The notch's own width (key_tolerance) used to be implicitly capped by
        # main_half_width (the recess's own body-fit tolerance), since the stub walls
        # flanking the notch had to fit inside [notch edge, main_half_width] -- too
        # generous a key_tolerance would shrink a stub to zero/negative size (the Round 6
        # crash). That coupling meant "more notch tolerance" and "more body tolerance"
        # weren't actually independent knobs, which they should be. Decoupled: the
        # compartment's outer Y-extent is now whichever is bigger, the recess's own
        # main_half_width or whatever the notch+stubs need -- so key_tolerance can grow
        # on its own without touching how loosely the battery *body* sits in its recess
        # (side_wall_pos/side_wall_neg below still sit at main_half_width, unaffected).
        stub_min_half_width = wall_t  # minimum real width for a stub to still be a wall, not a sliver
        notch_pos_edge = notch_y + notch_half_width
        notch_neg_edge = notch_y - notch_half_width
        outer_half_width = max(
            main_half_width,
            notch_pos_edge + 2 * stub_min_half_width,
            -notch_neg_edge + 2 * stub_min_half_width,
        )

        self.slot_half_length = notch_x_far + wall_t  # overall footprint, for placement-sampler bounding
        self.slot_half_width = outer_half_width + wall_t

        base = BoxObject(
            name="base",
            size=(notch_x_far, outer_half_width, base_half_height),
            rgba=(0.2, 0.2, 0.22, 1),
            joints=None,
        )
        marker = BoxObject(
            name="marker",
            size=(notch_extra_length * 0.4, notch_half_width * 0.7, 0.0004),
            rgba=(0.85, 0.1, 0.1, 1),
            joints=None,
            obj_type="visual",
        )
        # main-rectangle side walls (span only the main recess, not the notch)
        side_wall_pos = BoxObject(
            name="side_wall_pos", size=(main_half_length, wall_t, wall_half_height), rgba=(0.2, 0.2, 0.22, 1), joints=None
        )
        side_wall_neg = BoxObject(
            name="side_wall_neg", size=(main_half_length, wall_t, wall_half_height), rgba=(0.2, 0.2, 0.22, 1), joints=None
        )
        # plain end wall (-X), flush across the full main width -- no notch here
        end_wall_neg = BoxObject(
            name="end_wall_neg", size=(wall_t, main_half_width, wall_half_height), rgba=(0.2, 0.2, 0.22, 1), joints=None
        )
        # stubs at the +X boundary, flanking the (off-center) notch opening -- now sized
        # against outer_half_width (the notch's own budget), not main_half_width (the
        # recess's), so they always have real, positive width by construction
        stub_pos_half_width = (outer_half_width - notch_pos_edge) / 2.0
        stub_pos_y = notch_pos_edge + stub_pos_half_width
        stub_neg_half_width = (outer_half_width + notch_neg_edge) / 2.0
        stub_neg_y = notch_neg_edge - stub_neg_half_width
        stub_pos = BoxObject(
            name="stub_pos", size=(wall_t, stub_pos_half_width, wall_half_height), rgba=(0.2, 0.2, 0.22, 1), joints=None
        )
        stub_neg = BoxObject(
            name="stub_neg", size=(wall_t, stub_neg_half_width, wall_half_height), rgba=(0.2, 0.2, 0.22, 1), joints=None
        )
        # notch side walls (the "keyhole" sides, connecting the stubs to the notch end wall)
        notch_side_half_length = notch_extra_length / 2.0
        notch_side_x = main_half_length + notch_side_half_length
        notch_side_pos = BoxObject(
            name="notch_side_pos",
            size=(notch_side_half_length, wall_t, wall_half_height),
            rgba=(0.2, 0.2, 0.22, 1),
            joints=None,
        )
        notch_side_neg = BoxObject(
            name="notch_side_neg",
            size=(notch_side_half_length, wall_t, wall_half_height),
            rgba=(0.2, 0.2, 0.22, 1),
            joints=None,
        )
        # notch end wall (far end of the "keyhole" tab) -- this is what
        # blocks a backwards-inserted key tab from over-extending
        notch_end_wall = BoxObject(
            name="notch_end_wall",
            size=(wall_t, notch_half_width, wall_half_height),
            rgba=(0.2, 0.2, 0.22, 1),
            joints=None,
        )

        objects = [
            base,
            marker,
            side_wall_pos,
            side_wall_neg,
            end_wall_neg,
            stub_pos,
            stub_neg,
            notch_side_pos,
            notch_side_neg,
            notch_end_wall,
        ]
        positions = [
            np.zeros(3),
            # marker sits in the notch, marking the terminal end
            np.array([main_half_length + notch_extra_length * 0.5, notch_y, base_half_height + 0.0005]),
            np.array([0, main_half_width - wall_t, base_half_height + wall_half_height]),
            np.array([0, -(main_half_width - wall_t), base_half_height + wall_half_height]),
            np.array([-(main_half_length - wall_t), 0, base_half_height + wall_half_height]),
            np.array([main_half_length - wall_t, stub_pos_y, base_half_height + wall_half_height]),
            np.array([main_half_length - wall_t, stub_neg_y, base_half_height + wall_half_height]),
            np.array([notch_side_x, notch_y + notch_half_width - wall_t, base_half_height + wall_half_height]),
            np.array([notch_side_x, notch_y - notch_half_width + wall_t, base_half_height + wall_half_height]),
            np.array([notch_x_far - wall_t, notch_y, base_half_height + wall_half_height]),
        ]
        quats = [None] * len(objects)
        parents = [None] + [base.root_body] * (len(objects) - 1)

        super().__init__(
            name=name,
            objects=objects,
            object_locations=positions,
            object_quats=quats,
            object_parents=parents,
            joints="default",
        )

    @property
    def bottom_offset(self):
        return np.array([0, 0, -self.base_half_height])

    @property
    def top_offset(self):
        return np.array([0, 0, self.base_half_height + 2 * self.wall_half_height])

    @property
    def horizontal_radius(self):
        return self.slot_half_length + 0.01


class LidObject(BoxObject):
    """
    A flat lid the robot picks up and places on top of a CompartmentBaseObject
    to "close" it -- an ordinary free-floating box, sized to match the base's
    footprint.

    Args:
        name (str): object name
        half_length (float): half-length, meters (match the base's slot_half_length)
        half_width (float): half-width, meters (match the base's slot_half_width)
        half_height (float): half-height (thickness), meters
    """

    def __init__(self, name, half_length=0.032, half_width=0.012, half_height=0.013):
        self.half_length = half_length
        self.half_width = half_width
        self.half_height = half_height
        super().__init__(
            name=name,
            size=(half_length, half_width, half_height),
            rgba=(0.25, 0.45, 0.75, 0.85),
        )

    @property
    def bottom_offset(self):
        return np.array([0, 0, -self.half_height])

    @property
    def top_offset(self):
        return np.array([0, 0, self.half_height])

    @property
    def horizontal_radius(self):
        return self.half_length + 0.005


class PlateObject(CylinderObject):
    """
    A small flat plate -- Task 2 (dishware placement conditional door closing) calls for
    YCB plate/bowl-type objects; no such asset is bundled here, so this is a from-scratch
    stand-in, kept toy-scale (a few cm) rather than real dinnerware scale (~25cm) so a
    straight top-down MotionController.grasp() (pinching across its diameter) works --
    the same constraint that governed every object in this catalog so far: stay well
    under the Panda gripper's ~8cm aperture. A real-scale plate would need a side/rim
    grasp approach this pipeline doesn't have yet.

    What makes it read as "a plate" rather than just "a small cylinder" is purely its
    aspect ratio -- flat and wide -- in contrast to BowlObject's tall and narrow, which
    matters for Task 2's own framing (a *tall* item in the wrong spot is what blocks a
    door/track in the real-world scenario this task is modeled on).

    Args:
        name (str): object name
        radius (float): plate radius, meters
        half_height (float): plate half-thickness, meters
        rgba (4-tuple): color
    """

    def __init__(self, name, radius=0.030, half_height=0.006, rgba=(0.92, 0.90, 0.85, 1)):
        self.radius = radius
        self.half_height = half_height
        super().__init__(name=name, size=(radius, half_height), rgba=rgba)

    @property
    def bottom_offset(self):
        return np.array([0, 0, -self.half_height])

    @property
    def top_offset(self):
        return np.array([0, 0, self.half_height])

    @property
    def horizontal_radius(self):
        return self.radius


class BowlObject(CylinderObject):
    """
    A small bowl/cup stand-in -- see PlateObject's docstring for why this is toy-scale
    rather than real dinnerware scale. Taller and narrower than PlateObject on purpose:
    Task 2's own real-world framing is specifically about a *tall* item placed in the
    wrong spot blocking a door/track, so the height contrast with PlateObject is the
    point, not just visual variety.

    Args:
        name (str): object name
        radius (float): bowl radius, meters
        half_height (float): bowl half-height, meters
        rgba (4-tuple): color
    """

    def __init__(self, name, radius=0.024, half_height=0.030, rgba=(0.35, 0.55, 0.75, 1)):
        self.radius = radius
        self.half_height = half_height
        super().__init__(name=name, size=(radius, half_height), rgba=rgba)

    @property
    def bottom_offset(self):
        return np.array([0, 0, -self.half_height])

    @property
    def top_offset(self):
        return np.array([0, 0, self.half_height])

    @property
    def horizontal_radius(self):
        return self.radius


class CabinetObject(CompositeBodyObject):
    """
    A small open-top-and-front basket (floor + back wall + two side walls) with a
    hinged door covering the front opening -- Task 2's "cabinet" fixture. No bundled
    cabinet/furniture asset was available (robosuite ships a standalone DoorObject, used
    by its own Door environment, but it's a large wall-mounted door with its own pedestal
    convention, not a tabletop cabinet sized for small dishware -- see PROGRESS.md for
    why that wasn't reused directly). Instead this follows robosuite's own
    CompositeBodyObject hinge pattern (see
    robosuite/models/objects/composite_body/hinged_box.py, an official example of a
    hinge attached to one sub-body via `body_joints` while the whole composite still
    gets a top-level free joint for placement) at a scale that matches PlateObject/
    BowlObject.

    Mechanism: the door's hinge is at zero angle when *closed* (flush across the
    opening); it's spawned open (see task02's reset hook, which sets the hinge qpos
    directly -- CompositeBodyObject's own placement sampling only covers the top-level
    free joint, not extra body_joints) and the task requires swinging it back to zero.
    Whether the door can *physically* reach zero is what encodes Task 2's actual
    condition -- if a plate/bowl is sitting in the strip of floor the door sweeps
    through, the door's panel collides with it before reaching closed, exactly mirroring
    how Task 1's shape-matched slot physically blocks a wrong-orientation insertion
    rather than only failing a separate success-check function.

    A small handle protrudes from the door's outer face, near the edge opposite the
    hinge (for grasp leverage), for MotionController.grasp() to pick up and
    MotionController.swing() to sweep through the closing arc.

    Args:
        name (str): object name
        basket_half_depth (float): half-depth (X) of the basket interior, meters
        basket_half_width (float): half-width (Y) of the basket interior/opening, meters
        wall_half_height (float): half-height of the basket walls and door, meters
        door_open_angle (float): the hinge angle (radians) the door spawns open at --
            exposed so task02's reset hook can randomize it per episode
    """

    def __init__(
        self,
        name,
        basket_half_depth=0.09,
        basket_half_width=0.11,
        wall_half_height=0.075,
        door_open_angle=1.0,
    ):
        wall_t = 0.004
        floor_half_height = 0.004
        door_half_thickness = 0.0035

        self.basket_half_depth = basket_half_depth
        self.basket_half_width = basket_half_width
        self.wall_half_height = wall_half_height
        self.floor_half_height = floor_half_height
        self.door_open_angle = door_open_angle
        # the strip of floor (measured in from the open front edge) the door's panel
        # sweeps through while closing -- a plate/bowl resting anywhere in this strip
        # physically blocks the door, which is Task 2's entire success condition
        self.door_swept_depth = 2 * door_half_thickness + 0.01

        door_half_width = basket_half_width + wall_t  # overlaps the opening like a real door
        self.door_half_width = door_half_width

        floor = BoxObject(
            name="floor",
            size=(basket_half_depth, basket_half_width, floor_half_height),
            rgba=(0.45, 0.30, 0.18, 1),
            joints=None,
        )
        back_wall = BoxObject(
            name="back_wall",
            size=(wall_t, basket_half_width, wall_half_height),
            rgba=(0.45, 0.30, 0.18, 1),
            joints=None,
        )
        side_wall_pos = BoxObject(
            name="side_wall_pos",
            size=(basket_half_depth, wall_t, wall_half_height),
            rgba=(0.45, 0.30, 0.18, 1),
            joints=None,
        )
        side_wall_neg = BoxObject(
            name="side_wall_neg",
            size=(basket_half_depth, wall_t, wall_half_height),
            rgba=(0.45, 0.30, 0.18, 1),
            joints=None,
        )
        door = BoxObject(
            name="door",
            size=(door_half_thickness, door_half_width, wall_half_height),
            rgba=(0.55, 0.42, 0.28, 1),
            joints=None,
        )
        handle = BoxObject(
            name="handle",
            size=(0.006, 0.006, 0.018),
            rgba=(0.15, 0.15, 0.16, 1),
            joints=None,
        )

        # hinge pivot at the door panel's own +Y edge (in the door body's local frame);
        # the door's *position* below (in `positions`, at zero hinge angle) is where it
        # sits flush across the opening -- i.e. angle=0 means CLOSED, by construction,
        # not an arbitrary reference pose
        hinge_rel_pos = np.array([0.0, door_half_width, 0.0])
        hinge_joint = {
            "name": "door_hinge",
            "type": "hinge",
            "axis": "0 0 1",
            "pos": " ".join(str(v) for v in hinge_rel_pos),
            "damping": "0.4",
            "frictionloss": "0.05",
            "limited": "true",
            "range": "0 1.4",
        }
        self.hinge_joint_name = None  # set below once naming_prefix exists (post-super().__init__)
        # pivot position and axis in the cabinet's OWN root frame -- what
        # MotionController.swing() needs (world pivot = cabinet_pos + cabinet_rotmat @ this)
        self.hinge_pivot_local = np.array([
            basket_half_depth + door_half_thickness,  # door body's own X position below
            hinge_rel_pos[1],
            floor_half_height + wall_half_height,
        ])
        self.hinge_axis_local = np.array([0.0, 0.0, 1.0])

        objects = [floor, back_wall, side_wall_pos, side_wall_neg, door, handle]
        positions = [
            np.zeros(3),
            np.array([-(basket_half_depth - wall_t), 0, floor_half_height + wall_half_height]),
            np.array([0, basket_half_width - wall_t, floor_half_height + wall_half_height]),
            np.array([0, -(basket_half_width - wall_t), floor_half_height + wall_half_height]),
            np.array([basket_half_depth + door_half_thickness, 0, floor_half_height + wall_half_height]),
            # handle sticks UP from the door's top edge (not out from its face), near the
            # edge opposite the hinge (-Y) for leverage -- deliberately so it's graspable
            # by the same straight top-down approach every other object in this catalog
            # uses (MotionController.grasp expects to approach from above and descend), not
            # a horizontal reach-and-pinch approach this pipeline doesn't have a primitive
            # for. A real cabinet handle wouldn't be shaped this way; this is a stand-in
            # exactly like PlateObject/BowlObject's toy scale is -- pick and choose which
            # simplifications to take on, this task's point is the conditional-closing
            # logic, not handle-grasping ergonomics.
            np.array([0, -(door_half_width - 0.02), wall_half_height + 0.018]),
        ]
        quats = [None] * len(objects)
        parents = [None, floor.root_body, floor.root_body, floor.root_body, floor.root_body, door.root_body]

        super().__init__(
            name=name,
            objects=objects,
            object_locations=positions,
            object_quats=quats,
            object_parents=parents,
            joints="default",
            body_joints={door.root_body: [hinge_joint]},
        )
        self.door = door
        self.handle = handle
        self.hinge_joint_name = self.naming_prefix + "door_hinge"
        # sub-object .root_body is the *unprefixed* local name (e.g. "door_main") --
        # confirmed empirically against the actual compiled model's body names, not
        # assumed, since CompositeBodyObject's naming convention for merged sub-bodies
        # isn't otherwise documented on the object itself
        self.door_body_name = self.naming_prefix + door.root_body
        self.handle_body_name = self.naming_prefix + handle.root_body

    @property
    def bottom_offset(self):
        return np.array([0, 0, -self.floor_half_height])

    @property
    def top_offset(self):
        return np.array([0, 0, self.floor_half_height + 2 * self.wall_half_height])

    @property
    def horizontal_radius(self):
        # deliberately NOT basket_half_depth + door_half_width (the door's full open-swing
        # footprint) -- this property is the placement sampler's spawn-collision bound (how
        # far apart object *centers* must be at reset), not a claim about swept volume
        # during the task. Using the full swing radius here forced every other object's
        # spawn range far out of the arm's comfortable reach for no real benefit (nothing
        # else spawns inside the door's swing arc anyway). Basket footprint plus a small
        # margin is the right bound for what this property is actually for.
        return self.basket_half_depth + 0.05
