"""
Driver class for Keyboard controller.
"""

import threading

import numpy as np
from evdev import InputDevice, ecodes, list_devices

from robosuite.devices import Device
from robosuite.utils.transform_utils import rotation_matrix

# continuous position keys, applied every control tick while held: evdev keycode -> (pos axis, sign)
# NOTE: intentionally NOT w/a/s/d -- those collide with MuJoCo's own built-in
# viewer shortcuts (wireframe/actuator/etc. toggles fire on the same physical
# keypress via normal window focus, independent of this evdev-based input).
_MOVE_KEYS = {
    ecodes.KEY_UP: (0, -1),
    ecodes.KEY_DOWN: (0, +1),
    ecodes.KEY_LEFT: (1, -1),
    ecodes.KEY_RIGHT: (1, +1),
    ecodes.KEY_DOT: (2, -1),
    ecodes.KEY_SEMICOLON: (2, +1),
}

_CTRL_KEYS = {ecodes.KEY_LEFTCTRL, ecodes.KEY_RIGHTCTRL}


class Keyboard(Device):
    """
    A driver class for a Keyboard, backed directly by evdev (reads keyboard
    state from the kernel input device) instead of pynput's OS-level hook,
    which doesn't reliably deliver events under Wayland. This also gives us
    genuine key-down/key-up transitions (rather than press-only events, which
    is all e.g. MuJoCo's own viewer callback provides), so movement keys can
    be polled every control tick to produce continuous motion while held,
    and toggle actions (grasp, reset, switch arm) fire cleanly on release.

    Note: reading /dev/input/event* requires the user to be in the 'input'
    group, and captures keys system-wide (regardless of which window has
    focus), since it reads the raw hardware device rather than window events.

    Args:
        env (RobotEnv): The environment which contains the robot(s) to control
                        using this device.
        pos_sensitivity (float): Magnitude of input position command scaling
        rot_sensitivity (float): Magnitude of scale input rotation commands scaling
    """

    def __init__(self, env, pos_sensitivity=1.0, rot_sensitivity=1.0):
        super().__init__(env)

        self._display_controls()

        self._reset_state = 0
        self._enabled = False
        self._pos_step = 0.05

        self.pos_sensitivity = pos_sensitivity
        self.rot_sensitivity = rot_sensitivity

        self._held = set()
        self._held_lock = threading.Lock()

        self._evdev_device = self._find_keyboard_device()
        self._evdev_thread = threading.Thread(target=self._evdev_loop, daemon=True)
        self._evdev_thread.start()

    @staticmethod
    def _find_keyboard_device():
        """
        Finds a physical keyboard among /dev/input/event* devices. Mice
        (including ones with many extra buttons) can also report a large
        EV_KEY capability set, so they're excluded by checking for EV_REL
        (relative-motion) capability, which only pointer devices have.
        """
        candidates = []
        for path in list_devices():
            try:
                dev = InputDevice(path)
            except OSError:
                continue
            caps = dev.capabilities()
            keys = caps.get(ecodes.EV_KEY, [])
            is_pointer = ecodes.EV_REL in caps or ecodes.EV_ABS in caps
            if not is_pointer and ecodes.KEY_A in keys and ecodes.KEY_SPACE in keys and ecodes.KEY_ENTER in keys:
                candidates.append(dev)
        if not candidates:
            raise RuntimeError(
                "No readable keyboard device found under /dev/input. Make sure your user is in the "
                "'input' group (`sudo usermod -aG input $USER`, then start a new login session) and "
                "that a physical keyboard is connected."
            )

        def score(d):
            name_hint = 1 if "keyboard" in d.name.lower() else 0
            return (name_hint, len(d.capabilities().get(ecodes.EV_KEY, [])))

        return max(candidates, key=score)

    @staticmethod
    def _display_controls():
        """
        Method to pretty print controls.
        """

        def print_command(char, info):
            char += " " * (30 - len(char))
            print("{}\t{}".format(char, info))

        print("")
        print_command("Keys", "Command")
        print_command("Ctrl+q", "reset simulation")
        print_command("spacebar", "toggle gripper (open/close)")
        print_command("up-right-down-left (hold)", "move horizontally in x-y plane")
        print_command(".-; (hold)", "move vertically")
        print_command("o-p (hold)", "rotate (yaw)")
        print_command("y-h (hold)", "rotate (pitch)")
        print_command("e-r (hold)", "rotate (roll)")
        print_command("b", "toggle arm/base mode (if applicable)")
        print_command("s", "switch active arm (if multi-armed robot)")
        print_command("=", "switch active robot (if multi-robot environment)")
        print("")

    def _reset_internal_state(self):
        """
        Resets internal state of controller, except for the reset signal.
        """
        super()._reset_internal_state()

        self.rotation = np.array([[-1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, -1.0]])
        self.raw_drotation = np.zeros(3)  # immediate roll, pitch, yaw delta values from keyboard hits
        self.last_drotation = np.zeros(3)
        self.pos = np.zeros(3)  # (x, y, z)
        self.last_pos = np.zeros(3)

    def start_control(self):
        """
        Method that should be called externally before controller can
        start receiving commands.
        """
        self._reset_internal_state()
        self._reset_state = 0
        self._enabled = True

    def _evdev_loop(self):
        for event in self._evdev_device.read_loop():
            if event.type != ecodes.EV_KEY:
                continue
            code, value = event.code, event.value
            if value == 1:  # key down
                with self._held_lock:
                    self._held.add(code)
            elif value == 0:  # key up
                with self._held_lock:
                    self._held.discard(code)
                self._on_key_up(code)
            # value == 2 is OS auto-repeat; ignored since continuous motion is
            # driven by polling _held every control tick instead.

    def _on_key_up(self, code):
        try:
            if code == ecodes.KEY_SPACE:
                self.grasp_states[self.active_robot][self.active_arm_index] = not self.grasp_states[
                    self.active_robot
                ][
                    self.active_arm_index
                ]  # toggle gripper
            elif code == ecodes.KEY_B:
                self.base_modes[self.active_robot] = not self.base_modes[self.active_robot]  # toggle mobile base
            elif code == ecodes.KEY_Q and (self._held & _CTRL_KEYS):
                self._reset_state = 1
                self._enabled = False
                self._reset_internal_state()
            elif code == ecodes.KEY_S:
                self.active_arm_index = (self.active_arm_index + 1) % len(self.all_robot_arms[self.active_robot])
            elif code == ecodes.KEY_EQUAL:
                self.active_robot = (self.active_robot + 1) % self.num_robots
        except (AttributeError, IndexError):
            pass

    def get_controller_state(self):
        """
        Grabs the current state of the keyboard, applying continuous motion
        for any movement/rotation keys currently held down.
        Returns:
            dict: A dictionary containing dpos, orn, unmodified orn, grasp, and reset
        """
        with self._held_lock:
            held = set(self._held)

        for code, (axis, sign) in _MOVE_KEYS.items():
            if code in held:
                self.pos[axis] += sign * self._pos_step * self.pos_sensitivity

        if ecodes.KEY_E in held:
            drot = rotation_matrix(angle=0.1 * self.rot_sensitivity, direction=[1.0, 0.0, 0.0])[:3, :3]
            self.rotation = self.rotation.dot(drot)  # rotates x
            self.raw_drotation[1] -= 0.1 * self.rot_sensitivity
        if ecodes.KEY_R in held:
            drot = rotation_matrix(angle=-0.1 * self.rot_sensitivity, direction=[1.0, 0.0, 0.0])[:3, :3]
            self.rotation = self.rotation.dot(drot)  # rotates x
            self.raw_drotation[1] += 0.1 * self.rot_sensitivity
        if ecodes.KEY_Y in held:
            drot = rotation_matrix(angle=0.1 * self.rot_sensitivity, direction=[0.0, 1.0, 0.0])[:3, :3]
            self.rotation = self.rotation.dot(drot)  # rotates y
            self.raw_drotation[0] += 0.1 * self.rot_sensitivity
        if ecodes.KEY_H in held:
            drot = rotation_matrix(angle=-0.1 * self.rot_sensitivity, direction=[0.0, 1.0, 0.0])[:3, :3]
            self.rotation = self.rotation.dot(drot)  # rotates y
            self.raw_drotation[0] -= 0.1 * self.rot_sensitivity
        if ecodes.KEY_P in held:
            drot = rotation_matrix(angle=0.1 * self.rot_sensitivity, direction=[0.0, 0.0, 1.0])[:3, :3]
            self.rotation = self.rotation.dot(drot)  # rotates z
            self.raw_drotation[2] += 0.1 * self.rot_sensitivity
        if ecodes.KEY_O in held:
            drot = rotation_matrix(angle=-0.1 * self.rot_sensitivity, direction=[0.0, 0.0, 1.0])[:3, :3]
            self.rotation = self.rotation.dot(drot)  # rotates z
            self.raw_drotation[2] -= 0.1 * self.rot_sensitivity

        dpos = self.pos - self.last_pos
        self.last_pos = np.array(self.pos)
        raw_drotation = (
            self.raw_drotation - self.last_drotation
        )  # create local variable to return, then reset internal drotation
        self.last_drotation = np.array(self.raw_drotation)
        return dict(
            dpos=dpos,
            rotation=self.rotation,
            raw_drotation=raw_drotation,
            grasp=int(self.grasp),
            reset=self._reset_state,
            base_mode=int(self.base_mode),
        )

    def _postprocess_device_outputs(self, dpos, drotation):
        drotation = drotation * 1.5
        dpos = dpos * 75

        dpos = np.clip(dpos, -1, 1)
        drotation = np.clip(drotation, -1, 1)

        return dpos, drotation
