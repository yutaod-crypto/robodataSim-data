from mujoco import viewer
from pynput.keyboard import Key, KeyCode

DEFAULT_FREE_CAM = {
    "lookat": [0, 0, 1],
    "distance": 2,
    "azimuth": 180,
    "elevation": -20,
}

# GLFW keycodes (as delivered by mujoco.viewer's key_callback) for the keys
# robosuite's device classes treat specially (arrows, space). Everything else
# falls back to KeyCode.from_char, matching what pynput would report for a
# regular character key.
_GLFW_SPECIAL_KEYS = {
    32: Key.space,
    262: Key.right,
    263: Key.left,
    264: Key.down,
    265: Key.up,
}


def _glfw_keycode_to_pynput_key(keycode):
    if keycode in _GLFW_SPECIAL_KEYS:
        return _GLFW_SPECIAL_KEYS[keycode]
    try:
        return KeyCode.from_char(chr(keycode).lower())
    except (ValueError, OverflowError):
        return None


class MjviewerRenderer:
    def __init__(self, env, camera_id=None, cam_config=None):
        if cam_config is None:
            cam_config = DEFAULT_FREE_CAM
        self.env = env
        self.camera_id = camera_id
        self.viewer = None
        self.camera_config = cam_config
        self.keypress_callback = None
        self._on_release_callback = None

    def render(self):
        pass

    def set_camera(self, camera_id):
        self.camera_id = camera_id

    def _dispatch_glfw_key(self, keycode):
        # MuJoCo's native viewer only fires this once per physical key press
        # (no repeat-while-held, no separate release event), so we drive both
        # the device's on_press and on_release handlers from the single event.
        # This routes key input through the render window itself instead of
        # pynput's global OS hook, which doesn't reliably work under Wayland.
        key = _glfw_keycode_to_pynput_key(keycode)
        if key is None:
            return
        if self.keypress_callback is not None:
            self.keypress_callback(key)
        if self._on_release_callback is not None:
            self._on_release_callback(key)

    def update(self):
        if self.viewer is None:
            self.viewer = viewer.launch_passive(
                self.env.sim.model._model,
                self.env.sim.data._data,
                show_left_ui=False,
                show_right_ui=False,
                key_callback=self._dispatch_glfw_key if self.keypress_callback is not None else None,
            )

            self.viewer.opt.geomgroup[0] = 0

            if self.camera_config is not None:
                self.viewer.cam.lookat = self.camera_config["lookat"]
                self.viewer.cam.distance = self.camera_config["distance"]
                self.viewer.cam.azimuth = self.camera_config["azimuth"]
                self.viewer.cam.elevation = self.camera_config["elevation"]

            if self.camera_id is not None:
                if self.camera_id >= 0:
                    self.viewer.cam.type = 2
                    self.viewer.cam.fixedcamid = self.camera_id
                else:
                    self.viewer.cam.type = 0

        self.viewer.sync()

    def reset(self):
        pass

    def close(self):

        self.sim = None
        if self.viewer is not None:
            self.viewer.close()
            self.viewer = None

    def add_keypress_callback(self, keypress_callback):
        self.keypress_callback = keypress_callback
        # keypress_callback is conventionally a bound `device.on_press` method;
        # grab the matching `on_release` off the same device so toggle-style
        # actions (gripper, reset, switch arm) also work via the window callback.
        device = getattr(keypress_callback, "__self__", None)
        self._on_release_callback = getattr(device, "on_release", None)
