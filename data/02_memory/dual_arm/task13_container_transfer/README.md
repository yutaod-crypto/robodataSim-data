# Container transfer: remember through distraction

One complete source demonstration; 1,816 control steps at 20 Hz. See [validation.json](validation.json) for technical checks and [provenance/conversion.json](provenance/conversion.json) for source mappings. Task instructions are stored in the standard `meta/tasks` table, in English.

Images: fixed `overview`, plus upper and lower wrist cameras for each arm; 480x360 RGB, stored as five separate MP4 streams. `observation.state` and `observation.velocity`: robot0 arm joints 1-7 and both finger joints, followed by the same order for robot1. `observation.source_proprio` retains the original 18D proprioception.

Action (14D): OSC pose-delta commands for robot0 followed by robot1; each arm has dx,dy,dz,rx,ry,rz and gripper. Gripper -1 opens and +1 closes. Match [provenance/controller.json](provenance/controller.json) during evaluation. All observations precede their corresponding actions. Terminal simulator states are audit data, not extra rows with invented actions.

The original policy proprioception is 18D end-effector pose/finger data, not 18 joint angles. Use observation.source_proprio and the original input whitelist for the original evaluation track.

LeRobot 0.4.4 / format v3.0; PyAV video backend. This is a development collection, not a predeclared train/test split. Policy training and deployment have not been tested. Archive cameras and joint velocities do not expand the original benchmark input permissions; see [source contract](provenance/source_contract.json).

This initial upload contains one complete episode and its five camera videos. The separate local collection retains 50 episodes.

<!-- demonstration-review -->
[Review the example in five camera views](review/watch.html). For a future Git checkout, run `git lfs pull` before opening the HTML file in a browser. GitHub displays its source; it does not run the player. See the [review guide](../../../../docs/DUAL_ARM_DATASETS.md).
