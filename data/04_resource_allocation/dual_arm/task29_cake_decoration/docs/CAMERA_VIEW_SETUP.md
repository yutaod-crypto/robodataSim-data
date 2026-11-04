# Five-camera setup

The dataset contains a fixed overview and two hand-mounted cameras for each Panda arm.
All five RGB streams use 480 x 360 pixels on the 60 Hz control timeline.
The original capture frequency is 15 Hz.
Cake images retain the original causal holds from 15 Hz captures; repeated frames are not new visual observations.
The overview was area-resampled from its approved 960 x 720 view; wrist views keep their original resolution.

Use [camera_rig.json](camera_rig.json) for the first source episode and
[the complete calibration records](../provenance/camera_calibration.json) for the matching episode.
Positions and orientation records are relative to the named parent body. Quaternions use wxyz;
when the source supplies xyaxes, retain its local X and Y axes instead of inventing a quaternion. The overview parent is world;
wrist parents are robot0_right_hand or robot1_right_hand. Camera optical axes follow MuJoCo:
the camera looks along local -Z and local +Y is image up. Do not infer arm identity from screen side.

The exported calibration records already contain 480 x 360 intrinsics. Do not apply the overview
scale factor a second time. Where a historical source record explicitly uses 960 x 720,
scale fx, fy, cx and cy by 0.5 for the exported image. Unknown parameters remain unknown.
The recorded parent transforms, camera field of view and source scene are authoritative;
no common overview pose is imposed across tasks.

| Dataset camera | Role |
| --- | --- |
| observation.images.overview | Fixed scene overview |
| observation.images.robot0_eye_in_hand | Robot 0 default wrist |
| observation.images.robot0_wrist_lower | Robot 0 lower wrist |
| observation.images.robot1_eye_in_hand | Robot 1 default wrist |
| observation.images.robot1_wrist_lower | Robot 1 lower wrist |

Video file indices equal episode indices. Every MP4 begins at timestamp zero and contains
one frame per control step. The HTML review synchronizes these five existing training files.
Source conversion scripts are retained as provenance; loading these data needs no simulator.
Original benchmark policy-input permissions are retained in the source contract.
Some source records also include a separate policy camera. Such calibration remains in
provenance; the five exported streams and their parent bodies are listed above.
