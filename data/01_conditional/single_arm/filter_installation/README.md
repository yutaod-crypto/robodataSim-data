# Filter Installation

Insert and turn the filter cartridge to lock it, install the prefilter and retaining collar, then close the cover.

12 complete episodes; 33,555 timesteps at20Hz.
Three480×360 RGB cameras: robot0_eye_in_hand, wrist_lower and ego.
Robot state/velocity each have9 values: seven Panda arm joints and two finger joints.
Actions have8 values; controller type: **joint_position**.
Use provenance/controller.json and meta/info.json as the exact controller/schema.

Twelve user-approved recordings: baseline ten plus two approved randomized-placement examples. Actions are seven absolute joint targets in radians plus gripper, not OSC deltas.

See validation.json for source-data agreement, video timing and official LeRobot
loader checks. This verifies conversion, not trained-policy performance. No new
train/test split is implied. Task-specific source replay evidence, review labels
and missing metadata remain explicit in provenance/conversion.json.

The default wrist is unchanged from each recorded XML; two optical cameras are
added using the approved rig. All observations precede their corresponding action.
Video encoding is lossy. Source trajectories and simulator assets are maintained
separately; this is not a complete simulation installation.

Actions are seven absolute joint targets in radians plus gripper(-1 open,+1 close). They cannot be mixed directly with OSC commands.
<!-- demonstration-review -->

[Review all examples in three camera views](review/watch.html). After cloning and running `git lfs pull`, open this HTML file in a browser. GitHub displays its source; it does not run the player. See [review guide](../../../../docs/REVIEW_GALLERIES.md).
