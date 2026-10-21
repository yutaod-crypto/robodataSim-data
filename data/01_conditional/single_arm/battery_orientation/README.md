# Battery Orientation

Orient the battery so its terminals match the compartment, insert it fully, then place the lid to close the compartment.

10 complete episodes; 16,769 timesteps at20Hz.
Three480×360 RGB cameras: robot0_eye_in_hand, wrist_lower and ego.
Robot state/velocity each have9 values: seven Panda arm joints and two finger joints.
Actions have7 values; controller type: **osc_pose**.
Use provenance/controller.json and meta/info.json as the exact controller/schema.

Legacy maintained collection: source seeds and terminal states were not saved; absent fields remain null. No new demonstrations or seed labels are invented.

See validation.json for source-data agreement, video timing and official LeRobot
loader checks. This verifies conversion, not trained-policy performance. No new
train/test split is implied. Task-specific source replay evidence, review labels
and missing metadata remain explicit in provenance/conversion.json.

The default wrist is unchanged from each recorded XML; two optical cameras are
added using the approved rig. All observations precede their corresponding action.
Video encoding is lossy. Source trajectories and simulator assets are maintained
separately; this is not a complete simulation installation.

Actions are six normalized base-frame OSC pose deltas plus gripper(-1 open,+1 close), not joint-position targets.
<!-- demonstration-review -->

[Review all examples in three camera views](review/watch.html). After cloning and running `git lfs pull`, open this HTML file in a browser. GitHub displays its source; it does not run the player. See [review guide](../../../../docs/REVIEW_GALLERIES.md).
