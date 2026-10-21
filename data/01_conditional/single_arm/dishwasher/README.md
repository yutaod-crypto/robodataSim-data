# Dishwasher: conditional capacity loading

Ten complete source demonstrations;47,722 control steps at20Hz. See validation.json
for technical checks and provenance/conversion.json for seeds and source mappings.
The task instruction is stored in the standard meta/tasks table.

Images: default robot0_eye_in_hand, added wrist_lower and ego;480×360 RGB.
observation.state/velocity: Panda arm joints1–7, then both finger joints.
action: base-frame OSC pose-delta commands(dx,dy,dz,rx,ry,rz) and gripper.
Gripper−1 opens,+1 closes. Match provenance/controller.json during evaluation.
All observations precede their corresponding actions. Terminal simulator states
are audit metadata, not extra policy input or rows with invented actions.

LeRobot0.4.4 / formatv3.0; PyAV video backend. This is a development collection,
not a predeclared train/test split. Policy training/deployment has not been tested.
<!-- demonstration-review -->

[Review all examples in three camera views](review/watch.html). After cloning and running `git lfs pull`, open this HTML file in a browser. GitHub displays its source; it does not run the player. See [review guide](../../../../docs/REVIEW_GALLERIES.md).
