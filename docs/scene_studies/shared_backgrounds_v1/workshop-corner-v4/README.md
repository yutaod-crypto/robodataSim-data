# Workshop corner v4

[Eight workshop task scenes and reset states](tasks/README.md) · [Detailed lathe](lathe.jpg)

![Wall-facing Panda with clear worktop](overview.jpg)

[Worktop](bench.jpg) · [Finish tins](finishes.jpg) · [Clamps](tools.jpg) · [Camera gallery for local viewing](index.html)

A MuJoCo adaptation of the clamp wall and planer corner visible around [3m06s in John McGrath’s workshop tour](https://www.youtube.com/watch?v=NdXYlJ0qX4Y&t=186s). The layout and machine proportions are estimated from a browser playback frame. The open 1.26 × 1.00 m worktop at 0.84 m, Panda and task cameras come from the selected repair workshop. The tool arrangements and cabinet details are original approximations.

With Python and the packages in requirements.txt, run `python view.py workshop` for the interactive viewer, `python validate.py` for the support test, or `MUJOCO_GL=egl python build.py` to regenerate the XML and eleven renders on a Linux GPU. The viewer applies robot_initial.json. The source scene and assets are bundled. Edit the warm_key and window_fill settings in build.py to tune illumination.

Major fixtures are static collision shapes. Small decorative parts are visual only. The machinery and drawers are fixed scenery. The support test does not establish task success or full robot reachability.

See LICENSE.robosuite for the robot, assets/plywood.json and assets/white_oak_veneer.json for Poly Haven textures and assets/real-surfaces/SOURCES.json for shared material provenance. No footage is embedded.

## Detail revision

The shelf uses fictional Ridge / Mill labels, wraparound UV meshes, recessed metal lids and wire bails. The rack shows padded trigger clamps with release levers and threaded screw clamps with red handles. These are fixed decorative props. The rack and bars have collision proxies. Individual jaws, handles and tins are visual only.

The original geometry and typography in details.py were informed by [one-handed clamp photography](https://m.media-amazon.com/images/I/81HylNxJm4L._AC_SL1500_.jpg) and [wood stain packaging](https://www.bairdbrothers.com/Minwax-bNatural-209b-Stain-Gallon-P5361.aspx). Reference photographs are excluded from the package. Rebuilding the labels uses DejaVu Sans Bold. The provided XML loads with the bundled PNGs.

## Wall-facing bench

The workcell rotates 90 degrees about Z and shifts 80 mm toward negative Y. For task integration transform world positions (x,y,z) to (-y,x-0.08,z) and rotate orientations and world-frame vectors accordingly. The robot base, pedestal, tabletop and task cameras move together. Previous world-frame object states require conversion. Joint targets remain local to the robot.

station.py adds fixed dressing on the work surfaces. The cans, mat, brush and screwdriver have partial collision proxies. Small hardware and the square are visual details. The entire robot worktop is clear. Finish tins, brush, screwdriver, mat, square and washers sit on the rear workstations. Validation includes a 1,000-step sphere test, 1,271 surface probes and a bounding-box check across the tabletop. Robot trajectories are untested.

Poly Haven textures include wood_table_worn, wood_cabinet_worn_long, rough_wood and rubber_tiles. The matching JSON files in assets record sources and licenses. MuJoCo uses the color scans and scalar material settings.

## Workshop finish update

The stationary wood lathe has cast housings, a chuck, a shaped ash spindle, a tool rest and a handwheel. The configuration draws on [bench lathe references](https://rikontools.com/product/model-70-105-10-x-18-mini-lathe/). The nameplate and grain textures are original. The builder applies finishes.xml through apply_finishes.py. Keep the original simplified collision proxies for the machinery. The workshop task snapshots use their own task coordinate frames and decorative backgrounds.
