# Existing MuJoCo scenes considered

Research checked 2026-12-19.

1. [RoboCasa scenes](https://robocasa.ai/docs/build/html/assets/scenes.html): native MuJoCo kitchens, interactive cabinets, drawers and appliances; independent layout/style configuration. Best external candidate for future kitchen appliance and room-layout reuse. [Source](https://github.com/robocasa/robocasa). Code license does not automatically establish third-party asset redistribution terms.
2. [Reachy2 MuJoCo assets](https://github.com/pollen-robotics/reachy2_mujoco_assets): includes kitchen_scene.xml adapted from RoboCasa, plus table/base/fruits scenes. Useful example of moving kitchen assets across robot setups, but its Reachy robot/controller should not replace our Panda. Not imported into this version.
3. [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): useful robot-model source, rather than a ready household-room library. We already have Panda assets and retain our own robot.
4. Local robosuite arena XMLs provide basic tables/bins/empty arenas. Existing selected dishwasher has a richer kitchen and known local assets, so this version reuses that kitchen rather than downloading a second overlapping room.

Actual current reuse: one kitchen seed for two variants; one workbench furniture system for repair and packing; common table/cabinet/shelf/material modules for home storage. No external scene download was needed for this first review. Full RoboCasa import is a possible next integration step, not claimed complete.
