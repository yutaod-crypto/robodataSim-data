"""Language and source contracts for the twenty 50-episode collections.

Instructions describe intended goals, never privileged reset assignments or the
branch selected by an evaluator. A task name is not a scene caption.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GROUPS = {
    '01_conditional': ['battery_orientation', 'dishwasher', 'delivery_box', 'filter_installation'],
    '02_memory': ['purse_memory', 'mapping_memory', 'label_memory', 'fridge_memory'],
    '03_branching': ['water_recovery', 'table_setting', 'lunchbox_cleanup', 'connector_recovery'],
    '04_resource_allocation': ['boba_tea_allocation', 'burger_allocation', 'flower_vase_allocation', 'pizza_allocation'],
    '05_ordering': ['shelf_assembly', 'individual_packaging', 'picture_frame_assembly', 'bench_assembly'],
}
INSTRUCTIONS = {
    'battery_orientation': 'Orient the battery so its terminals match the compartment, insert it fully, then place the lid to close the compartment.',
    'dishwasher': 'Extend the dishwasher rack, load the two large containers in the lower rack and the small container on the upper shelf, then retract the rack and close the door.',
    'delivery_box': 'Pack the cup, jar, water bottle and spoon fully inside the delivery box, then close its lid.',
    'filter_installation': 'Insert and turn the filter cartridge to lock it, install the prefilter and retaining collar, then close the cover.',
    'purse_memory': 'Put the gold key fob into one purse and remember which purse you used. Close the purses and move them into the cabinet. Then open the purse containing the fob and place the fob in the silver tray without opening the other purses.',
    'mapping_memory': 'Store the two bread slices, meat and vegetable slice in separate drawers and remember their locations. Close all drawers. Then retrieve the ingredients without searching and assemble bread, both fillings in either order, and bread on the board.',
    'label_memory': 'Inspect and remember the colored labels on both packages. Turn their labels face down and stack the packages on the operating mat. Weigh each package and place it in the station matching its remembered label color.',
    'fridge_memory': 'Remember where the milk, juice and yogurt belong. Clear the fridge, remove and wipe the shelf, then put the shelf and groceries back in their original places and close the drawer and door.',
    'water_recovery': 'Prepare an upright cup on the mat. Right the existing cup if it is tipped or upside down; fetch the spare only if the cup is missing. Pour water into the prepared cup and return the bottle upright.',
    'table_setting': 'Place the white plate inside the boundary on the woven placemat, the blue cup in its cup area, and the spoon in its utensil area. Correct missing, tipped or misoriented items as needed, leaving correctly placed items in place.',
    'lunchbox_cleanup': 'Inspect the lunchbox. Discard any leftovers in the trash can before wiping any stains with the sponge. Pack the milk carton, fruit, sandwich and snack into their matching compartments, then close the lunchbox.',
    'connector_recovery': 'Inspect both pillars and the bridge connector. Remove the bridge first if it obstructs a pillar repair. Seat and align both pillars, then fit the bridge across both pillars, reusing the existing parts.',
    'boba_tea_allocation': 'Make two cups of boba milk tea from the shared limited ingredients. Add pearls first, then milk and tea in similar proportions. Inspect the cups and fill each approximately to its marked 75% level, reserving enough ingredients for both.',
    'burger_allocation': 'Make two sandwiches. Distribute the six ready-cut cucumber slices, meat and limited sauce in proportion to the bread sizes. Cut only the meat. Inspect the sauce and add matching bread tops.',
    'flower_vase_allocation': 'Pour water from the shared jug into both vases to approximately their marked levels. Distribute the available flowers between the vases according to their opening sizes, placing each stem inside and leaving both arrangements supported.',
    'pizza_allocation': 'Pour the shared tomato sauce onto both pizza bases and spread it with the brush. Pour cheese onto both pizzas, allocating sauce and cheese in proportion to pizza size. Inspect the coverage and leave the tools and containers safely parked.',
    'shelf_assembly': 'Assemble both side walls on the base, insert the middle shelf from behind, slide in the back panel, then fit the top.',
    'individual_packaging': 'Insert the loose foam pad into the long protective case first, then put the bottle on the pad and the jar into the octagonal case. Close both cases, place them inside the delivery box, then close its outer lid. Either case may be prepared first.',
    'picture_frame_assembly': 'Place the clear panel, picture facing the front, and backing into the frame. Close both retaining tabs, unfold the stand, then turn the frame upright.',
    'bench_assembly': 'Turn the tabletop over to expose its underside clips. Insert both black leg frames, then turn the assembled table upright and place it in the green area.',
}
DYNAMIC = {'boba_tea_allocation', 'burger_allocation', 'flower_vase_allocation', 'pizza_allocation'}
TASKS = {
    task: dict(
        category=category,
        source=f'custom_tasks/categories/{category}/{task}/demonstrations/expansion_50/successes.hdf5',
        output=f'exports/lerobot/{category}/single_arm/{task}',
        episodes=50,
        control='osc_pose' if task in ('battery_orientation', 'dishwasher', 'delivery_box') else 'joint_position',
        instruction=INSTRUCTIONS[task],
        notes='Fifty distinct metric-passing source episodes with replay evidence; human review status retained separately.',
    )
    for category, tasks in GROUPS.items() for task in tasks
}
