"""Maintained source collections and controller contracts (legacy module name)."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
TASKS = {
    'individual_packaging': {
        'source': 'custom_tasks/categories/05_ordering/individual_packaging/demonstrations/successes/demonstrations.hdf5',
        'output': 'exports/lerobot/05_ordering/single_arm/individual_packaging',
        'episodes': 10, 'frames': 77662, 'control': 'joint_position',
        'source_mujoco_version': '3.9.0',
        'instruction': 'Insert the loose foam pad into the long protective case first, then put the bottle on the pad and the jar into the octagonal case. Close both cases, place them inside the delivery box, then close its outer lid. Either case may be prepared first.',
        'notes': 'Ten complete metric-passing recordings with distinct seeded layouts and three pad-release gestures. Exact action/context replay verified. Human review pending. Legacy source does not store env_info; the absolute joint controller is documented by the recorded task implementation. Original arrays are unchanged.',
    },
    'shelf_assembly': {
        'source': 'custom_tasks/categories/05_ordering/shelf_assembly/demonstrations/randomized_10/successes.hdf5',
        'output': 'exports/lerobot/05_ordering/single_arm/shelf_assembly',
        'episodes': 10, 'frames': 46175, 'control': 'joint_position',
        'source_mujoco_version': '3.9.0',
        'instruction': 'Assemble both side walls on the base, insert the middle shelf from behind, slide in the back panel, then fit the top.',
        'notes': 'Ten complete metric-passing recordings with exact action replay verified. Human review pending. Small fixed-slot pose variation, fixed dimensions. Seven absolute joint targets plus gripper.',
    },
    'picture_frame_assembly': {
        'source': 'custom_tasks/categories/05_ordering/picture_frame_assembly/demonstrations/success/successes.hdf5',
        'output': 'exports/lerobot/05_ordering/single_arm/picture_frame_assembly',
        'episodes': 10, 'frames': 65948, 'control': 'joint_position',
        'source_mujoco_version': '3.9.0',
        'instruction': 'Place the clear panel, picture facing the front, and backing into the frame. Close both retaining tabs, unfold the stand, then turn the frame upright.',
        'notes': 'Ten complete passive_detents_v1 metric passes (022–028,030–032), exact action replay verified. Human review pending. Small fixed-slot pose variation only; earlier friction-only versions and failed029 excluded. Seven absolute joint targets plus gripper.',
    },
    'bench_assembly': {
        'source': 'custom_tasks/bench_assembly/demonstrations/randomized_10/successes.hdf5',
        'output': 'exports/lerobot/05_ordering/single_arm/bench_assembly',
        'episodes': 10, 'frames': 27047, 'control': 'joint_position',
        'source_mujoco_version': '3.9.0',
        'instruction': 'Turn the tabletop over to expose its underside clips. Insert both black leg frames, then turn the assembled table upright and place it in the green area.',
        'notes': 'Ten metric-passing complete recordings; five left/right source layouts, two examples each, with physical size variation. Human visual review pending. Seven absolute arm joint targets plus gripper; not OSC deltas.',
    },
    'battery_orientation': {
        'source': 'custom_tasks/battery_orientation/demonstrations/1790086006_6760588_scripted/demo.hdf5',
        'episodes': 10, 'frames': 16769, 'control': 'osc_pose',
        'instruction': 'Orient the battery so its terminals match the compartment, insert it fully, then place the lid to close the compartment.',
        'notes': 'Legacy maintained collection: source seeds and terminal states were not saved; absent fields remain null. No new demonstrations or seed labels are invented.',
    },
    'delivery_box': {
        'source': 'custom_tasks/delivery_box/v2/demonstrations/ten_successes_packing2_rechecked/demo.hdf5',
        'episodes': 10, 'frames': 34615, 'control': 'osc_pose',
        'instruction': 'Pack the cup, jar, water bottle and spoon fully inside the delivery box, then close its lid.',
        'notes': 'Maintained V2 packing2 collection. Original commands and states are unchanged; source replay validation is retained.',
    },
    'filter_installation': {
        'source': 'custom_tasks/filter_installation/demonstrations/success/successes.hdf5',
        'episodes': 12, 'frames': 33555, 'control': 'joint_position',
        'instruction': 'Insert and turn the filter cartridge to lock it, install the prefilter and retaining collar, then close the cover.',
        'notes': 'Twelve user-approved recordings: baseline ten plus two approved randomized-placement examples. Actions are seven absolute joint targets in radians plus gripper, not OSC deltas.',
    },
}

# Publication helpers remain scoped to category one; the generic converter also
# accepts later categories. Dishwasher retains its separate original exporter.
CATEGORY_ONE_TASKS = {name: TASKS[name] for name in (
    'battery_orientation', 'delivery_box', 'filter_installation')}


def controller(task, env_info):
    if TASKS[task]['control'] == 'joint_position':
        return dict(type='BASIC', body_parts=dict(right=dict(
            type='JOINT_POSITION', input_type='absolute', input_max=4., input_min=-4.,
            output_max=4., output_min=-4., kp=150, damping_ratio=1,
            impedance_mode='fixed', interpolation=None, ramp_ratio=.2, gripper=dict(type='GRIP'))))
    if 'controller_configs' in env_info:
        return env_info['controller_configs']
    return json.loads((ROOT / 'robosuite/controllers/config/robots/default_panda.json').read_text())


def replay_evidence(task, group):
    if 'replay_validation' in group.attrs:
        return json.loads(group.attrs['replay_validation'])
    if task == 'individual_packaging':
        folder = ROOT / 'custom_tasks/categories/05_ordering/individual_packaging/demonstrations/review' / str(group.attrs['source_attempt'])
        return json.loads((folder / 'replay_check.json').read_text())
    if task == 'filter_installation':
        folder = ROOT / 'custom_tasks/filter_installation' / str(group.attrs['source_dataset']) / f"seed_{int(group.attrs['seed'])}"
        return json.loads((folder / 'replay_check.json').read_text())
    return {'status': 'not_stored_in_source', 'passed': None}
