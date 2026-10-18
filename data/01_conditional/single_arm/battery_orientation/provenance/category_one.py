"""Maintained category-one source collections and controller contracts."""
from pathlib import Path
import json

ROOT = Path(__file__).resolve().parents[2]
TASKS = {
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


def controller(task, env_info):
    if task == 'filter_installation':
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
    if task == 'filter_installation':
        folder = ROOT / 'custom_tasks/filter_installation' / str(group.attrs['source_dataset']) / f"seed_{int(group.attrs['seed'])}"
        return json.loads((folder / 'replay_check.json').read_text())
    return {'status': 'not_stored_in_source', 'passed': None}
