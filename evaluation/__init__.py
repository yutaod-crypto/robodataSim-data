"""Current HorizonLogic single-arm scoring defaults.

Call configure after restoring each fresh environment and before policy actions.
"""
import json
from pathlib import Path

_ROOT = Path(__file__).resolve().parent
DEFAULTS = json.loads((_ROOT / 'defaults.json').read_text())


def configure(env, task, *, profile=None):
    """Apply current rules; explicit original scoring is for legacy reproduction."""
    if task not in DEFAULTS['tasks']:
        raise ValueError(f'Unknown single-arm task: {task}')
    selected = DEFAULTS['tasks'][task] if profile is None else profile
    if selected not in ('original', 'supported_placement_v2', 'battery_main_axis_v2', 'mapping_free_choice_v1', 'fridge_contact_v3', 'surface_placement_v3'):
        raise ValueError(f'Unknown scoring profile: {selected}')
    if hasattr(env, 'evaluation_scoring_profile'):
        raise ValueError('Configure a fresh restored environment only')
    if selected == 'surface_placement_v3':
        from .surface_placement_v3 import apply
        apply(env, task)
    elif selected == 'fridge_contact_v3':
        if task != 'fridge_memory':
            raise ValueError('Fridge contact profile applies only to fridge_memory')
        from .fridge_contact_v3 import apply
        apply(env)
    elif selected == 'mapping_free_choice_v1':
        if task != 'mapping_memory':
            raise ValueError('Free-choice mapping profile applies only to mapping_memory')
        from .supported_placement_v2.placement_rules_v2 import apply as placement
        from .mapping_free_choice_v1 import apply
        placement(env, task=task, profile='supported_placement_v2')
        apply(env)
    elif selected == 'battery_main_axis_v2':
        if task != 'battery_orientation':
            raise ValueError('Battery profile applies only to battery_orientation')
        from .battery_main_axis_v2 import apply
        apply(env)
    elif selected == 'supported_placement_v2':
        if task not in ('connector_recovery',) and DEFAULTS['tasks'][task] not in ('supported_placement_v2','mapping_free_choice_v1'):
            raise ValueError(f'{task} retains native scoring in this release')
        from .supported_placement_v2.placement_rules_v2 import apply
        apply(env, task=task, profile=selected)
    else:
        if task == 'battery_orientation' and hasattr(env, '_check_success_original'):
            env._check_success = env._check_success_original
        env.evaluation_scoring_profile = 'original'
    env.evaluation_protocol = DEFAULTS['protocol'] if profile is None else selected
    return env
