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
    if selected not in ('original', DEFAULTS['protocol']):
        raise ValueError(f'Unknown scoring profile: {selected}')
    if hasattr(env, 'evaluation_scoring_profile'):
        raise ValueError('Configure a fresh restored environment only')
    if selected != 'original':
        if DEFAULTS['tasks'][task] == 'original':
            raise ValueError(f'{task} retains native scoring in this release')
        from .supported_placement_v2.placement_rules_v2 import apply
        apply(env, task=task, profile=selected)
    else:
        env.evaluation_scoring_profile = 'original'
    env.evaluation_protocol = DEFAULTS['protocol'] if profile is None else selected
    return env
