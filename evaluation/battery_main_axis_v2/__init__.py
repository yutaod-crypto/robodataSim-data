"""Battery main-axis polarity, insertion, and cap-closure scoring."""
import hashlib
import json
from pathlib import Path
from types import MethodType

PROFILE = 'battery_main_axis_v2'
INSTRUCTION = json.loads(Path(__file__).with_name('instructions.json').read_text())['instruction']

def success(env):
    return bool(env._battery_in_slot()
                and env._polarity_alignment() >= env.polarity_alignment_thresh
                and env._lid_closed())

def apply(env):
    env._check_success = MethodType(success, env)
    env.evaluation_scoring_profile = PROFILE
    env.evaluation_instruction = INSTRUCTION
    env.evaluation_scoring_sha256 = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    return env
