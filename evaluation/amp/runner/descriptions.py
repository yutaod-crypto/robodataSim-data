"""Validate and assemble collaborator-authored public task descriptions."""
import json,hashlib
from pathlib import Path
from run_policy import PACKAGE,CONFIG
FIELDS=('scene','objective_and_rules','observation_rules','termination_rules')
def load(task):
    path=Path(CONFIG.get('description_file') or PACKAGE/'descriptions'/(task+'.json')).resolve()
    raw=path.read_bytes()
    if CONFIG.get('description_sha256') and hashlib.sha256(raw).hexdigest()!=CONFIG['description_sha256']:raise ValueError('Description changed after campaign freeze')
    obj=json.loads(raw)
    if obj.get('task')!=task:raise ValueError('Description task does not match selected task')
    for key in FIELDS:
        val=obj.get(key)
        if not isinstance(val,str) or not val.strip() or any(x in val for x in ('TODO','REPLACE_ME','<describe')):raise ValueError('Complete description field: '+key)
    return obj['scene']+' '+obj['objective_and_rules']+'\n'+obj['observation_rules']+'\n'+obj['termination_rules']
