"""Versioned host-side mapping-memory amendment; no physics or pose changes."""
from types import MethodType
from pathlib import Path
import hashlib
import numpy as np
PROFILE='mapping_free_choice_v1'
INSTRUCTION=('Scene: two identical bread slices, a green lettuce slice, a red meat slice, a fixed four-drawer cabinet and an assembly board. '
 'Choose which drawer holds each ingredient and remember your choices. Any packing order and any one-to-one ingredient-to-drawer assignment are allowed; the bread slices are interchangeable. '
 'Put one ingredient fully inside each drawer, release all four ingredients, then close all four drawers before retrieving anything. '
 'Recall the locations without searching. Open a drawer containing an ingredient that is legal next, and retrieve and release one ingredient at a time on the board: bread, either filling, the other filling, then bread. '
 'Do not open another drawer before placing the chosen ingredient. Opening an incorrect first drawer, searching additional drawers before placement, placing multiple new ingredients together, or violating the sandwich order permanently fails the task. '
 'The cabinet levels are marked with one through four stripes, bottom to top. Drawers slide outward; they are not hinged lids. '
 'Build a stable released sandwich anywhere on the board, with all layers face up, each supported by and adequately overlapping the layer below. Exact centering is not required. '
 'Final drawer closure is not scored after retrieval. Packing assignments and packing order are your own choices, not hidden targets.')
def chosen_mapping(measurements):
    """Freeze only a complete, unambiguous bijection of four released parts."""
    if len(measurements['inside'])!=4 or not all(measurements['released']):return None
    rows=[[j for j,inside in enumerate(row) if inside] for row in measurements['inside']]
    if any(len(row)!=1 for row in rows):return None
    mapping=[row[0] for row in rows]
    return mapping if len(set(mapping))==4 else None

def apply(env):
    if getattr(env,'evaluation_scoring_profile',None)!='supported_placement_v2':
        raise ValueError('Apply supported_placement_v2 to a fresh mapping environment first')
    if not hasattr(env,'mapping') or not hasattr(env,'parts') or len(env.parts)!=4:
        raise ValueError('This profile applies only to four-ingredient mapping_memory')
    native_post=env._post_action
    def post(self,action):
        if self.history.phase=='pack':
            mapping=chosen_mapping(self.measurements())
            if mapping is not None:
                # If concealment is abandoned, packing resumes and a new valid
                # arrangement may be chosen. Native concealment checks validate
                # containment/release again before retrieval begins.
                self.mapping=np.asarray(mapping,dtype=int)
                self.history.mapping=list(mapping)
        return native_post(action)
    env._post_action=MethodType(post,env)
    env.evaluation_scoring_profile=PROFILE
    env.evaluation_scoring_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    for name in ('status','evaluator_status'):
        previous=getattr(env,name,None)
        if callable(previous):
            def status(self,_previous=previous):
                result=dict(_previous())
                result['evaluation_scoring_profile']=PROFILE
                result['evaluation_scoring_sha256']=self.evaluation_scoring_sha256
                return result
            setattr(env,name,MethodType(status,env))
    env.evaluation_instruction=INSTRUCTION
    def instruction(self):
        cues={'pack':'Choose and remember one distinct drawer per ingredient.',
              'conceal':'Close all four drawers while the ingredients remain inside.',
              'assemble':'Recall your chosen drawers without searching; build bread, filling, filling, bread.',
              'complete':'Assembly sequence finished; the stack must still satisfy the physical requirements.'}
        return INSTRUCTION+'\nCurrent public task cue: '+cues[self.history.phase]
    env.instruction=MethodType(instruction,env)
    # Keep observation shapes but remove obsolete assigned-mapping/order cues.
    # Public text conveys the task; hidden history stays host-only.
    def no_assignment(cache):return np.zeros(16)
    no_assignment.__modality__='task'
    for name in ('storage_assignment','packing_order'):
        if name in getattr(env,'_observables',{}):
            env._observables[name].set_sensor(no_assignment)
            env._observables[name].reset()
            if hasattr(env,'_obs_cache'):env._obs_cache[name]=np.zeros(16)
    return env
