"""Static public task rules; never expose hidden labels or evaluator history."""
PROFILE='label_public_rules_v1'
VISIBILITY_RULE=('Label inspection is checked using the main wrist camera, robot0_eye_in_hand: make each label clearly visible and unobstructed in that camera during a control step. Seeing it only in the overview camera does not count. Both labels must be inspected before either package is released label-side down. Upright means label-side down for stacking, weighing and sorting. Either package may be weighed first, but sort that package before weighing the other. The scale must settle with just one released package on it. If both remembered labels have the same color, both packages belong in that color tray, with their footprints contained and supported on its floor.')
def instruction(env,rules,early_rule):return rules+'\n'+VISIBILITY_RULE+'\n'+early_rule

def install_wire_hook():
    from amp.robots.capgym import client
    if getattr(client.pack_frame,'public_cue_profile',None)==PROFILE:return
    original=client.pack_frame
    def pack(frame,**kwargs):
        if hasattr(frame,'public_instruction'):kwargs['instruction']=frame.public_instruction
        return original(frame,**kwargs)
    pack.public_cue_profile=PROFILE
    client.pack_frame=pack
