import sys,json,hashlib
from pathlib import Path
r=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(r/'test scene example/runtime'));sys.path.insert(0,str(r))
import numpy as np
from scipy.spatial.transform import Rotation
from custom_tasks.battery_orientation.envs.task01_battery_orientation import BatteryOrientationClosure
from evaluation.battery_main_axis_v2 import success

e=BatteryOrientationClosure(seed=1100000,has_renderer=False,has_offscreen_renderer=False,use_camera_obs=False,ignore_done=True)
e.reset()
base=e.sim.get_state().flatten().copy(); rows=[]
def place(obj,pos,quat):e.sim.data.set_joint_qpos(obj.joints[0],np.r_[pos,quat])
for name,inside,reverse,roll,cap,expected in [('upright',True,False,0,'closed',True),('sideways',True,False,90,'closed',True),('rolled180',True,False,180,'closed',True),('open_cap',True,False,90,'away',False),('high_cap',True,False,90,'high',False),('tilted_cap',True,False,90,'tilted',False),('missing_battery',False,False,90,'closed',False),('wrong_polarity',True,True,90,'closed',False)]:
 e.sim.set_state_from_flattened(base);e.sim.forward()
 pos=e.sim.data.body_xpos[e.compartment_body_id].copy();rot=e._compartment_rotmat();cq=e.sim.data.body_xquat[e.compartment_body_id].copy()
 local=np.array([0.,0.,e.compartment.base_half_height+e.battery.half_height]);local[0]+=0 if inside else .3
 br=Rotation.from_matrix(rot)*Rotation.from_euler('z',180 if reverse else 0,degrees=True)*Rotation.from_euler('x',roll,degrees=True)
 place(e.battery,pos+rot@local,br.as_quat(scalar_first=True))
 lp=np.array([0.,0.,e.compartment.base_half_height+2*e.compartment.wall_half_height+e.lid.half_height]);lp[0]+=.3 if cap=='away' else 0;lp[2]+=.1 if cap=='high' else 0
 lq=(Rotation.from_matrix(rot)*Rotation.from_euler('x',90,degrees=True)).as_quat(scalar_first=True) if cap=='tilted' else cq
 place(e.lid,pos+rot@lp,lq);e.sim.forward()
 actual=bool(e._check_success());overlay=success(e);legacy=bool(e._check_success_original())
 assert actual==overlay==expected,(name,actual,expected)
 rows.append(dict(case=name,expected=expected,portable_success=actual,overlay_success=overlay,legacy_success=legacy))
# Frozen initial states must remain unsolved under this amendment.
from horizonlogic_eval.scene import resolved_xml
reset_checks=[]
for scene in sorted((r/'test scene example/scenes/battery_orientation').glob('scene_*')):
 e.reset_from_xml_string(resolved_xml(scene));e.sim.reset()
 with np.load(scene/'initial_state.npz',allow_pickle=False) as state:e.sim.set_state_from_flattened(state['state'])
 e.sim.forward();assert not e._check_success(),scene.name
 reset_checks.append(dict(scene=scene.name,initial_success=False))
e.close()
out={'profile':'battery_main_axis_v2','native_predicate_fixtures':rows,'frozen_initial_states':reset_checks,'note':'Diagnostic state placements are checker tests, not policy successes. All 20 portable battery resets remain unsolved.','scorer_sha256':hashlib.sha256((r/'evaluation/battery_main_axis_v2/__init__.py').read_bytes()).hexdigest()}
(r/'evaluation/battery_main_axis_v2/validation.json').write_text(json.dumps(out,indent=2)+'\n')
print(json.dumps(out,indent=2))
