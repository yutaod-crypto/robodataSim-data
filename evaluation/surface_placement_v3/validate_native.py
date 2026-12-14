import sys,os,json,inspect
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from types import MethodType
import argparse
parser=argparse.ArgumentParser(description='Native placement predicate fixtures; no model calls')
parser.add_argument('task');parser.add_argument('episode',type=int)
parser.add_argument('--repository',type=Path,default=Path(__file__).resolve().parents[2])
parser.add_argument('--package',type=Path,help='AMP package; defaults to repository/evaluation/amp')
parser.add_argument('--output',type=Path,required=True)
args=parser.parse_args();R=args.repository.resolve();P=(args.package or R/'evaluation/amp').resolve();task=args.task;ep=args.episode
os.environ.update(HORIZON_REPOSITORY=str(R),AMP_TASK=task,AMP_EVAL_EPISODE=str(ep),MUJOCO_GL='egl',PYTHONDONTWRITEBYTECODE='1')
os.environ.setdefault('HORIZON_RUN_CONFIG',str(P/'configs/label-memory-login.json'))
sys.path.insert(0,str(P/'runner'))
from task_adapter import RepairAdapter
from evaluation.surface_placement_v3 import supported_on,body
from evaluation.supported_placement_v2 import placement_rules_v2 as support
from evaluation import configure
from horizonlogic_eval.heldout import make_native
A=RepairAdapter();e=A.env;rows=[];extra=None

def check(name,value):
 rows.append(dict(name=name,passed=bool(value)));assert value,name

def put(name,p,rot=np.eye(3)):
 m,d=support.models(e);bid=body(e,name);jid=m.body_jntadr[bid];assert m.jnt_type[jid]==0
 adr=m.jnt_qposadr[jid];d.qpos[adr:adr+7]=np.r_[p,Rotation.from_matrix(rot).as_quat()[[3,0,1,2]]];d.qvel[m.jnt_dofadr[jid]:m.jnt_dofadr[jid]+6]=0;e.sim.forward()

def place(name,xy,top,rot=np.eye(3)):
 put(name,[*xy,top+.3],rot);p=e.pose(name)[0];p[2]+=top-support.body_points(e,body(e,name))[:,2].min()-.0002;put(name,p,rot)

def top(gid):return support.points(e,gid)[:,2].max()
def result():
 out=args.output;out.mkdir(parents=True,exist_ok=True)
 (out/f'{task}-{ep}.json').write_text(json.dumps(dict(task=task,episode=ep,scope='Constructed checker fixtures, not policy success or trajectory examples',checks=rows),indent=2)+'\n')
try:
 check('profile_installed',e.evaluation_scoring_profile=='surface_placement_v3')
 if task=='boba_tea_allocation':
  gid=support.geom_id(e,'mat0_base');p=e.pose('mat0')[0];xy=p[:2]+[.035,0];place('cup0',xy,top(gid))
  check('offcenter_cup_supported',e.measurements()['cups']['cup0']['on_mat']);check('old_center_rule_rejects',not type(e).measurements(e)['cups']['cup0']['on_mat'])
  p0=e.pose('cup0')[0];put('cup0',p0+[0,0,.05]);check('floating_cup_rejected',not e.measurements()['cups']['cup0']['on_mat'])
  place('cup0',xy+[.12,0],top(gid));check('outside_mat_rejected',not e.measurements()['cups']['cup0']['on_mat'])
 elif task=='burger_allocation':
  gid=support.geom_id(e,'plate0_floor');p=e.pose('plate0')[0];place('bread0',p[:2]+[0,.027],top(gid));v=e.evaluator_status();old=type(e).evaluator_status(e)
  check('offcenter_bread_counts_as_supported', 'bread0' in v['meals'][0]['supported']);check('old_center_rule_rejects', 'bread0' not in old['meals'][0]['supported']);check('precut_subclass_metadata_preserved',v['required_robot_cuts']==['meat'] and v['cucumber_preparation']=='supplied_precut')
  p0=e.pose('bread0')[0];put('bread0',p0+[0,0,.05]);check('floating_bread_rejected','bread0' not in e.evaluator_status()['meals'][0]['supported'])
  place('bread0',p[:2]+[.15,0],top(gid));check('outside_plate_rejected','bread0' not in e.evaluator_status()['meals'][0]['supported'])
 elif task=='lunchbox_cleanup':
  check('amendment_survives_enhanced_history_restore',getattr(e.history,'_surface_placement_bound',False))
  p=e.pose('sponge_tray')[0];target=body(e,'sponge_tray');height=max(top(g) for g in support.geoms(e,target));place('sponge',p[:2]+[.033,.027],height)
  v=e.history.status();old=type(e.history).status(e.history)
  check('offcenter_sponge_on_tray_accepted',v['sponge_returned']);check('old_center_rule_rejects',not old['sponge_returned']);check('other_lunchbox_rules_preserved',all(v[k]==old[k] for k in v if k not in ('success','sponge_returned')))
  pos=e.pose('sponge')[0];put('sponge',pos+[0,0,.04]);check('floating_sponge_rejected',not e.history.status()['sponge_returned'])
  place('sponge',p[:2]+[.2,0],height);check('outside_tray_rejected',not e.history.status()['sponge_returned'])
 elif task=='pizza_allocation':
  gid=support.geom_id(e,'table_collision');z=top(gid);rot=Rotation.from_euler('x',90,degrees=True).as_matrix()
  for name,xy in [('sauce',[-.3,-.3]),('cheese',[-.3,.3]),('brush',[-.25,0])]:place(name,xy,z,rot if name=='brush' else np.eye(3))
  check('sideways_brush_accepted',e.status()['tools_parked']);check('old_brush_orientation_rejects',not type(e).status(e)['tools_parked'])
  place('sauce',[-.3,-.3],z,rot);check('container_upright_requirement_retained',not e.status()['tools_parked']);place('sauce',[-.3,-.3],z)
  p=e.pose('brush')[0];put('brush',p+[0,0,.05],rot);check('floating_brush_rejected',not e.status()['tools_parked'])
 else:
  # Regression for the earlier staging amendment, via the real post-action wrapper.
  e.extracted=True;e.recovery_history['bridge_staged']=False
  gid=support.geom_id(e,'table_collision');place('connector',[-.30,.28],top(gid));e._post_action(np.zeros(e.action_dim))
  check('earlier_offcenter_staging_fix_retained',e.recovery_history['bridge_staged'])
  # Separate native development constructor exercises damaged branch, absent from selected ten resets.
  olde=e;extra=make_native('connector_recovery',dict(seed=0,snapshot=None),{'initial_context':{'condition':'damaged'}});extra.reset();configure(extra,'connector_recovery');e=extra
  check('real_damaged_branch_constructor',e.condition=='damaged');e.extracted=True
  gid=support.geom_id(e,'discard_floor');p=e.pose('discard')[0]
  # Inverted bridge rests on its ridge; the bar clears the low tray rim.
  place('connector',p[:2]+[.043,.030],top(gid),Rotation.from_euler('x',180,degrees=True).as_matrix());v=e.status();old=type(e).status(e)
  check('offcenter_discard_supported',v['branch_correct']);check('old_discard_circle_rejects',not old['branch_correct']);check('other_connector_conditions_preserved',all(v[k]==old[k] for k in v if k not in ('success','branch_correct')))
  e.extracted=False;check('extraction_still_required',not e.status()['branch_correct']);e.extracted=True
  pos=e.pose('connector')[0];put('connector',pos+[0,0,.08]);check('floating_discard_rejected',not e.status()['branch_correct'])
  place('connector',p[:2]+[.2,0],top(gid));check('outside_discard_rejected',not e.status()['branch_correct'])
finally:
 result()
 if extra:extra.close()
 A.close()
print(json.dumps(rows))
