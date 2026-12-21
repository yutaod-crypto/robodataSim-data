import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import sys,json,mujoco as m,numpy as np
from PIL import Image
p=Path(sys.argv[1]);results={}
def reset(model):
 d=m.MjData(model)
 for n,q in json.loads((p/'robot_initial.json').read_text()).items():d.qpos[model.jnt_qposadr[m.mj_name2id(model,m.mjtObj.mjOBJ_JOINT,n)]]=q
 for i in range(model.nu):d.ctrl[i]=d.qpos[model.jnt_qposadr[model.actuator_trnid[i,0]]]
 m.mj_forward(model,d);return d
for stem in ['kitchen_dining','kitchen_prep']:
 model=m.MjModel.from_xml_path(str(p/(stem+'.xml')));d=reset(model);entry={}
 for _ in range(1000):m.mj_step(model,d)
 for n in ['side_cutting_board','prep_cutting_board']:
  bid=m.mj_name2id(model,m.mjtObj.mjOBJ_BODY,n)
  if bid<0:continue
  settled=d.xpos[bid].copy();j=m.mj_name2id(model,m.mjtObj.mjOBJ_JOINT,n+'_free');assert model.jnt_type[j]==m.mjtJoint.mjJNT_FREE
  # Independent diagnostic: external force lifts board, then gravity returns it.
  test=reset(model)
  for _ in range(1000):m.mj_step(model,test)
  z0=float(test.xpos[bid,2]);test.xfrc_applied[bid,2]=model.body_mass[bid]*(9.81+4)
  for _ in range(100):m.mj_step(model,test)
  lift=float(test.xpos[bid,2]-z0);test.xfrc_applied[:]=0
  for _ in range(1000):m.mj_step(model,test)
  returned=float(test.xpos[bid,2]);good=lift>.05 and abs(returned-z0)<.002 and np.isfinite(test.qpos).all()
  entry[n]={'mass_kg':float(model.body_mass[bid]),'free_joint':True,'settled_xyz_m':settled.tolist(),'external_force_lift_m':lift,'return_z_error_m':returned-z0,'passed':bool(good)};assert good,(stem,n,entry[n])
 with m.Renderer(model,1000,1600) as ren:
  opt=m.MjvOption();opt.geomgroup[3]=0
  for cam in ['overview','task_camera','counter_detail']:
   ren.update_scene(d,camera=cam,scene_option=opt);Image.fromarray(ren.render()).save(p/(stem+'_'+cam+'.jpg'),quality=95)
 clean=m.MjModel.from_xml_path(str(p/(stem+'_without_boards.xml')));cd=reset(clean)
 entry['board_free_variant']={'removed_bodies':all(m.mj_name2id(clean,m.mjtObj.mjOBJ_BODY,n)<0 for n in ['side_cutting_board','prep_cutting_board']),'no_ghost_colliders':all(m.mj_name2id(clean,m.mjtObj.mjOBJ_GEOM,n)<0 for n in ['scene_0363_coll','scene_0363','prep_board'])};assert all(entry['board_free_variant'].values())
 with m.Renderer(clean,1000,1600) as ren:
  opt=m.MjvOption();opt.geomgroup[3]=0;ren.update_scene(cd,camera='counter_detail',scene_option=opt);Image.fromarray(ren.render()).save(p/(stem+'_without_boards.jpg'),quality=95)
 results[stem]=entry
 print(stem,entry,flush=True)
(p/'kitchen_validation.json').write_text(json.dumps(results,indent=2))
