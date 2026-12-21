import os
os.environ.setdefault('MUJOCO_GL','egl')
import mujoco as m,numpy as np,json,sys
from PIL import Image,ImageDraw
from pathlib import Path
p=Path(sys.argv[1]); init=json.loads((p/'robot_initial.json').read_text());results={};imgs=[]
for stem,label in json.loads((p/'layouts.json').read_text()).items():
 model=m.MjModel.from_xml_path(str(p/(stem+'.xml')));d=m.MjData(model)
 for n,q in init.items():
  j=m.mj_name2id(model,m.mjtObj.mjOBJ_JOINT,n)
  if j>=0:d.qpos[model.jnt_qposadr[j]]=q
 for j in range(model.nu):d.ctrl[j]=d.qpos[model.jnt_qposadr[model.actuator_trnid[j,0]]]
 m.mj_forward(model,d)
 contacts=[]
 for c in d.contact:
  if c.dist < -.001:contacts.append({'geom1':m.mj_id2name(model,m.mjtObj.mjOBJ_GEOM,c.geom1),'geom2':m.mj_id2name(model,m.mjtObj.mjOBJ_GEOM,c.geom2),'depth_m':float(c.dist)})
 q0=d.qpos.copy()
 for _ in range(500):m.mj_step(model,d)
 results[stem]={'compiled':True,'geoms':model.ngeom,'initial_penetrations_over_1mm':contacts,'finite_after_1s':bool(np.isfinite(d.qpos).all()),'max_joint_drift_after_1s':float(np.abs(q0-d.qpos).max()),'physics_time_seconds':d.time}
 # Render initial pose so comparisons share configuration.
 d=m.MjData(model)
 for n,q in init.items():d.qpos[model.jnt_qposadr[m.mj_name2id(model,m.mjtObj.mjOBJ_JOINT,n)]]=q
 m.mj_forward(model,d)
 with m.Renderer(model,height=1000,width=1600) as ren:
  opt=m.MjvOption();opt.geomgroup[3]=0
  for cam in ['overview','task_camera','robot0_eye_in_hand']:
   ren.update_scene(d,camera=cam,scene_option=opt);im=Image.fromarray(ren.render());im.save(p/(stem+'_'+cam+'.jpg'),quality=93)
   if cam=='overview':imgs.append((label,im.copy()))
 print(stem,results[stem],flush=True)
(p/'validation.json').write_text(json.dumps(results,indent=2))
canvas=Image.new('RGB',(1600,3*540),(24,30,33));draw=ImageDraw.Draw(canvas)
for i,(name,im) in enumerate(imgs):
 im.thumbnail((800,500));xx=(i%2)*800;yy=(i//2)*540;canvas.paste(im,(xx,yy+36));draw.text((xx+14,yy+10),name,fill='white')
canvas.save(p/'contact_sheet.jpg',quality=93)
