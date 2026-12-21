import os
os.environ.setdefault('MUJOCO_GL','egl')
from pathlib import Path
import sys
import mujoco as m,numpy as np,json
from PIL import Image,ImageDraw
p=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve();models=[];records={}
for stem in ['packing_station_flat','packing_station']:
 model=m.MjModel.from_xml_path(str(p/(stem+'.xml')));models.append(model);d=m.MjData(model)
 for n,q in json.loads((p/'robot_initial.json').read_text()).items():d.qpos[model.jnt_qposadr[m.mj_name2id(model,m.mjtObj.mjOBJ_JOINT,n)]]=q
 m.mj_forward(model,d)
 with m.Renderer(model,height=1000,width=1600) as ren:
  for cam in ['overview','material_detail']:
   opt=m.MjvOption();opt.geomgroup[3]=0;ren.update_scene(d,camera=cam,scene_option=opt);Image.fromarray(ren.render()).save(p/(stem+'_'+cam+'.jpg'),quality=95)
a,b=models
fields=['geom_pos','geom_quat','geom_size','geom_type','geom_contype','geom_conaffinity','body_mass','body_inertia','jnt_range','actuator_gainprm','cam_pos','cam_quat']
records['material_only_physical_arrays_identical']={n:bool(np.array_equal(getattr(a,n),getattr(b,n))) for n in fields}
for model in models:
 d=m.MjData(model)
 for n,q in json.loads((p/'robot_initial.json').read_text()).items():d.qpos[model.jnt_qposadr[m.mj_name2id(model,m.mjtObj.mjOBJ_JOINT,n)]]=q
 for i in range(model.nu):d.ctrl[i]=d.qpos[model.jnt_qposadr[model.actuator_trnid[i,0]]]
 for _ in range(500):m.mj_step(model,d)
 if model is a:q0=d.qpos.copy()
 else:records['identical_1second_rollout']=bool(np.array_equal(q0,d.qpos))
# World X clearance from the actual window sill; bounds of layout fixtures.
import xml.etree.ElementTree as E
r=E.parse(p/'packing_station.xml');world=r.find('worldbody')
def bounds(n):
 g=world.find(f"geom[@name='{n}']");x=float(g.get('pos').split()[0]);half=float(g.get('size').split()[0]);return [x-half,x+half]
win=bounds('window_sill');board=bounds('pegboard');leftpost=bounds('supply_shelf_upright-0.385')
records['window_clearance_m']={'pegboard_to_sill':win[0]-board[1],'sill_to_shelf':leftpost[0]-win[1]};assert min(records['window_clearance_m'].values())>0
(p/'material_validation.json').write_text(json.dumps(records,indent=2));assert all(records['material_only_physical_arrays_identical'].values()) and records['identical_1second_rollout']
for cam in ['overview','material_detail']:
 im=Image.new('RGB',(3200,1050),(241,242,238));draw=ImageDraw.Draw(im)
 for i,(stem,title) in enumerate([('packing_station_flat','BEFORE — flat / procedural materials; corrected layout'),('packing_station','AFTER — real-surface texture maps; same geometry')]):
  im.paste(Image.open(p/(stem+'_'+cam+'.jpg')),(i*1600,50));draw.text((i*1600+20,16),title,fill=(20,30,30))
 im.save(p/('comparison_'+cam+'.jpg'),quality=95)
print(json.dumps(records,indent=2))
