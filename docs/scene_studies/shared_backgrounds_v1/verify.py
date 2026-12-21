import sys
import mujoco as m,numpy as np,json,tempfile,shutil,xml.etree.ElementTree as E
from pathlib import Path
p=Path(sys.argv[1] if len(sys.argv)>1 else '.').resolve();res={}
with tempfile.TemporaryDirectory(prefix='shared-scenes-portability-') as td:
 dst=Path(td)/'bundle';shutil.copytree(p,dst)
 for stem in json.loads((p/'layouts.json').read_text()):
  root=E.parse(dst/(stem+'.xml'));w=root.find('worldbody');b=E.SubElement(w,'body',{'name':'diagnostic_sphere','pos':'.3 -.1 1.12'});E.SubElement(b,'freejoint',{'name':'probe_free'});E.SubElement(b,'geom',{'type':'sphere','size':'.015','mass':'.05'})
  test=dst/'probe.xml';root.write(test);model=m.MjModel.from_xml_path(str(test));d=m.MjData(model)
  for n,q in json.loads((p/'robot_initial.json').read_text()).items():d.qpos[model.jnt_qposadr[m.mj_name2id(model,m.mjtObj.mjOBJ_JOINT,n)]]=q
  for i in range(model.nu):d.ctrl[i]=d.qpos[model.jnt_qposadr[model.actuator_trnid[i,0]]]
  for _ in range(1000):m.mj_step(model,d)
  bid=m.mj_name2id(model,m.mjtObj.mjOBJ_BODY,'diagnostic_sphere');z=float(d.xpos[bid,2]);expected=.815 if stem.startswith('kitchen') else .855 if stem=='home_storage' else .863
  res[stem]={'relocated_load':True,'surface_probe_final_z_m':z,'expected_z_m':expected,'support_pass':abs(z-expected)<.002,'finite':bool(np.isfinite(d.qpos).all())}
(p/'support_validation.json').write_text(json.dumps(res,indent=2));print(json.dumps(res,indent=2));assert all(x['support_pass'] for x in res.values())
