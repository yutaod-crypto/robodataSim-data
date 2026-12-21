import sys,json,time
from pathlib import Path
import mujoco as m
import mujoco.viewer
p=Path(__file__).parent
model=m.MjModel.from_xml_path(str(p/(sys.argv[1]+'.xml')));data=m.MjData(model)
for n,q in json.loads((p/'robot_initial.json').read_text()).items():data.qpos[model.jnt_qposadr[m.mj_name2id(model,m.mjtObj.mjOBJ_JOINT,n)]]=q
for i in range(model.nu):data.ctrl[i]=data.qpos[model.jnt_qposadr[model.actuator_trnid[i,0]]]
m.mj_forward(model,data)
with m.viewer.launch_passive(model,data) as viewer:
 viewer.cam.type=m.mjtCamera.mjCAMERA_FIXED;viewer.cam.fixedcamid=m.mj_name2id(model,m.mjtObj.mjOBJ_CAMERA,'overview');viewer.opt.geomgroup[3]=0
 while viewer.is_running():
  start=time.monotonic();m.mj_step(model,data);viewer.sync();time.sleep(max(0,model.opt.timestep-(time.monotonic()-start)))
