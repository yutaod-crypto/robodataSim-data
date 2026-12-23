import json,xml.etree.ElementTree as E,numpy as np,mujoco as mj
from pathlib import Path
p=Path(__file__).resolve().parent
r=E.parse(p/'workshop.xml')
for e in r.iter():
 if e.get('file'):assert not Path(e.get('file')).is_absolute() and (p/e.get('file')).is_file()
m=mj.MjModel.from_xml_path(str(p/'workshop.xml'));b=mj.MjModel.from_xml_path(str(p/'source.xml'))
assert (m.nq,m.nv,m.nu)==(b.nq,b.nv,b.nu)
for n in ['task_camera','side_camera','robot0_eye_in_hand']:
 for k in ['pos','quat','fovy']:np.testing.assert_allclose(getattr(m.camera(n),k),getattr(b.camera(n),k))
for n in ['robot0_base']:np.testing.assert_allclose(m.body(n).pos,b.body(n).pos)
for k in ['pos','size']:np.testing.assert_allclose(getattr(m.geom('task_worktop_top'),k),getattr(b.geom('task_worktop_top'),k))
body=E.SubElement(r.find('worldbody'),'body',name='probe',pos='0 .1 .95');E.SubElement(body,'freejoint');E.SubElement(body,'geom',type='sphere',size='.025',mass='.08')
for e in r.iter():
 if e.get('file'):e.set('file',str(p/e.get('file')))
m=mj.MjModel.from_xml_string(E.tostring(r.getroot(),encoding='unicode'));d=mj.MjData(m)
for n,q in json.loads((p/'robot_initial.json').read_text()).items():d.joint(n).qpos[0]=q
for i in range(m.nu):d.ctrl[i]=d.qpos[m.jnt_qposadr[m.actuator_trnid[i,0]]]
mj.mj_forward(m,d);assert not d.ncon
np.testing.assert_allclose(d.body('robot0_base').xpos,[0,-.84,.912],atol=1e-6)
np.testing.assert_allclose(d.body('robot0_base').xmat.reshape(3,3)[:,0],[0,1,0],atol=1e-6)
assert d.cam('robot0_eye_in_hand').xpos[1]>-.84
for x in np.linspace(-.495,.495,31):
 for y in np.linspace(-.525,.725,41):
  idx=np.zeros(1,dtype=np.int32)
  dist=mj.mj_ray(m,d,np.array([x,y,1.02]),np.array([0.,0.,-1.]),None,1,m.body("probe").id,idx)
  assert abs(dist-.18)<1e-5 and m.geom(idx[0]).name=='task_worktop_top'
# Check the entire footprint including visual-only parts, excluding the robot and probe.
for i in range(m.ngeom):
 g=m.geom(i)
 if g.bodyid[0] not in (0,m.body('workcell').id) and m.body(g.bodyid[0]).name not in ('stain','wax','varnish','oil','red','brush','driver','rule'):continue
 rot=d.geom(i).xmat.reshape(3,3)
 center=d.geom(i).xpos+rot@m.geom_aabb[i][:3]
 extent=np.abs(rot)@m.geom_aabb[i][3:]
 lo=center-extent;hi=center+extent
 assert not (lo[0]<.5 and hi[0]>-.5 and lo[1]<.73 and hi[1]>-.53 and hi[2]>.84001 and lo[2]<1.6),g.name
mj.mj_step(m,d,nstep=1000);z=float(d.body('probe').xpos[2]);assert abs(z-.865)<.002 and not any(d.warning.number) and np.isfinite(d.qpos).all()
report=dict(mujoco=mj.__version__,steps=1000,probe_z=z,expected_z=.865,warnings=0,initial_contacts=0,relative_camera_and_table_transforms_preserved=True,world_forward="+Y",clear_surface_rays=1271)
print(report);(p/'validation.json').write_text(json.dumps(report,indent=2))
