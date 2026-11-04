"""Four repair kits with six distinct rigid parts and friction-only Panda grasps.

Synthetic parametric assets, explicit public BOMs. No object welds, no scripted
object pose/velocity writes after reset. Contact clearance is audited each 1 ms.
"""
from pathlib import Path
from xml.etree import ElementTree as ET
import math
import json
import os
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from robosuite.models.robots.manipulators.panda_robot import Panda
from robosuite.models.grippers.panda_gripper import PandaGripper
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask
from benchmark.tasks.repair_kit_allocation import COLORS, SHAPES, BOMS, INVENTORY, solve, evaluate_allocations

ROOT = Path(__file__).resolve().parents[2]
WORK = Path(os.environ.get('REPAIR_KIT_WORK', ROOT / 'outputs/repair_kit_diagnostic_20261013'))
TABLE = .8
TOP = np.diag([-1., 1., -1.])
HOMES = [np.array([0., -.40, 1.22]), np.array([0., .40, 1.22])]
STATIONS = [np.array([.18, -.285, TABLE]), np.array([.18, .285, TABLE])]
GOALS = [np.array([.50, -.19, TABLE]), np.array([.50, -.445, TABLE]),
         np.array([.50, .19, TABLE]), np.array([.50, .445, TABLE])]


def fmt(v):
    return ' '.join(f'{x:.9g}' for x in np.asarray(v).ravel())


def geom(body, name, pos, size, rgba, kind='box', **kw):
    return ET.SubElement(body, 'geom', name=name, type=kind, pos=fmt(pos), size=fmt(size),
                         rgba=fmt(rgba), friction='1.5 .012 .001', condim='4',
                         solref='.003 1', solimp='.99 .999 .0001', margin='.0003',
                         density='450', group='1', **kw)


def camera(world, name, position, target, fovy):
    p=np.asarray(position,float); z=p-np.asarray(target);z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    ET.SubElement(world,'camera',name=name,pos=fmt(p),xyaxes=fmt(np.r_[x,y]),fovy=str(fovy))


def build_scene(initial_offsets=None):
    robots=[]
    for arm,(y,yaw) in enumerate(((-.65,np.pi/2),(.65,-np.pi/2))):
        r=Panda(idn=arm);r.add_gripper(PandaGripper(idn=f'{arm}_right'))
        r.set_base_xpos((0,y,TABLE));r.set_base_ori((0,0,yaw));robots.append(r)
    task=ManipulationTask(mujoco_arena=TableArena(table_full_size=(1.50,1.36,.05),table_offset=(0,0,TABLE)),
                          mujoco_robots=robots,mujoco_objects=[])
    root=task.root;world=task.worldbody
    root.find('compiler').set('inertiagrouprange','0 1')
    for g in world.iter('geom'):
        if g.get('name')=='table_visual':
            g.attrib.pop('material',None);g.set('rgba','.58 .65 .68 1')
        if g.get('group','0')=='0':
            g.set('margin','0' if g.get('name','').startswith('robot') else '.0003');g.set('solref','.003 1');g.set('solimp','.99 .999 .0001')
        if 'finger' in g.get('name','') and 'collision' in g.get('name',''):
            g.set('friction','2 .015 .001');g.set('condim','4')
    for site in world.iter('site'):site.set('rgba','0 0 0 0')
    for body in world.iter('body'):
        if body.get('name','').startswith(('robot','gripper')):body.set('gravcomp','1')
    for ac in task.actuator:
        if ac.tag=='motor':
            limit=ac.get('ctrlrange','-80 80');ac.tag='position';ac.attrib.pop('ctrlrange',None)
            ac.set('ctrllimited','false');ac.set('kp','600');ac.set('kv','55')
            ac.set('forcelimited','true');ac.set('forcerange',limit)
        elif 'gripper_finger' in ac.get('name',''):
            ac.set('forcerange','-35 35');ac.set('kp','2500')
    opt=root.find('option');opt.set('timestep','.001');opt.set('solver','Newton');opt.set('iterations','80')
    opt.set('tolerance','1e-9');opt.set('jacobian','sparse')
    size=root.find('size')
    if size is None:size=ET.SubElement(root,'size')
    size.attrib.clear();size.set('memory','512M')
    visual=root.find('visual')
    if visual is None:visual=ET.SubElement(root,'visual')
    gl=visual.find('global')
    if gl is None:gl=ET.SubElement(visual,'global')
    gl.set('offwidth','1920');gl.set('offheight','1080')
    quality=visual.find('quality')
    if quality is None:quality=ET.SubElement(visual,'quality')
    quality.set('offsamples','4');quality.set('shadowsize','2048')
    # Markings are paint only; sufficient table area is available.
    for i,p in enumerate(GOALS):
        for s in (-1,1):
            geom(world,f'goal{i}_x{s}',p+[s*.137,0,.00025],[.001,.098,.0002],[.18,.46,.49,1],contype='0',conaffinity='0')
            geom(world,f'goal{i}_y{s}',p+[0,s*.098,.00025],[.137,.001,.0002],[.18,.46,.49,1],contype='0',conaffinity='0')
    objects={};grasps={};initial={};sku_by_id={}
    def free(name,p):
        b=ET.SubElement(world,'body',name=name,pos=fmt(p));ET.SubElement(b,'freejoint',name=name+'_joint')
        objects[name]=b;initial[name]=list(p);return b
    def metal(b,n,p,s):return geom(b,n,p,s,[.24,.29,.33,1])
    asset_root=ROOT/'assets/derived/repair_kit_cad'
    manifest=json.loads((asset_root/'manifest.json').read_text())
    mesh_assets={}
    for kind,spec in manifest['objects'].items():
        for j,v in enumerate(spec['visuals']):
            key=f'cad_{kind}_visual{j}';ET.SubElement(task.asset,'mesh',name=key,file=str(asset_root/v['file']))
        for j,path in enumerate(spec['collisions']):
            key=f'cad_{kind}_collision{j}';ET.SubElement(task.asset,'mesh',name=key,file=str(asset_root/path))
    def cad(name,kind,p,side=-1):
        body=free(name,p);spec=manifest['objects'][kind]
        quat='0 0 0 1' if kind=='box' and side==1 else '1 0 0 0'
        color=COLORS.get(kind,(.26,.35,.43,1) if kind=='box' else (.53,.62,.69,1))
        for j,v in enumerate(spec['visuals']):
            ET.SubElement(body,'geom',name=name+f'_visual{j}',type='mesh',mesh=f'cad_{kind}_visual{j}',
                          quat=quat,rgba=fmt((.32,.36,.40,1) if v['metal'] else color),group='1',
                          contype='0',conaffinity='0',mass='0')
        for j,path in enumerate(spec['collisions']):
            ET.SubElement(body,'geom',name=name+f'_cell{j}',type='mesh',mesh=f'cad_{kind}_collision{j}',
                          quat=quat,group='0',mass=str(spec['mass']/len(spec['collisions'])),
                          friction='1.5 .012 .001',condim='4',solref='.003 1',solimp='.99 .999 .0001',margin='.0003')
        grasps[name]=np.array(spec['grasp'])
        if kind=='box' and side==1:grasps[name][:2]*=-1
    for k,sku in enumerate('ABCDEF'):
        for copy in (0,1):
            name=f'{sku}{copy}'
            source=([(.34,.24)[copy],(.14,.12)[copy],TABLE+.0025]
                    if sku=='F' else [-.30+k*.12,(-.06,.06)[copy],TABLE+.0025])
            if initial_offsets and name in initial_offsets:
                source=np.asarray(source)+np.asarray(initial_offsets[name])
            cad(name,sku,source);sku_by_id[name]=sku
    for i in range(4):
        side=-1 if i<2 else 1;j=i%2
        cad(f'box{i}','box',[-.52,side*(.19+.255*j),TABLE+.0025],side)
        # Keep the rear right lid in front of the base so the folded wrist
        # clears link 1 throughout the vertical approach.
        cad(f'lid{i}','lid',[(-.245,.53)[j],.30 if i==2 else side*.49,TABLE+.0085])
    camera(world,'overview',[.88,-1.42,2.48],[0,0,.84],43)
    camera(world,'detail',[.30,-.75,1.50],[0,-.25,.83],38)
    camera(world,'catalog',[0,-.18,1.10],[0,0,.82],40)
    ET.SubElement(world,'light',name='key',pos='.1 -.5 2.7',dir='0 .1 -1',diffuse='.50 .50 .50',castshadow='true')
    ET.SubElement(world,'light',name='fill',pos='-.8 .6 2.1',dir='.3 -.1 -1',diffuse='.20 .20 .20',castshadow='false')
    return ET.tostring(root,encoding='unicode'),robots,list(objects),grasps,initial,sku_by_id


class RepairKit:
    def __init__(self):
        condition_path=WORK/'task_condition.json'
        self.task_condition=None
        if condition_path.exists():
            from benchmark.tasks.repair_kit_conditions import validate_condition
            self.task_condition=validate_condition(json.loads(condition_path.read_text()))
        self.boms=self.task_condition['boms'] if self.task_condition else BOMS
        self.inventory=self.task_condition['initial_inventory'] if self.task_condition else INVENTORY
        self.language_instruction=self.task_condition['language_instruction'] if self.task_condition else None
        offsets=self.task_condition['initial_object_offsets_m'] if self.task_condition else None
        if self.task_condition and self.task_condition.get('initial_layout_offsets_m'):
            offsets={k:list(v) for k,v in offsets.items()}
            for name,delta in self.task_condition['initial_layout_offsets_m'].items():
                offsets[name]=(np.asarray(offsets.get(name,[0,0,0]))+np.asarray(delta)).tolist()
        self.xml,robots,names,self.grasps,self.initial,self.sku_by_id=build_scene(offsets)
        self.m=mujoco.MjModel.from_xml_string(self.xml);self.d=mujoco.MjData(self.m);self.ikd=mujoco.MjData(self.m)
        self.objects={n:self.id('body',n) for n in names}
        self.object_q={n:self.m.jnt_qposadr[self.id('joint',n+'_joint')] for n in names}
        self.nominal_q=[r.init_qpos.copy() for r in robots]
        self.robot_q=[];self.robot_v=[];self.robot_act=[];self.grip_act=[];self.eef=[];self.fingers=[]
        for a,r in enumerate(robots):
            js=[self.id('joint',f'robot{a}_joint{i}') for i in range(1,8)]
            self.robot_q.append(self.m.jnt_qposadr[js]);self.robot_v.append(self.m.jnt_dofadr[js])
            self.robot_act.append([self.id('actuator',f'robot{a}_torq_j{i}') for i in range(1,8)])
            self.grip_act.append([self.id('actuator',f'gripper{a}_right_gripper_finger_joint{i}') for i in (1,2)])
            self.eef.append(self.id('site',f'gripper{a}_right_grip_site'))
            self.d.qpos[self.robot_q[a]]=r.init_qpos;self.d.ctrl[self.robot_act[a]]=r.init_qpos
            for i,v in ((1,.04),(2,-.04)):
                self.d.qpos[self.m.jnt_qposadr[self.id('joint',f'gripper{a}_right_finger_joint{i}')]]=v
            self.d.ctrl[self.grip_act[a]]=[.04,-.04]
            self.fingers.append([{self.id('geom',f'gripper{a}_right_finger{i}_{s}') for s in ('collision','pad_collision')} for i in (1,2)])
        self.objgeom={n:set(np.flatnonzero(self.m.geom_bodyid==bid)) for n,bid in self.objects.items()}
        self.ikd.qpos[:]=self.d.qpos
        for a in (0,1):
            for _ in range(12):self.ik(a,HOMES[a],TOP,iterations=30)
            self.d.qpos[self.robot_q[a]]=self.ikd.qpos[self.robot_q[a]]
            self.d.ctrl[self.robot_act[a]]=self.d.qpos[self.robot_q[a]]
        mujoco.mj_forward(self.m,self.d)
        self.min_distance=1.;self.worst=None;self.steps=0;self.penetrations=[];self.events=[];self.renderer=None
        self.per_pair={};self.substeps_checked=0;self.held=[None,None]
        self.audit()

    def id(self,kind,name):
        result=mujoco.mj_name2id(self.m,getattr(mujoco.mjtObj,'mjOBJ_'+kind.upper()),name)
        if result<0:raise KeyError((kind,name))
        return result
    def position(self,n):return self.d.xpos[self.objects[n]].copy()
    def rotation(self,n):return self.d.xmat[self.objects[n]].reshape(3,3).copy()
    def eef_position(self,a):return self.d.site_xpos[self.eef[a]].copy()
    def eef_rotation(self,a):return self.d.site_xmat[self.eef[a]].reshape(3,3).copy()
    def grasp(self,n,a=None):return self.position(n)+self.rotation(n)@self.grasps[n]
    def ik(self,a,p,r,iterations=15):
        qs=self.robot_q[a];vs=self.robot_v[a]
        for _ in range(iterations):
            mujoco.mj_kinematics(self.m,self.ikd);mujoco.mj_comPos(self.m,self.ikd)
            err=np.r_[p-self.ikd.site_xpos[self.eef[a]],.20*Rotation.from_matrix(r@self.ikd.site_xmat[self.eef[a]].reshape(3,3).T).as_rotvec()]
            if np.linalg.norm(err)<.00015:break
            jp=np.zeros((3,self.m.nv));jr=np.zeros_like(jp)
            mujoco.mj_jacSite(self.m,self.ikd,jp,jr,self.eef[a]);J=np.vstack([jp[:,vs],.20*jr[:,vs]])
            inv=J.T@np.linalg.solve(J@J.T+np.eye(6)*.00005,np.eye(6))
            bias=.008*(self.nominal_q[a]-self.ikd.qpos[qs]);bias[5]+=.04*max(0.,1.8-self.ikd.qpos[qs][5])
            self.ikd.qpos[qs]+=np.clip(inv@err+(np.eye(7)-inv@J)@bias,-.09,.09)
            js=[self.id('joint',f'robot{a}_joint{k}') for k in range(1,8)]
            self.ikd.qpos[qs]=np.clip(self.ikd.qpos[qs],self.m.jnt_range[js,0]+.012,self.m.jnt_range[js,1]-.012)
    def servo(self,positions,rotations,grips):
        self.ikd.qpos[:]=self.d.qpos
        for a in (0,1):
            self.ik(a,positions[a],rotations[a])
            self.d.ctrl[self.robot_act[a]]=self.ikd.qpos[self.robot_q[a]]
            g=float(self.d.ctrl[self.grip_act[a][0]])
            if isinstance(grips[a],(int,float,np.floating)):
                opening=g+np.clip(float(grips[a])-g,-.0025,.0025)
            else:
                opening=min(.04,g+.0025) if grips[a] is None else max(.001,g-.0015)
            self.d.ctrl[self.grip_act[a]]=[opening,-opening]
        self.step_control(self.d.ctrl.copy())
        return self.d.ctrl.copy()
    def step_control(self,control):
        self.d.ctrl[:]=control
        for _ in range(50):
            mujoco.mj_step(self.m,self.d);self.audit()
        self.steps+=1
    def bilateral(self,a,n):
        pairs=self.d.contact.geom[:self.d.ncon]
        return all(any((x in f and y in self.objgeom[n]) or (y in f and x in self.objgeom[n]) for x,y in pairs) for f in self.fingers[a])
    def audit(self):
        self.substeps_checked+=1
        if not np.isfinite(self.d.qpos).all() or not np.isfinite(self.d.qvel).all():raise RuntimeError('Nonfinite physics')
        if self.d.ncon:
            distances=self.d.contact.dist[:self.d.ncon];j=int(np.argmin(distances));dist=float(distances[j]);c=self.d.contact[j]
            if dist<self.min_distance:
                self.min_distance=dist;self.worst=dict(time=float(self.d.time),distance_m=dist,pair=[self.m.geom(g).name for g in (c.geom1,c.geom2)])
            if dist<-.000001:
                item=dict(time=float(self.d.time),distance_m=dist,pair=[self.m.geom(g).name for g in (c.geom1,c.geom2)])
                self.penetrations.append(item)
                raise RuntimeError('Surface intersection: '+str(item))
    def touching(self,n,other):
        ids=self.objgeom[n];otherids=self.objgeom[other] if other in self.objects else {self.id('geom',other)}
        return any((a in ids and b in otherids) or (b in ids and a in otherids) for a,b in self.d.contact.geom[:self.d.ncon])
    def contents(self,i):
        b=f'box{i}';p=self.position(b);r=self.rotation(b)
        return [n for n in self.sku_by_id if abs((r.T@(self.position(n)-p))[0])<.119 and abs((r.T@(self.position(n)-p))[1])<.078 and .002<(r.T@(self.position(n)-p))[2]<.040 and self.touching(n,b)]
    def report(self):
        contents=[self.contents(i) for i in range(4)];allocation=evaluate_allocations(contents,self.sku_by_id,self.boms)
        orders=[]
        for i in range(4):
            b=f'box{i}';l=f'lid{i}';lp=self.rotation(b).T@(self.position(l)-self.position(b))
            delivered=np.linalg.norm(self.position(b)-GOALS[i]-[0,0,.0012])<.009
            closed=self.touching(l,b) and np.linalg.norm(lp[:2])<.003 and abs(lp[2]-.0596)<.0015
            upright=self.rotation(b)[2,2]>.995 and self.rotation(l)[2,2]>.995
            orders.append(dict(order=i+1,contents=contents[i],recipe_valid=allocation['orders'][i],delivered=bool(delivered),closed=bool(closed),upright=bool(upright),lid_offset=lp.tolist(),box_position=self.position(b).tolist()))
        return dict(orders=orders,allocation=allocation,task_success=allocation['task_success'] and all(o['delivered'] and o['closed'] and o['upright'] for o in orders),
                    collision=dict(pass_=not self.penetrations,min_contact_distance_m=self.min_distance,worst=self.worst,substeps_checked=self.substeps_checked,penetrations=self.penetrations),
                    time=float(self.d.time),asset_mode='synthetic_cad_mesh_workpieces_v2',no_grasp_welds=self.m.neq==0,
                    warning_counts=self.d.warning.number.tolist())
    def frame(self,width=1440,height=1080,camera_name='overview'):
        if self.renderer is None:self.renderer=mujoco.Renderer(self.m,height=height,width=width)
        option=mujoco.MjvOption();option.sitegroup[:]=0;option.geomgroup[0]=0
        self.renderer.update_scene(self.d,camera=camera_name,scene_option=option)
        return self.renderer.render().copy()
    def close(self):
        if self.renderer:self.renderer.close()
