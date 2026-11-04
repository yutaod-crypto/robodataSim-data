"""Physical joint-servo Panda pair and a finite, non-teleported granular stock.

Uses robosuite assets, with a small separate IK model to avoid constructing a
dense inertia matrix for tens of thousands of free particle coordinates.
"""
from pathlib import Path
from xml.etree import ElementTree as E
from copy import deepcopy
import hashlib
import json
import time
import os
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from robosuite.models.robots.manipulators.panda_robot import Panda
from robosuite.models.grippers.panda_gripper import PandaGripper
from robosuite.models.arenas import TableArena
from robosuite.models.objects import MujocoXMLObject
from robosuite.models.tasks import ManipulationTask

ROOT=Path(__file__).resolve().parents[2]
ACCEPTANCE=os.environ.get('PLANT_ACCEPTANCE')=='1'
ASSETS=ROOT/('assets/derived/plant_transplant_acceptance' if ACCEPTANCE else 'assets/derived/plant_transplant')
WORK=Path(os.environ.get('PLANT_WORK',str(ROOT/'outputs/plant_transplant_diagnostic')))
ROOT_HEIGHT=.025 if ACCEPTANCE else .045
WATER_HOME=np.array([.40,.34,.800])
WATER_SPOUT=np.array([.125,0,.105])
RADII=np.array([.046,.0535,.066])
POT_X=np.array([-.23,0.,.23])
TABLE=.8
SOIL_RADIUS=.003
STOCK_CENTER=np.array([-.10,.24,.805])
CUP_HOME=np.array([.41,.12,.800])
PLANNING_BASE=(250,400,600) if ACCEPTANCE else (450,650,900)
PLANNING_LIMITS=dict(soil_p10_min=.045,soil_median_min=.055,soil_median_max=.085,
    soil_p95_max=.095,root_xy_max=.020,root_bottom_min=.003,root_bottom_max=.045,
    plant_tilt_max_deg=20.,pot_tilt_max_deg=12.,pot_displacement_max=.045,
    root_excursion_max=.008,contact_penetration_max=.003,grasp_capture_distance=.018)

if ACCEPTANCE:
    PLANNING_LIMITS.update(soil_p10_min=.025,soil_median_min=.033,soil_median_max=.053,
        soil_p95_max=.065,root_bottom_min=.002,root_bottom_max=.028,
        plant_tilt_max_deg=12.,pot_tilt_max_deg=1.,pot_displacement_max=.002)


def fmt(v): return ' '.join(f'{x:.9g}' for x in np.asarray(v).ravel())


def camera(root,name,pos,target,fovy):
    pos=np.array(pos,float);z=pos-np.array(target,float);z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    E.SubElement(root,'camera',name=name,pos=fmt(pos),xyaxes=fmt(np.r_[x,y]),fovy=str(fovy))


def make_xml(particles=8500,backend='pbd',tool='scoop',review_revision=False):
    robots=[]
    for i,yaw in enumerate((np.pi/2,-np.pi/2)):
        robot=Panda(idn=i);robot.add_gripper(PandaGripper(idn=f'{i}_right'))
        if i==0:
            extension=.10
            # Task-local 100 mm slender fingertip adapters leave a corridor
            # between the supported root and the palm for the backfill scoop.
            for body in robot.worldbody.iter('body'):
                if body.get('name','').endswith('_eef'):
                    p=np.fromstring(body.get('pos','0 0 0'),sep=' ');p[2]+=extension;body.set('pos',fmt(p))
                for g in list(body.findall('geom')):
                    if g.get('name','').endswith('pad_collision'):
                        p=np.fromstring(g.get('pos','0 0 0'),sep=' ');p[2]+=extension;g.set('pos',fmt(p))
                        E.SubElement(body,'geom',name=g.get('name').replace('pad_collision','extension'),
                                     type='box',pos=fmt([p[0],p[1],p[2]-extension/2]),size=fmt([.006,.004,extension/2+.003]),
                                     rgba='.36 .39 .40 1',group='1',mass='0',friction='1.3 .007 .0001')
        robot.set_base_xpos((0,-.68,TABLE) if i==0 else (.25,.63,.75))
        robot.set_base_ori((0,0,yaw));robots.append(robot)
    arena=TableArena(table_full_size=(1.04,1.02,.05),table_offset=(0,0,TABLE),
                     table_friction=(.8,.005,.0001))
    for g in arena.worldbody.iter('geom'):
        if g.get('name')=='table_visual':
            g.attrib.pop('material',None);g.set('rgba','.64 .65 .59 1')
    names=[f'pot_{i}' for i in range(3)]+[f'plant_{i}' for i in range(3)]+[tool]+(['watering_can'] if ACCEPTANCE and not review_revision else [])
    objects={n:MujocoXMLObject(str(ASSETS/(n+'.xml')),name=n,joints='default',
                              obj_type='all',duplicate_collision_geoms=False) for n in names}
    task=ManipulationTask(mujoco_arena=arena,mujoco_robots=robots,mujoco_objects=list(objects.values()))
    root=task.root;world=task.worldbody
    for x,y,z in ((0,-.68,.40),(.25,.63,.375)):
        E.SubElement(world,'geom',type='cylinder',pos=fmt([x,y,z]),size=fmt([.095,z]),
                     rgba='.23 .25 .25 1',group='1')
    opt=root.find('option');opt.set('timestep','.001');opt.set('solver','Newton')
    opt.set('iterations','60');opt.set('jacobian','sparse');opt.set('tolerance','1e-8')
    # libccd avoids spurious deep contacts observed with native CCD when a
    # released root settles inside the thin convex pot-wall wedges.
    flag=opt.find('flag')
    if flag is None:flag=E.SubElement(opt,'flag')
    flag.set('nativeccd','disable')
    size=root.find('size')
    if size is None:size=E.SubElement(root,'size')
    size.attrib.clear();size.set('memory','1500M')
    visual=root.find('visual')
    if visual is None:visual=E.SubElement(root,'visual')
    gl=visual.find('global')
    if gl is None:gl=E.SubElement(visual,'global')
    gl.set('offwidth','1600');gl.set('offheight','1200')
    for body in world.iter('body'):
        if body.get('name','').startswith(('robot','gripper')):body.set('gravcomp','1')
    for site in world.iter('site'):site.set('rgba','0 0 0 0')
    if tool=='soil_cup':
        # Planning robot preset: generous wrist/elbow travel avoids making
        # hardware-specific joint limits the dominant task difficulty.
        for joint in world.iter('joint'):
            name=joint.get('name','')
            if name.startswith('robot'):
                if name.endswith('_joint4'):joint.set('range','-3.6 -.01')
                if name.endswith('_joint6'):joint.set('range','-.1 4.4')
                if name.endswith('_joint7'):joint.set('range','-3.6 3.6')

    # Position servos retain native Panda torque limits and physical contacts.
    for ac in task.actuator:
        if ac.tag=='motor':
            force=ac.get('ctrlrange','-80 80')
            if tool=='soil_cup':force=fmt(np.fromstring(force,sep=' ')*2.)
            ac.tag='position'
            ac.attrib.pop('ctrlrange',None);ac.set('ctrllimited','false')
            ac.set('kp','450');ac.set('kv','45')
            ac.set('forcelimited','true');ac.set('forcerange',force)
        elif 'gripper_finger' in ac.get('name',''):
            ac.set('forcerange','-8 8')
    for g in world.iter('geom'):
        if 'finger' in g.get('name','') and 'collision' in g.get('name',''):
            g.set('friction','1.5 .007 .00015');g.set('solref','.006 1')
    # A shallow, finite stock tray. Geometric walls, no hidden replenishment.
    tray=E.SubElement(world,'body',name='soil_tray',pos=fmt(STOCK_CENTER))
    for n,p,s in [('base',(0,0,0),(.158,.116,.005)),
                  ('left',(-.158,0,.025),(.003,.119,.030)),
                  ('right',(.158,0,.025),(.003,.119,.030)),
                  ('front',(0,-.116,.025),(.158,.003,.030)),
                  ('back',(0,.116,.025),(.158,.003,.030))]:
        if tool=='scoop':
            E.SubElement(tray,'geom',name='tray_'+n,type='box',pos=fmt(p),size=fmt(s),
                         rgba='.26 .34 .31 1',friction='.65 .005 .0001',group='1')
    if tool=='soil_cup':
        E.SubElement(world,'geom',name='cup_parking_mark',type='cylinder',pos=fmt(CUP_HOME+[0,0,.0006]),
                     size='.083 .0005',rgba='.35 .43 .34 1',contype='0',conaffinity='0',group='1')
    for i in range(3):
        E.SubElement(world,'geom',name=f'finish_{i}',type='cylinder',pos=fmt([POT_X[i],-.30,.8006]),
                     size=fmt([RADII[i]+.011,.0005]),rgba='.35 .43 .34 1',
                     contype='0',conaffinity='0',group='1')
    for n,obj in objects.items():
        arm=1 if n in (tool,'watering_can') else 0
        E.SubElement(task.equality,'weld',name='support_'+n,body1=f'robot{arm}_right_hand',
                     body2=obj.root_body,active='false',solref='.012 1')
    if ACCEPTANCE:
        for i,r in enumerate(RADII):
            # Visible bench-mounted locating collar. The fixed joint represents
            # its clamping action; plant roots remain free after hand release.
            for j in range(24):
                a=2*np.pi*j/24
                E.SubElement(world,'geom',name=f'fixture_{i}_{j}',type='box',
                    pos=fmt([POT_X[i]+(r+.006)*np.cos(a),-.025+(r+.006)*np.sin(a),.807]),
                    size=fmt([.0035,(r+.007)*np.tan(np.pi/24),.007]),
                    quat=fmt([np.cos(a/2),0,0,np.sin(a/2)]),rgba='.18 .29 .25 1',
                    contype='0',conaffinity='0',group='1')
            E.SubElement(task.equality,'weld',name=f'bench_clamp_{i}',body1='world',
                body2=objects[f'pot_{i}'].root_body,
                relpose=fmt([POT_X[i],-.025,.804,1,0,0,0]),solref='.004 1')
        camera(world,'soil_top',[.02,-.10,1.60],[0,-.025,.82],44)
    camera(world,'overview',[1.02,-1.10,1.72],[0,0,.91],47)
    camera(world,'detail',[.45,-.56,1.23],[0,-.015,.88],43)
    camera(world,'top',[.01,.0,1.8],[0,0,.8],49)
    # Key and fill lights make material details visible without very dark backs.
    E.SubElement(world,'light',name='nursery_key',pos='.2 -.4 2.1',dir='0 .1 -1',
                 diffuse='.65 .65 .62',specular='.12 .12 .12',castshadow='true')
    E.SubElement(world,'light',name='nursery_fill',pos='-.8 .1 1.7',dir='.4 0 -1',
                 diffuse='.35 .35 .33',castshadow='false')
    ik_xml=E.tostring(root,encoding='unicode')
    for i in range(8):
        E.SubElement(task.asset,'mesh',name=f'soil_mesh_{i}',file=str(ASSETS/'meshes'/f'soil_{i}.obj'),scale='.003 .003 .003')
    E.SubElement(task.asset,'texture',name='soil_texture',type='2d',file=str(ASSETS/'textures/soil.png'))
    E.SubElement(task.asset,'material',name='soil_material',texture='soil_texture',texrepeat='1 1',
                 specular='0',shininess='0')
    for i in range(particles):
        x=(i%46)*.00625-.140625+STOCK_CENTER[0]
        y=((i//46)%34)*.00625-.103125+.24
        z=.814+(i//(46*34))*.0063
        if backend=='mujoco':
            b=E.SubElement(world,'body',name=f'grain_{i}',pos=fmt((x,y,z)))
            E.SubElement(b,'freejoint',name=f'grain_joint_{i}')
            E.SubElement(b,'geom',name=f'grain_col_{i}',type='sphere',size='.003',mass='.0000875',
                         friction='.65 .003 .00008',condim='6',solref='.006 1',solimp='.95 .995 .001',
                         rgba='0 0 0 0',group='0')
        else:b=world
        E.SubElement(b,'geom',name=f'grain_vis_{i}',type='mesh',mesh=f'soil_mesh_{i%8}',mass='0',
                     pos=fmt((x,y,z)) if backend=='pbd' else '0 0 0',
                     material='soil_material',contype='0',conaffinity='0',group='1')
    xml=E.tostring(root,encoding='unicode')
    return xml,ik_xml,robots,objects


class PlantTransplant:
    def __init__(self,particles=8500,render=False,backend='pbd',tool='scoop',review_revision=False):
        if tool not in ('scoop','soil_cup'):raise ValueError('Unknown soil tool')
        if review_revision and not (ACCEPTANCE and tool=='soil_cup'):
            raise ValueError('The approved dry revision requires the acceptance soil-cup task')
        self.review_revision=review_revision
        WORK.mkdir(parents=True,exist_ok=True)
        start=time.perf_counter();xml,ik_xml,robots,objs=make_xml(particles,backend,tool,review_revision)
        self.tool_name=tool
        self.soil_support_active=[False]*3
        self.water_ml=np.zeros(3);self.water_stock_ml=180.;self.water_spilled_ml=0.;self.water_flow=False
        self.water_events=[]
        self.backend=backend
        self.physics_sha256=hashlib.sha256(b''.join(
            (Path(__file__).parent/name).read_bytes() for name in
            ('plant_transplant.py','plant_granular.py','plant_granular.cpp'))).hexdigest()
        self.xml=xml;self.asset_mode='synthetic_parametric_nursery_v1';self.particles=particles
        key=hashlib.sha256(xml.encode()+(ASSETS/'provenance.json').read_bytes()).hexdigest()[:14];cache=WORK/(key+'.mjb')
        if cache.exists():self.m=mujoco.MjModel.from_binary_path(str(cache))
        else:
            self.m=mujoco.MjModel.from_xml_string(xml);mujoco.mj_saveModel(self.m,str(cache))
        # Native sleeping is unnecessary for the small articulated scene;
        # keeping it awake also simplifies runtime grasp-constraint changes.
        if backend=='mujoco':self.m.opt.enableflags |= int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        else:self.m.opt.enableflags &= ~int(mujoco.mjtEnableBit.mjENBL_SLEEP)
        self.m.opt.solver=mujoco.mjtSolver.mjSOL_NEWTON
        self.m.opt.iterations=60
        self.d=mujoco.MjData(self.m)
        self.ikm=mujoco.MjModel.from_xml_string(ik_xml);self.ikd=mujoco.MjData(self.ikm)
        self.nobjq=self.ikm.nq
        self.objects={n:self.id('body',obj.root_body) for n,obj in objs.items()}
        self.object_q={n:self.m.jnt_qposadr[self.id('joint',obj.joints[0])] for n,obj in objs.items()}
        self.object_sites={n:self.id('site',n+'_grasp') for n in objs}
        self.eq={n:self.id('equality','support_'+n) for n in objs}
        self.robot_q=[];self.robot_v=[];self.robot_act=[];self.grip_act=[];self.eef=[];self.hand=[]
        for arm,robot in enumerate(robots):
            js=[self.id('joint',f'robot{arm}_joint{i}') for i in range(1,8)]
            self.robot_q.append(self.m.jnt_qposadr[js]);self.robot_v.append(self.m.jnt_dofadr[js])
            self.robot_act.append([self.id('actuator',f'robot{arm}_torq_j{i}') for i in range(1,8)])
            self.grip_act.append([self.id('actuator',f'gripper{arm}_right_gripper_finger_joint{i}') for i in (1,2)])
            self.eef.append(self.id('site',f'gripper{arm}_right_grip_site'))
            self.hand.append(self.id('body',f'robot{arm}_right_hand'))
            self.d.qpos[self.robot_q[arm]]=robot.init_qpos
            self.d.ctrl[self.robot_act[arm]]=robot.init_qpos
            for i,value in ((1,.04),(2,-.04)):
                j=self.id('joint',f'gripper{arm}_right_finger_joint{i}')
                self.d.qpos[self.m.jnt_qposadr[j]]=value
            self.d.ctrl[self.grip_act[arm]]=[.04,-.04]
        if review_revision:
            # Robot joints only: the approved demo_1 state 48 (after INITIAL_CLEAR).
            # Objects, inventory, velocities and clock retain their reset values.
            clear_q=[[.20517923177073483,-.38785421895799815,.18894724562370868,-2.2475255328368613,.07424346065768214,1.865359217968636,1.1441050985755277],
                     [1.1912149060815749,-1.196076585722272,-.8721271282876796,-2.4127055626807743,-.8036502369796111,1.441931008409851,-1.7131417853840853]]
            for arm in (0,1):
                self.d.qpos[self.robot_q[arm]]=clear_q[arm]
                self.d.ctrl[self.robot_act[arm]]=clear_q[arm]
        for i in range(3):
            self.set_initial(f'pot_{i}',[POT_X[i],-.025,.804])
            self.set_initial(f'plant_{i}',[POT_X[i],-.18 if tool=='soil_cup' else -.28,.802])
        if 'watering_can' in self.objects:self.set_initial('watering_can',WATER_HOME)
        if tool=='soil_cup':
            self.set_initial(tool,CUP_HOME)
        else:self.set_initial(tool,[.325,.22,.804])
        if backend=='mujoco':
            self.grain_ids=np.array([self.id('body',f'grain_{i}') for i in range(particles)],dtype=int)
            self.grain_q=np.array([self.m.jnt_qposadr[self.id('joint',f'grain_joint_{i}')] for i in range(particles)],dtype=int)
            self.grain_gids=set(self.id('geom',f'grain_col_{i}') for i in range(particles))
        else:
            from benchmark.environments.plant_granular import Granular
            self.granular=Granular(particles)
            if tool=='soil_cup':
                points=[]
                for layer in range(40):
                    for row,y in enumerate(np.arange(-.064,.065,.0063*np.sqrt(3)/2)):
                        for x in np.arange(-.064,.066,.0063)+(row%2)*.00315:
                            if x*x+y*y<.065**2:points.append([x,y,(.044 if ACCEPTANCE else .008)+layer*.0063])
                    if len(points)>=particles:break
                local=np.asarray(points[:particles],dtype=float).reshape(-1,3)
                if len(local) and local[:,2].max()>.154:raise ValueError('Inventory exceeds cup capacity')
                self.granular.p[:]=local+CUP_HOME
            self.grain_visual=np.array([self.id('geom',f'grain_vis_{i}') for i in range(particles)],dtype=int)
            self.granular_clock=0
        self.finger_sets=[]
        for a in (0,1):
            self.finger_sets.append([set(self.id('geom',f'gripper{a}_right_finger{i}_{s}')
                                    for s in ('collision','pad_collision')) for i in (1,2)])
        self.object_geom={n:set(np.flatnonzero(self.m.geom_bodyid==bid)) for n,bid in self.objects.items()}
        for i in range(3):self.object_geom[f'plant_{i}']={self.id('geom',f'plant_{i}_grip')}
        self.events=[];self.support_age={n:0. for n in objs};self.grip_request=[None,None]
        self.support_observation={n:dict(active_steps=0,bilateral_steps=0) for n in objs}
        self.contact_audit={}
        self.geom_labels=[self.m.geom(i).name for i in range(self.m.ngeom)]
        self.failures=[];self.peak_contacts=0;self.renderer=None
        mujoco.mj_forward(self.m,self.d)
        if review_revision:
            self._audit_contacts()
            self.initial_contact_audit=dict(self.contact_audit)
            if self.initial_contact_audit:raise RuntimeError(f'Invalid revised reset: {self.initial_contact_audit}')
        self.ikd.qpos[:]=self.d.qpos[:self.nobjq]
        mujoco.mj_forward(self.ikm,self.ikd)
        self.rest=[self.eef_position(a).copy() for a in (0,1)]
        if render:self.renderer=mujoco.Renderer(self.m,height=720,width=960,max_geom=40000)
        print('MODEL',particles,'grains',self.m.nq,'qpos; compiled in',round(time.perf_counter()-start,2),flush=True)

    def id(self,kind,name):
        x=mujoco.mj_name2id(self.m,getattr(mujoco.mjtObj,'mjOBJ_'+kind.upper()),name)
        if x<0:raise KeyError(name)
        return x

    def set_initial(self,n,p):
        q=self.object_q[n];self.d.qpos[q:q+7]=np.r_[p,[1,0,0,0]]

    def position(self,n):return self.d.xpos[self.objects[n]].copy()
    def rotation(self,n):return self.d.xmat[self.objects[n]].reshape(3,3).copy()
    def grasp(self,n):return self.d.site_xpos[self.object_sites[n]].copy()
    def eef_position(self,a):return self.d.site_xpos[self.eef[a]].copy()
    def eef_rotation(self,a):return self.d.site_xmat[self.eef[a]].reshape(3,3).copy()

    def _update_soil_support(self):
        if self.tool_name=='soil_cup':
            counts=self.pot_counts()
            for i,minimum in enumerate((650,950,1450) if ACCEPTANCE else (1000,1500,2300)):
                p=(self.position(f'plant_{i}')-self.position(f'pot_{i}'))@self.rotation(f'pot_{i}')
                self.soil_support_active[i]=bool(counts[i]>=minimum and np.linalg.norm(p[:2])<(RADII[i]-.010 if ACCEPTANCE else .028) and (-.005 if ACCEPTANCE else .003)<p[2]<(.070 if ACCEPTANCE else .055))

    def servo(self,positions,rotations,grips,dt=.05):
        self.ikd.qpos[:]=self.d.qpos[:self.nobjq]
        for a in (0,1):
            sid=self.eef[a];vs=self.robot_v[a];qs=self.robot_q[a]
            for _ in range(15):
                mujoco.mj_kinematics(self.ikm,self.ikd);mujoco.mj_comPos(self.ikm,self.ikd)
                ep=np.asarray(positions[a])-self.ikd.site_xpos[sid]
                er=Rotation.from_matrix(rotations[a]@self.ikd.site_xmat[sid].reshape(3,3).T).as_rotvec()
                err=np.r_[ep,er*.20]
                if np.linalg.norm(err)<.0002:break
                jp=np.zeros((3,self.ikm.nv));jr=np.zeros_like(jp)
                mujoco.mj_jacSite(self.ikm,self.ikd,jp,jr,sid)
                J=np.vstack([jp[:,vs],jr[:,vs]*.20])
                system=J@J.T+np.eye(6)*.00005
                inverse=J.T@np.linalg.solve(system,np.eye(6))
                dq=inverse@err
                if a==1 and self.tool_name=='soil_cup':
                    # Use the redundant joint to keep the cup wrist away
                    # from limits while preserving the end-effector task.
                    preferred=np.array([0.,-.35,0.,-1.65,0.,1.7,0.])
                    dq+=(np.eye(7)-inverse@J)@(.025*(preferred-self.ikd.qpos[qs]))
                self.ikd.qpos[qs]+=np.clip(dq,-.10,.10)
                for j,q in zip([self.id('joint',f'robot{a}_joint{k}') for k in range(1,8)],qs):
                    self.ikd.qpos[q]=np.clip(self.ikd.qpos[q],self.m.jnt_range[j,0]+.01,self.m.jnt_range[j,1]-.01)
            self.d.ctrl[self.robot_act[a]]=self.ikd.qpos[qs]
            previous=float(self.d.ctrl[self.grip_act[a][0]])
            # The long adapters must open inside the smallest pot without
            # striking its rim; 56 mm still clears the 44 mm root collar.
            aperture=.04
            if a==0:
                near_pot=any(np.linalg.norm((self.eef_position(a)-self.position(f'pot_{i}'))[:2])<RADII[i]
                             and self.eef_position(a)[2]<self.position(f'pot_{i}')[2]+.12 for i in range(3))
                if near_pot:aperture=.028
            opening=min(aperture,previous+.002) if grips[a] is None else max(.003,previous-.0015)
            self.d.ctrl[self.grip_act[a]]=[opening,-opening]
        return self.step_control(self.d.ctrl.copy(),grips,dt)

    def step_control(self,control,grips,dt=.05):
        """Replay actuator commands through the same rigid/granular dynamics."""
        self._update_soil_support()
        self.d.ctrl[:]=control
        self.grip_request=grips
        for _ in range(round(dt/self.m.opt.timestep)):
            self._support_contacts()
            if self.backend=='pbd':
                if self.granular_clock%2==0:self.granular.step(self,.002)
                self.granular_clock+=1
            mujoco.mj_step(self.m,self.d)
            self.peak_contacts=max(self.peak_contacts,self.d.ncon)
            if self.granular_clock%5==0:self._audit_contacts()
        if ACCEPTANCE:self._water_step(dt)
        if not np.isfinite(self.d.qpos).all():raise RuntimeError('Nonfinite physics state')
        return self.d.ctrl.copy()

    def _water_step(self,dt):
        self.water_flow=False
        if 'watering_can' not in self.eq:return
        if not self.d.eq_active[self.eq['watering_can']]:return
        r=self.rotation('watering_can')
        if r[2,0]>-.42 or self.water_stock_ml<=0:return
        outlet=self.position('watering_can')+r@WATER_SPOUT
        amount=min(self.water_stock_ml,12.*dt);self.water_stock_ml-=amount
        self.water_flow=True
        landed=False
        for i,radius in enumerate(RADII):
            local=(outlet-self.position(f'pot_{i}'))@self.rotation(f'pot_{i}')
            if np.linalg.norm(local[:2])<radius-.009 and .09<local[2]<.25:
                if not self.soil_support_active[i] or self.d.eq_active[self.eq[f'plant_{i}']]:
                    self.water_events.append(dict(time=float(self.d.time),pot=i,error='water_before_stable_transplant'))
                self.water_ml[i]+=amount;landed=True;break
        if not landed:self.water_spilled_ml+=amount

    def _audit_contacts(self):
        for c in self.d.contact:
            a,b=[self.geom_labels[g] for g in c.geom]
            robot_a=a.startswith(('robot','gripper'));robot_b=b.startswith(('robot','gripper'))
            unwanted=(robot_a and robot_b and a.split('_')[0][-1:]!=b.split('_')[0][-1:])
            if self.review_revision:
                support_a=a.startswith(('table_','fixture_','tray_'))
                support_b=b.startswith(('table_','fixture_','tray_'))
                unwanted=unwanted or (robot_a and support_b) or (robot_b and support_a)
            unwanted=unwanted or (robot_a and b.startswith('pot_')) or (robot_b and a.startswith('pot_'))
            left_a=a.startswith(('robot0_','gripper0_'));left_b=b.startswith(('robot0_','gripper0_'))
            tool_a=a.startswith(self.tool_name+'_');tool_b=b.startswith(self.tool_name+'_')
            unwanted=unwanted or (left_a and tool_b) or (left_b and tool_a)
            unwanted=unwanted or (a.startswith('plant_') and tool_b) or (b.startswith('plant_') and tool_a)
            if self.tool_name=='soil_cup':
                unwanted=unwanted or (a.startswith('pot_') and tool_b) or (b.startswith('pot_') and tool_a)
            tolerance=PLANNING_LIMITS['contact_penetration_max'] if self.tool_name=='soil_cup' else .001
            if unwanted and c.dist<-tolerance:
                key=' | '.join(sorted([a,b]));self.contact_audit[key]=min(float(c.dist),self.contact_audit.get(key,0.))

    def _support_contacts(self):
        # Planning grasps allow a nearby closing request; legacy grasps require bilateral contact.
        wanted={n:a for a,n in enumerate(self.grip_request) if n is not None}
        hits={n:[False,False] for n in wanted}
        if hits:
            contacts=self.d.contact.geom[:self.d.ncon]
            for n,a in wanted.items():
                for finger,ids in enumerate(self.finger_sets[a]):
                    hits[n][finger]=bool(np.any((np.isin(contacts[:,0],list(ids)) & np.isin(contacts[:,1],list(self.object_geom[n]))) |
                                              (np.isin(contacts[:,1],list(ids)) & np.isin(contacts[:,0],list(self.object_geom[n])))))
        for n,eq in self.eq.items():
            if self.d.eq_active[eq] and n in hits:
                self.support_observation[n]['active_steps']+=1
                self.support_observation[n]['bilateral_steps']+=int(all(hits[n]))
            if n not in wanted:
                if self.d.eq_active[eq]:self.events.append(dict(time=float(self.d.time),event='release',object=n))
                self.d.eq_active[eq]=0;self.support_age[n]=0;continue
            close_capture=(self.tool_name=='soil_cup' and
                           np.linalg.norm(self.eef_position(wanted[n])-self.grasp(n))<PLANNING_LIMITS['grasp_capture_distance'])
            if not (all(hits[n]) or close_capture):self.support_age[n]=0;continue
            self.support_age[n]+=self.m.opt.timestep
            if self.support_age[n]>=.12 and not self.d.eq_active[eq]:
                a=wanted[n];hp=self.d.xpos[self.hand[a]];hq=self.d.xquat[self.hand[a]]
                ip=np.zeros(3);iq=np.zeros(4);rp=np.zeros(3);rq=np.zeros(4)
                mujoco.mju_negPose(ip,iq,hp,hq)
                mujoco.mju_mulPose(rp,rq,ip,iq,self.d.xpos[self.objects[n]],self.d.xquat[self.objects[n]])
                self.m.eq_data[eq,3:6]=rp;self.m.eq_data[eq,6:10]=rq;self.d.eq_active[eq]=1
                event='contact_supported_grasp' if all(hits[n]) else 'proximity_supported_grasp'
                self.events.append(dict(time=float(self.d.time),event=event,object=n,arm=a,
                                        bilateral=all(hits[n]),planning_capture=close_capture))

    def pot_counts(self):
        p=self.particle_positions()
        out=[]
        for i in range(3):
            local=(p-self.position(f'pot_{i}'))@self.rotation(f'pot_{i}')
            out.append(int(((np.linalg.norm(local[:,:2],axis=1)<RADII[i]) & (local[:,2]>.0) & (local[:,2]<.12)).sum()))
        return out

    def scoop_count(self):
        return self.tool_count()

    def tool_count(self):
        local=(self.particle_positions()-self.position(self.tool_name))@self.rotation(self.tool_name)
        if self.tool_name=='soil_cup':
            body=(np.linalg.norm(local[:,:2],axis=1)<.075)&(local[:,2]>0)&(local[:,2]<.164)
            spout=(local[:,0]>.065)&(local[:,0]<.148)&(abs(local[:,1])<.031)&(local[:,2]>.106)&(local[:,2]<.169)
            return int((body|spout).sum())
        return int(((abs(local[:,0])<.048)&(abs(local[:,1])<.034)&(local[:,2]>.0)&(local[:,2]<.055)).sum())

    def particle_positions(self):
        return self.granular.p if self.backend=='pbd' else self.d.xpos[self.grain_ids]

    def frame(self,camera_name='overview'):
        if self.renderer is None:self.renderer=mujoco.Renderer(self.m,height=720,width=960,max_geom=40000)
        option=mujoco.MjvOption();option.geomgroup[:]=0;option.geomgroup[1]=1;option.sitegroup[:]=0
        if self.backend=='pbd':self.d.geom_xpos[self.grain_visual]=self.granular.p
        self.renderer.update_scene(self.d,camera=camera_name,scene_option=option)
        if ACCEPTANCE and self.water_flow:
            outlet=self.position('watering_can')+self.rotation('watering_can')@WATER_SPOUT
            scene=self.renderer.scene
            for j in range(14):
                drop=outlet+[.0015*np.sin(j*2.4),.0015*np.cos(j*2.4),-.007-((j*.009+self.d.time*.25)%.13)]
                geom=scene.geoms[scene.ngeom]
                mujoco.mjv_initGeom(geom,mujoco.mjtGeom.mjGEOM_SPHERE,np.array([.0028]*3),drop,np.eye(3).ravel(),np.array([.18,.58,.91,.85]))
                scene.ngeom+=1
        return self.renderer.render().copy()

    def close(self):
        if self.renderer is not None:self.renderer.close()
