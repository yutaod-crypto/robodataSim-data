"""Synthetic free-body display racks: eleven frames, three orders, two Pandas.

Grasp support is contact gated and only connects a hand to its held object.
The assembled frames, decks and merchandise remain independent rigid bodies.
"""
from pathlib import Path
from xml.etree import ElementTree as ET
import json
import numpy as np
import mujoco
from scipy.spatial.transform import Rotation
from robosuite.models.robots.manipulators.panda_robot import Panda
from robosuite.models.grippers.panda_gripper import PandaGripper
from robosuite.models.arenas import TableArena
from robosuite.models.tasks import ManipulationTask
from benchmark.environments.display_rack_artworks import ARTWORKS, add_artwork

ROOT = Path(__file__).resolve().parents[2]
WORK = ROOT / 'outputs/display_rack_artworks_diagnostic_20261013'
TABLE = .8
ASSEMBLY = np.array([0., -.09, TABLE])
GOALS = [np.array([-.36, .10, TABLE]), np.array([.36, .10, TABLE]), np.array([0., .26, TABLE])]
STOCK = np.array([.46, -.15, TABLE])
ORDER = (2, 0, 1)
STOCK_LEVEL = (1, 0, 2)
LAYERS = (2, 3, 6)
HEIGHTS = (.040, .065, .115)
COLORS = [(0.18, .57, .59, 1), (.87, .50, .23, 1), (.43, .40, .70, 1)]
TOP = np.diag([-1., 1., -1.])


def fmt(v):
    return ' '.join(f'{x:.8g}' for x in np.asarray(v).ravel())


def box(body, name, pos, size, color, **kw):
    return ET.SubElement(body, 'geom', name=name, type='box', pos=fmt(pos), size=fmt(size),
                         rgba=fmt(color), friction='1.0 .008 .0002', condim='4',
                         solref='.006 1', solimp='.95 .99 .001', density='500', group='1', **kw)


def camera(world, name, position, target, fovy):
    position=np.array(position);z=position-np.array(target);z/=np.linalg.norm(z)
    x=np.cross([0,0,1],z);x/=np.linalg.norm(x);y=np.cross(z,x)
    ET.SubElement(world,'camera',name=name,pos=fmt(position),xyaxes=fmt(np.r_[x,y]),fovy=str(fovy))


def build_scene():
    robots=[]
    for arm,(y,yaw) in enumerate(((-.45,np.pi/2),(.56,-np.pi/2))):
        robot=Panda(idn=arm);robot.add_gripper(PandaGripper(idn=f'{arm}_right'))
        robot.set_base_xpos((-.12 if arm==0 else .12,y,.75));robot.set_base_ori((0,0,yaw));robots.append(robot)
    arena=TableArena(table_full_size=(1.40,1.18,.05),table_offset=(0,0,TABLE))
    task=ManipulationTask(mujoco_arena=arena,mujoco_robots=robots,mujoco_objects=[])
    root=task.root;world=task.worldbody
    root.find('compiler').set('inertiagrouprange','0 1')
    for g in world.iter('geom'):
        if g.get('name')=='table_visual':
            g.attrib.pop('material',None);g.set('rgba','.76 .78 .75 1')
    for site in world.iter('site'):site.set('rgba','0 0 0 0')
    for b in world.iter('body'):
        if b.get('name','').startswith(('robot','gripper')):b.set('gravcomp','1')
    for ac in task.actuator:
        if ac.tag=='motor':
            limit=ac.get('ctrlrange','-80 80');ac.tag='position';ac.attrib.pop('ctrlrange',None)
            ac.set('ctrllimited','false');ac.set('kp','500');ac.set('kv','50')
            ac.set('forcelimited','true');ac.set('forcerange',limit)
        elif 'gripper_finger' in ac.get('name',''):ac.set('forcerange','-15 15')
    opt=root.find('option');opt.set('timestep','.002');opt.set('solver','Newton')
    opt.set('iterations','60');opt.set('tolerance','1e-8');opt.set('jacobian','sparse')
    flag=opt.find('flag')
    if flag is None:flag=ET.SubElement(opt,'flag')
    flag.set('nativeccd','disable')
    size=root.find('size')
    if size is None:size=ET.SubElement(root,'size')
    size.attrib.clear();size.set('memory','128M')
    visual=root.find('visual')
    if visual is None:visual=ET.SubElement(root,'visual')
    gl=visual.find('global')
    if gl is None:gl=ET.SubElement(visual,'global')
    gl.set('offwidth','1280');gl.set('offheight','960')
    quality=visual.find('quality')
    if quality is None:quality=ET.SubElement(visual,'quality')
    quality.set('offsamples','0');quality.set('shadowsize','1024')
    for x,y in ((-.12,-.45),(.12,.56)):box(world,f'pedestal_{y}',[x,y,.375],[.08,.08,.375],[.25,.28,.30,1])
    # User revision: open delivery areas, painted on the existing tabletop.
    # There are no receiving boxes, walls, floors or overhead collision bodies.
    for i,p in enumerate(GOALS):
        marker=ET.SubElement(world,'body',name=f'delivery_mark_{i}',pos=fmt(p))
        for side in (-1,1):
            box(marker,f'mark_{i}_x{side}',[side*.182,0,.0003],[.0015,.103,.00025],COLORS[i],contype='0',conaffinity='0')
            box(marker,f'mark_{i}_y{side}',[0,side*.103,.0003],[.182,.0015,.00025],COLORS[i],contype='0',conaffinity='0')
        for k in range(i+1):box(marker,f'mark_{i}_id{k}',[-.012+k*.012,-.115,.0003],
                               [.004,.005,.00025],COLORS[i],contype='0',conaffinity='0')
    box(world,'assembly_outline',[0,-.09,.8006],[.18,.098,.0005],[.57,.65,.60,1],contype='0',conaffinity='0')
    objects={};grasps={};initial={}
    def free(name,pos):
        body=ET.SubElement(world,'body',name=name,pos=fmt(pos));ET.SubElement(body,'freejoint',name=name+'_joint')
        objects[name]=body;initial[name]=list(pos);return body
    def tab(b,name,pos,size=(.015,.012,.012)):
        box(b,name+'_tab',pos,size,[.25,.29,.30,1]);grasps[name]=np.array(pos)
    def guides(b,name,z):
        # Low outer stops preserve 25 mm seating pitch, without a weld or snap.
        for s in (-1,1):
            box(b,name+f'_guide_x{s}',[s*.112,0,z+.001],[.001,.082,.001],[.38,.42,.44,1])
            for sy in (-1,1):
                box(b,name+f'_guide_y{s}_{sy}',[s*.102,sy*.082,z+.001],
                    [.008,.001,.001],[.38,.42,.44,1])
    for i in range(3):
        name=f'base_{i}';b=free(name,[-.38,-.365,TABLE+STOCK_LEVEL[i]*.039])
        box(b,name+'_deck',[0,0,.005],[.120,.090,.005],COLORS[i])
        for s in (-1,1):
            box(b,name+f'_handle_bridge{s}',[s*.137,0,.008],[.023,.012,.004],COLORS[i])
            box(b,name+f'_handle{s}',[s*.165,0,.020],[.012,.015,.015],[.26,.30,.32,1])
        grasps[name]=np.array([-.165,0,.020]);guides(b,name,.010)
        name=f'deck_{i}';b=free(name,[-.38,-.16,TABLE+STOCK_LEVEL[i]*.012])
        box(b,name+'_panel',[0,0,.004],[.110,.080,.004],COLORS[i])
        tab_positions=([-.07,.103,.017],[0,.103,.017],[.07,.103,.017])
        tp=np.array(tab_positions[i]);bridge=tp.copy();bridge[2]=.004
        box(b,name+'_tab_bridge',bridge,[.025,.025,.004],COLORS[i])
        tab(b,name,tp,(.012,.012,.013))
        name=f'lower_{i}';b=free(name,[(.18,.31,.48)[i],-.300,TABLE])
        add_artwork(b,task.asset,name,i,HEIGHTS[i])
        grasps[name]=np.array([0,0,max(.016,HEIGHTS[i]-.012)])
    for i in range(11):
        name=f'frame_{i:02d}';b=free(name,STOCK+[0,0,i*.025])
        for s in (-1,1):box(b,name+f'_wall{s}',[s*.101,0,.0125],[.009,.080,.0125],[.83,.73,.52,1])
        box(b,name+'_back',[0,.072,.0125],[.092,.008,.0125],[.83,.73,.52,1])
        box(b,name+'_tab_bridge',[0,.087,.0125],[.015,.011,.0125],[.83,.73,.52,1])
        tab(b,name,[0,.103,.013],(.015,.011,.012));guides(b,name,.025)
    for name in objects:
        for arm in (0,1):ET.SubElement(task.equality,'weld',name=f'grasp_{arm}_{name}',
            body1=f'robot{arm}_right_hand',body2=name,active='false',solref='.012 1',torquescale='.1')
    camera(world,'overview',[1.10,-1.24,1.82],[0,-.02,.96],46)
    camera(world,'detail',[.64,-.75,1.38],[0,.00,.93],48)
    camera(world,'front',[.00,-1.34,1.25],[0,.15,.93],46)
    ET.SubElement(world,'light',name='key',pos='0 -.5 2.2',dir='0 .1 -1',diffuse='.8 .8 .78',castshadow='true')
    ET.SubElement(world,'light',name='fill',pos='-.8 .4 1.9',dir='.3 -.1 -1',diffuse='.4 .4 .4',castshadow='false')
    return ET.tostring(root,encoding='unicode'),robots,list(objects),grasps,initial


class DisplayRack:
    def __init__(self):
        WORK.mkdir(parents=True,exist_ok=True)
        self.xml,robots,names,self.grasps,self.initial=build_scene()
        self.nominal_q=[robot.init_qpos.copy() for robot in robots]
        self.m=mujoco.MjModel.from_xml_string(self.xml);self.d=mujoco.MjData(self.m)
        self.ikd=mujoco.MjData(self.m)
        self.objects={n:self.id('body',n) for n in names}
        self.object_q={n:self.m.jnt_qposadr[self.id('joint',n+'_joint')] for n in names}
        self.eq={(a,n):self.id('equality',f'grasp_{a}_{n}') for n in names for a in (0,1)}
        self.robot_q=[];self.robot_v=[];self.robot_act=[];self.grip_act=[];self.eef=[];self.hand=[]
        for a,robot in enumerate(robots):
            js=[self.id('joint',f'robot{a}_joint{i}') for i in range(1,8)]
            self.robot_q.append(self.m.jnt_qposadr[js]);self.robot_v.append(self.m.jnt_dofadr[js])
            self.robot_act.append([self.id('actuator',f'robot{a}_torq_j{i}') for i in range(1,8)])
            self.grip_act.append([self.id('actuator',f'gripper{a}_right_gripper_finger_joint{i}') for i in (1,2)])
            self.eef.append(self.id('site',f'gripper{a}_right_grip_site'));self.hand.append(self.id('body',f'robot{a}_right_hand'))
            self.d.qpos[self.robot_q[a]]=robot.init_qpos;self.d.ctrl[self.robot_act[a]]=robot.init_qpos
            for i,value in ((1,.04),(2,-.04)):
                self.d.qpos[self.m.jnt_qposadr[self.id('joint',f'gripper{a}_right_finger_joint{i}')]]=value
            self.d.ctrl[self.grip_act[a]]=[.04,-.04]
        self.fingers=[[{self.id('geom',f'gripper{a}_right_finger{i}_{s}') for s in ('collision','pad_collision')}
                       for i in (1,2)] for a in (0,1)]
        self.objgeom={n:set(np.flatnonzero(self.m.geom_bodyid==b)) for n,b in self.objects.items()}
        self.age={k:0. for k in self.eq};self.events=[];self.renderer=None
        mujoco.mj_forward(self.m,self.d)
        # Start both hands above their separate preparation areas.
        self.ikd.qpos[:]=self.d.qpos
        for a,target in enumerate(([-.13,-.36,1.24],[.13,.43,1.28])):
            qs=self.robot_q[a];vs=self.robot_v[a]
            for _ in range(180):
                mujoco.mj_kinematics(self.m,self.ikd);mujoco.mj_comPos(self.m,self.ikd)
                error=np.r_[np.asarray(target)-self.ikd.site_xpos[self.eef[a]],.20*Rotation.from_matrix(
                    TOP@self.ikd.site_xmat[self.eef[a]].reshape(3,3).T).as_rotvec()]
                if np.linalg.norm(error)<.0001:break
                jp=np.zeros((3,self.m.nv));jr=np.zeros_like(jp)
                mujoco.mj_jacSite(self.m,self.ikd,jp,jr,self.eef[a]);J=np.vstack([jp[:,vs],.20*jr[:,vs]])
                self.ikd.qpos[qs]+=np.clip(J.T@np.linalg.solve(J@J.T+np.eye(6)*.00006,error),-.10,.10)
                for j,q in zip([self.id('joint',f'robot{a}_joint{k}') for k in range(1,8)],qs):
                    self.ikd.qpos[q]=np.clip(self.ikd.qpos[q],self.m.jnt_range[j,0]+.01,self.m.jnt_range[j,1]-.01)
            self.d.qpos[qs]=self.ikd.qpos[qs];self.d.ctrl[self.robot_act[a]]=self.ikd.qpos[qs]
        mujoco.mj_forward(self.m,self.d)

    def id(self,kind,name):
        return mujoco.mj_name2id(self.m,getattr(mujoco.mjtObj,'mjOBJ_'+kind.upper()),name)

    def position(self,n):return self.d.xpos[self.objects[n]].copy()
    def rotation(self,n):return self.d.xmat[self.objects[n]].reshape(3,3).copy()
    def eef_position(self,a):return self.d.site_xpos[self.eef[a]].copy()
    def eef_rotation(self,a):return self.d.site_xmat[self.eef[a]].reshape(3,3).copy()
    def grasp(self,n,arm=None):
        local=self.grasps[n].copy()
        if n.startswith('base_') and arm is not None:local[0]=-.165 if arm==0 else .165
        return self.position(n)+self.rotation(n)@local

    def support(self,grips):
        pairs=self.d.contact.geom[:self.d.ncon]
        for (a,n),idx in self.eq.items():
            if grips[a]!=n:
                if self.d.eq_active[idx]:self.events.append(dict(time=float(self.d.time),event='release',arm=a,object=n))
                self.d.eq_active[idx]=0;self.age[a,n]=0.;continue
            hits=[]
            for ids in self.fingers[a]:
                hits.append(bool(np.any((np.isin(pairs[:,0],list(ids))&np.isin(pairs[:,1],list(self.objgeom[n])))|
                                      (np.isin(pairs[:,1],list(ids))&np.isin(pairs[:,0],list(self.objgeom[n]))))))
            self.age[a,n]=self.age[a,n]+self.m.opt.timestep if all(hits) else 0.
            if self.age[a,n]>=.06 and not self.d.eq_active[idx]:
                ip=np.zeros(3);iq=np.zeros(4);p=np.zeros(3);q=np.zeros(4)
                mujoco.mju_negPose(ip,iq,self.d.xpos[self.hand[a]],self.d.xquat[self.hand[a]])
                mujoco.mju_mulPose(p,q,ip,iq,self.position(n),self.d.xquat[self.objects[n]])
                self.m.eq_data[idx,3:6]=p;self.m.eq_data[idx,6:10]=q;self.d.eq_active[idx]=1
                self.events.append(dict(time=float(self.d.time),event='bilateral_contact_grasp',arm=a,object=n))

    def servo(self,positions,rotations,grips):
        self.ikd.qpos[:]=self.d.qpos
        for a in (0,1):
            qs=self.robot_q[a];vs=self.robot_v[a]
            for _ in range(20):
                mujoco.mj_kinematics(self.m,self.ikd);mujoco.mj_comPos(self.m,self.ikd)
                error=np.r_[positions[a]-self.ikd.site_xpos[self.eef[a]],.20*Rotation.from_matrix(
                    rotations[a]@self.ikd.site_xmat[self.eef[a]].reshape(3,3).T).as_rotvec()]
                if np.linalg.norm(error)<.0003:break
                jp=np.zeros((3,self.m.nv));jr=np.zeros_like(jp)
                mujoco.mj_jacSite(self.m,self.ikd,jp,jr,self.eef[a]);J=np.vstack([jp[:,vs],.20*jr[:,vs]])
                inverse=J.T@np.linalg.solve(J@J.T+np.eye(6)*.00006,np.eye(6))
                # Keep redundant joints near the open-elbow nominal posture;
                # pure Cartesian IK otherwise folds the wrist into link 5.
                bias=.025*(self.nominal_q[a]-self.ikd.qpos[qs])
                bias[5]+=.12*max(0.,1.8-self.ikd.qpos[qs][5])
                dq=inverse@error+(np.eye(7)-inverse@J)@bias
                self.ikd.qpos[qs]+=np.clip(dq,-.1,.1)
                for j,q in zip([self.id('joint',f'robot{a}_joint{k}') for k in range(1,8)],qs):
                    self.ikd.qpos[q]=np.clip(self.ikd.qpos[q],self.m.jnt_range[j,0]+.01,self.m.jnt_range[j,1]-.01)
            self.d.ctrl[self.robot_act[a]]=self.ikd.qpos[qs]
            g=float(self.d.ctrl[self.grip_act[a][0]])
            opening=min(.04,g+.003) if grips[a] is None else max(.001,g-.002)
            self.d.ctrl[self.grip_act[a]]=[opening,-opening]
        self.step_control(self.d.ctrl.copy(),grips)
        return self.d.ctrl.copy()

    def step_control(self,control,grips):
        """Apply one recorded joint-target action with the same contact gate."""
        self.d.ctrl[:]=control
        for _ in range(25):self.support(grips);mujoco.mj_step(self.m,self.d)

    def frame(self,camera_name='overview'):
        if self.renderer is None:self.renderer=mujoco.Renderer(self.m,height=720,width=960)
        option=mujoco.MjvOption();option.sitegroup[:]=0;option.geomgroup[0]=0
        self.renderer.update_scene(self.d,camera=camera_name,scene_option=option)
        return self.renderer.render().copy()

    def report(self,allocation):
        orders=[]
        contact_bodies=self.m.geom_bodyid[self.d.contact.geom[:self.d.ncon]]
        def touching(a,b):
            a,b=self.objects[a],self.objects[b]
            return bool(np.any(((contact_bodies[:,0]==a)&(contact_bodies[:,1]==b))|
                               ((contact_bodies[:,0]==b)&(contact_bodies[:,1]==a))))
        for i,frames in enumerate(allocation):
            base=self.position(f'base_{i}');r=self.rotation(f'base_{i}')
            layers=[]
            for k,n in enumerate(frames):
                local=r.T@(self.position(n)-base)
                support=f'base_{i}' if k==0 else frames[k-1]
                gap=self.rotation(support).T@(self.position(n)-self.position(support))
                contact=touching(n,support)
                layers.append(dict(object=n,offset=local.tolist(),support=support,support_offset=gap.tolist(),
                    support_contact=contact,seated=bool(contact and np.linalg.norm(gap[:2])<.003 and
                    abs(gap[2]-(.010 if k==0 else .025))<.002 and self.rotation(n)[2,2]>np.cos(np.deg2rad(3)))))
            n=len(frames);deck=r.T@(self.position(f'deck_{i}')-base)
            low=r.T@(self.position(f'lower_{i}')-base)
            goods=bool(abs(low[0])<.030 and abs(low[1])<=.070 and abs(low[2]-.010)<.003 and
                       touching(f'lower_{i}',f'base_{i}'))
            upright=all(self.rotation(f'{kind}_{i}')[2,2]>.985 for kind in ('base','deck','lower'))
            inside=bool(np.linalg.norm(base[:2]-GOALS[i][:2])<.012 and abs(base[2]-GOALS[i][2])<.003)
            deck_gap=self.rotation(frames[-1]).T@(self.position(f'deck_{i}')-self.position(frames[-1])) if n else np.zeros(3)
            seated=bool(n and all(x['seated'] for x in layers) and touching(f'deck_{i}',frames[-1]) and
                        np.linalg.norm(deck_gap[:2])<.003 and abs(deck_gap[2]-.025)<.002)
            clearance=bool(.025*n>=HEIGHTS[i]+.005)
            orders.append(dict(order='ABC'[i],frames=n,layers=layers,goods_placed=goods,upright=bool(upright),
                               on_delivery_mark=inside,seated=seated,clearance=clearance,
                               success=bool(goods and upright and inside and seated and clearance)))
        return dict(orders=orders,task_success=all(o['success'] for o in orders),
                    all_grasps_released=not bool(self.d.eq_active.any()),events=self.events,
                    simulated_seconds=float(self.d.time),asset_mode='synthetic_parametric_rigid_racks',
                    approximation='Bilateral-contact-gated hand grasp support; all stacked components are free rigid bodies.',
                    layout='open_tabletop_no_receiving_boxes',upper_height_limit=False,
                    artworks=ARTWORKS,upper_products=False,full_qa_performed=False)

    def close(self):
        if self.renderer is not None:self.renderer.close()
