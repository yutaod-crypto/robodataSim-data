"""Experimental whole-food cutting and contact-resolved sauce parcels.

Separate from the recorded v1 task. Straight cross-cuts are a discrete topology
approximation, and sauce is a coarse particle model, not continuum fluid/absorption.
"""
import xml.etree.ElementTree as ET
import mujoco
import numpy as np
from scipy.spatial.transform import Rotation
from .resources import SandwichResourceDesign
from ..assets.build import v

PARCEL_ML = .08
RADIUS = (3 * PARCEL_ML * 1e-6 / (4 * np.pi)) ** (1/3)
POOL = 164


def geom(body, name, pos, size, rgba, **kw):
    args = dict(name=name, type='box', pos=v(pos), size=v(size), rgba=rgba,
                group='1', mass='0', friction='.65 .002 .00002', solref='.008 1')
    args.update(kw)
    return ET.SubElement(body, 'geom', **args)


class WholeFoodPrototype(SandwichResourceDesign):
    """One whole rigid ingredient until a blade completes a chosen cross-cut."""
    def __init__(self,size_case=None,**kwargs):
        self.random_sizes=size_case in (None,'randomized')
        super().__init__(size_case='equal' if self.random_sizes else size_case,**kwargs)

    def _create_task_objects(self):
        objects=super()._create_task_objects()
        if self.random_sizes:
            # Unordered small:large ratio is 30:70 through 50:50. Sampling
            # the first share over .30–.70 randomly assigns the larger side.
            # Preserve the tested 66-mm grasp width and the saved RNG sequence.
            while True:
                total=float(self.rng.uniform(.134,.146));share=float(self.rng.uniform(.30,.70))
                lengths=np.array([total*share,total*(1-share)])
                if lengths.min()>=.042 and lengths.max()<=.100:break
            self.scales=tuple(lengths/.070);self.size_case='randomized'
        return objects

    def _load_model(self):
        super()._load_model()
        self.whole_specs = {}
        for food in ('meat', 'vegetable'):
            length = float(self.rng.uniform(.86,.92)*sum(self.scales)*.070) if self.random_sizes else float(self.rng.uniform(.116, .134))
            width = .056 if food == 'meat' else .054
            height = .018 if food == 'meat' else .012
            density = 650 if food == 'meat' else 250
            self.whole_specs[food] = [length, width, height, density]
            weld = self.model.equality.find(f"./weld[@name='{food}_bond']")
            self.model.equality.remove(weld)
            color = '.40 .16 .085 1' if food == 'meat' else '.27 .56 .065 1'
            for side in ('left', 'right'):
                name = food + '_' + side
                body = self.model.worldbody.find(f".//body[@name='{getattr(self,name).root_body}']")
                for g in list(body.findall('geom')):
                    body.remove(g)
                # Only left is active initially; right is an empty reserved body.
                mass = length * width * height * density
                ET.SubElement(body,'inertial',pos=v([0,0,height/2]),mass=str(mass),diaginertia=v(mass/12*np.array([width**2+height**2,length**2+height**2,length**2+width**2])))
                geom(body, name+'_solid', [0,0,height/2], [length/2,width/2,height/2], color,
                     mass=str(mass), contype='2', conaffinity='11')
                for j in range(11):
                    geom(body, name+f'_detail{j}', [0,0,height+.00015], [.0012,width*.43,.00018],
                         '.20 .075 .03 1' if food=='meat' else '.43 .68 .12 1',
                         contype='0', conaffinity='0')
                site = body.find(f"./site[@name='{name}_grasp']")
                if site is not None: site.set('pos', v([0,0,height/2]))
        # Food/blade collision is replaced by a geometric slicing rule. Knife
        # retains collision with board, robot, table, and other props.
        for g in self.model.worldbody.iter('geom'):
            if g.get('name') == 'knife_blade':
                g.set('contype','4'); g.set('conaffinity','1')
        for i in range(4):
            name = 'bread'+str(i)
            body = self.model.worldbody.find(f".//body[@name='{getattr(self,name).root_body}']")
            for g in list(body.findall('geom')): body.remove(g)
            hx, hy = .035*self.scales[i//2], .033
            mass=.028*self.scales[i//2]
            ET.SubElement(body,'inertial',pos='0 0 .0075',mass=str(mass),diaginertia=v(mass/12*np.array([(2*hy)**2+.015**2,(2*hx)**2+.015**2,(2*hx)**2+(2*hy)**2])))
            # 11-mm supporting crumb plus 4-mm-deep irregular surface pores.
            geom(body,name+'_porous_base',[0,0,.0055],[hx,hy,.0055],'.86 .66 .38 1',mass=str(.028*self.scales[i//2]))
            # Irregular crumb cells, rather than a regular waffle grid.
            from scipy.spatial import Voronoi
            xs=np.arange(-hx-.016,hx+.024,.0075);ys=np.arange(-hy-.016,hy+.024,.0075)
            points=np.array([[x,y] for x in xs for y in ys])
            points+=self.rng.uniform(-.0025,.0025,points.shape)
            vor=Voronoi(points)
            for j,indices in enumerate(vor.ridge_vertices):
                if -1 in indices:continue
                a,b=vor.vertices[indices];delta=b-a;low,high=0.,1.
                for axis,limit in ((0,hx-.0015),(1,hy-.0015)):
                    if abs(delta[axis])<1e-10:
                        if abs(a[axis])>limit:high=-1
                    else:
                        t0,t1=sorted([(-limit-a[axis])/delta[axis],(limit-a[axis])/delta[axis]])
                        low=max(low,t0);high=min(high,t1)
                if high<=low:continue
                a,b=a+low*delta,a+high*delta
                z=float(self.rng.uniform(.0124,.0135))
                rib=geom(body,name+f'_crumbwall{j}',[0,0,0],[self.rng.uniform(.00065,.00095)],'.94 .78 .49 1',type='capsule')
                endpoints=v([*a,z,*b,z])
                serialized=np.fromstring(endpoints,sep=' ')
                if np.linalg.norm(serialized[3:]-serialized[:3]) < 1e-6:
                    # Clipping a Voronoi ridge at a bread corner can leave a
                    # sub-micron segment. MuJoCo rejects its capsule axis.
                    # The zero-length limit is a sphere of the same radius;
                    # retain the RNG draws/name instead of resampling the scene.
                    rib.set('type','sphere')
                    rib.set('pos',v((serialized[:3]+serialized[3:])/2))
                else:
                    rib.attrib.pop('pos');rib.set('fromto',endpoints)
            for axis,half,other in ((0,hx,hy),(1,hy,hx)):
                for sign in (-1,1):
                    pos=[0,0,.0075];pos[axis]=sign*(half-.0015)
                    size=[other,.0015,.0075] if axis else [.0015,other,.0075]
                    geom(body,name+f'_crust_{axis}_{sign}',pos,size,'.57 .31 .12 1')
            for j in range(55):
                geom(body,name+f'_crumb_detail{j}',[self.rng.uniform(-hx+.003,hx-.003),self.rng.uniform(-hy+.003,hy-.003),.0113],
                     [self.rng.uniform(.0005,.0013),self.rng.uniform(.0005,.0011),.00035],'.98 .85 .60 1',
                     type='ellipsoid',contype='0',conaffinity='0')
        # Smooth food surfaces overlay the contact proxies without adding mass.
        from ..assets.food_visuals import add_food, add_bread
        for food,(length,width,height,_) in self.whole_specs.items():
            for side in ('left','right'):
                name=food+'_'+side;body=self.model.worldbody.find(f".//body[@name='{getattr(self,name).root_body}']")
                for g in body.findall('geom'):
                    g.set('rgba','0 0 0 0')
                add_food(self.model.asset,body,name,food,length,width,height,seed=7 if food=='meat' else 9)
        for i in range(4):
            name='bread'+str(i);body=self.model.worldbody.find(f".//body[@name='{getattr(self,name).root_body}']")
            for g in body.findall('geom'):g.set('rgba','0 0 0 0')
            add_bread(self.model.asset,body,name,.035*self.scales[i//2],.033,seed=20+i)
        # Keep robosuite's segmentation/contact maps consistent with new geoms.
        for name in ('meat_left','meat_right','vegetable_left','vegetable_right','bread0','bread1','bread2','bread3'):
            obj=getattr(self,name);body=self.model.worldbody.find(f".//body[@name='{obj.root_body}']")
            obj._contact_geoms=[g.get('name')[len(obj.naming_prefix):] for g in body.findall('geom') if g.get('contype','1')!='0']
            obj._visual_geoms=[g.get('name')[len(obj.naming_prefix):] for g in body.findall('geom') if g.get('contype','1')=='0']
        ET.SubElement(self.model.asset,'material',name='parcel_gloss',rgba='.88 .30 .035 1',specular='.85',shininess='.8')
        for i in range(POOL):
            body=ET.SubElement(self.model.worldbody,'body',name=f'parcel{i}',pos=f'{i*.009} 0 -2',gravcomp='1')
            ET.SubElement(body,'freejoint',name=f'parcel{i}_joint')
            geom(body,f'parcel{i}_collision',[0,0,0],[RADIUS], '0 0 0 0',type='sphere',group='0',
                 mass=str(PARCEL_ML*.001),contype='8',conaffinity='11',solref='.006 1',friction='.4 .001 .00001')
            geom(body,f'parcel{i}_visual',[0,0,0],[RADIUS]*3,'.88 .30 .035 0',type='ellipsoid',
                 contype='0',conaffinity='0',material='parcel_gloss')

    def _setup_references(self):
        super()._setup_references()
        m=self.sim.model._model
        self.parcel_bids=np.array([m.body(f'parcel{i}').id for i in range(POOL)])
        self.parcel_q=np.array([m.jnt_qposadr[m.joint(f'parcel{i}_joint').id] for i in range(POOL)])
        self.parcel_v=np.array([m.jnt_dofadr[m.joint(f'parcel{i}_joint').id] for i in range(POOL)])
        self.parcel_geoms=np.array([m.geom(f'parcel{i}_collision').id for i in range(POOL)])
        self.parcel_visuals=np.array([m.geom(f'parcel{i}_visual').id for i in range(POOL)])
        self.parcel_lookup={int(g):i for i,g in enumerate(self.parcel_geoms)}
        self.food_visuals={}
        for food in ('meat','vegetable'):
            for side in ('left','right'):
                name=food+'_'+side;rows=[]
                for g in range(m.ngeom):
                    if m.geom_bodyid[g]!=self.ids[name] or m.geom_type[g]!=mujoco.mjtGeom.mjGEOM_MESH:continue
                    mi=m.geom_dataid[g];start=m.mesh_vertadr[mi];end=start+m.mesh_vertnum[mi]
                    rot=Rotation.from_quat(m.geom_quat[g][[1,2,3,0]]).as_matrix()
                    verts=m.mesh_vert[start:end].copy()@rot.T+m.geom_pos[g]
                    rows.append((g,start,end,verts,rot,m.geom_pos[g].copy()))
                self.food_visuals[name]=rows

    def _reset_internal(self):
        # Parent assumes two welds. Temporarily supply inactive equalities is not
        # necessary: use the common manipulation reset and original scene layout.
        from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
        from .portions import SauceInventory, targets
        ManipulationEnv._reset_internal(self)
        layout=dict(meat_board=[-.10,0.],vegetable_board=[-.10,.235],bread_board=[-.09,-.29],plate0=[-.30,-.25],plate1=[-.30,-.075],stand=[-.31,.205])
        if not self.deterministic_reset:
            for name,xy in layout.items():
                self.sim.model.body_pos[self.ids[name]]=np.r_[np.array(xy)+self.rng.uniform(-.005,.005,2),self.table_offset[2]]
        self.sim.forward()
        self.cuts={f:dict(entered=False,complete=False,cut_x=None) for f in self.whole_specs}
        self.events=[];self.previous_local={};self.emission_credit=0.;self.emitted=0
        self.parcel_destination=[None]*POOL
        self.initial_ml=int(self.rng.integers(156,163))*PARCEL_ML
        self.inventory=SauceInventory(self.initial_ml,('bread0','bread1','bread2','bread3'))
        self.bread_areas=[.070*.066*s for s in self.scales];self.recipe=targets(self.bread_areas)
        for food,spec in self.whole_specs.items():
            self.configure_piece(food+'_left',spec[0],0,True)
            self.configure_piece(food+'_right',spec[0],0,False)
            self.put(food+'_left',self.pose(food+'_board')[0]+[0,0,.0165],self.rng.uniform(-.035,.035))
            self.put(food+'_right',[0,0,-2])
        for index,(x,y) in zip(self.rng.permutation(4),[(x,y) for x in (-.054,.054) for y in (-.059,.059)]):
            self.put('bread'+str(index),self.pose('bread_board')[0]+[x,y,.0065],self.rng.uniform(-.06,.06))
        self.put('knife',self.pose('stand')[0]+[0,0,.0065])
        self.put('sauce',np.r_[np.array([-.26,.395])+self.rng.uniform(-.004,.004,2),self.table_offset[2]+.001])
        m,d=self.sim.model._model,self.sim.data._data
        for i in range(POOL):
            d.qpos[self.parcel_q[i]:self.parcel_q[i]+7]=[i*.009,0,-2,1,0,0,0]
            m.body_contype[self.parcel_bids[i]]=0;m.body_conaffinity[self.parcel_bids[i]]=0
            m.body_gravcomp[self.parcel_bids[i]]=1
            m.geom_contype[self.parcel_geoms[i]]=0;m.geom_conaffinity[self.parcel_geoms[i]]=0
            m.geom_rgba[self.parcel_visuals[i],3]=0
            m.geom_size[self.parcel_visuals[i]]=[RADIUS]*3;m.geom_pos[self.parcel_visuals[i]]=0
        d.qvel[:]=0
        self.refresh_constants()
        self.reset_manifest=dict(version='whole_food_particles_v2',whole_dimensions=self.whole_specs,
             size_case=self.size_case,bread_lengths_m=[.070*s for s in self.scales],bread_width_m=.066,bread_areas_m2=self.bread_areas,
             smaller_larger_area_shares=sorted(self.recipe['shares']),targets=self.recipe,initial_sauce_ml=self.initial_ml,poses={n:self.pose(n)[0].tolist() for n in self.ids})
        self.update_sauce_visuals()

    def refresh_constants(self):
        m,d=self.sim.model._model,self.sim.data._data
        q,vv,t=d.qpos.copy(),d.qvel.copy(),d.time
        mujoco.mj_setConst(m,d)
        d.qpos[:]=q;d.qvel[:]=vv;d.time=t;mujoco.mj_forward(m,d)

    def configure_piece(self,name,length,texture_offset,active):
        m=self.sim.model._model;bid=self.ids[name]
        total,width,height,density=self.whole_specs[name.split('_')[0]]
        g=m.geom(name+'_solid').id
        m.geom_size[g]=[length/2,width/2,height/2]
        m.geom_aabb[g,3:]=m.geom_size[g];m.geom_rbound[g]=np.linalg.norm(m.geom_size[g])
        m.geom_contype[g]=2 if active else 0;m.geom_conaffinity[g]=11 if active else 0;m.geom_rgba[g,3]=0
        mass=length*width*height*density
        m.body_mass[bid]=mass;m.body_ipos[bid]=[0,0,height/2]
        m.body_inertia[bid]=mass/12*np.array([width**2+height**2,length**2+height**2,length**2+width**2])
        m.body_gravcomp[bid]=0 if active else 1
        m.body_contype[bid]=2 if active else 0;m.body_conaffinity[bid]=11 if active else 0
        for j,x in enumerate(np.linspace(-total*.44,total*.44,11)):
            dg=m.geom(name+f'_detail{j}').id;local=x-texture_offset
            m.geom_pos[dg]=[local,0,height+.00015]
            m.geom_rgba[dg,3]=0
        for vg,start,end,original,rot,origin in self.food_visuals.get(name,[]):
            points=original.copy();points[:,0]=np.clip(points[:,0],texture_offset-length/2,texture_offset+length/2)-texture_offset
            m.mesh_vert[start:end]=(points-origin)@rot
            m.geom_rgba[vg,3]=int(active)

    def split(self,food,x):
        m,d=self.sim.model._model,self.sim.data._data
        total,width,height,density=self.whole_specs[food]
        source=food+'_left';p,r=self.pose(source)
        j=m.joint(getattr(self,source).joints[0]).id;adr=m.jnt_dofadr[j]
        vel=d.qvel[adr:adr+6].copy()
        for side,lo,hi in (('left',-total/2,x),('right',x,total/2)):
            name=food+'_'+side;center=(lo+hi)/2
            self.configure_piece(name,hi-lo,center,True)
            jj=m.joint(getattr(self,name).joints[0]).id;qa=m.jnt_qposadr[jj];va=m.jnt_dofadr[jj]
            d.qpos[qa:qa+7]=np.r_[p+r@[center,0,0],Rotation.from_matrix(r).as_quat()[[3,0,1,2]]]
            d.qvel[va:va+3]=vel[:3]+np.cross(r@vel[3:],r@[center,0,0]);d.qvel[va+3:va+6]=vel[3:]
        self.cuts[food].update(complete=True,cut_x=float(x),shares=[(x+total/2)/total,(total/2-x)/total])
        self.events.append(dict(time=float(d.time),food=food,**self.cuts[food]))
        self.refresh_constants()

    def cutting_update(self):
        pknife,rknife=self.pose('knife');edge=pknife+rknife@[0,.004,0]
        for food,spec in self.whole_specs.items():
            state=self.cuts[food]
            if state['complete']:continue
            p,r=self.pose(food+'_left');local=r.T@(edge-p)
            previous=self.previous_local.get(food)
            aligned=abs(rknife[:,0]@r[:,0])>.995 and rknife[:,2]@r[:,2]>.99 and abs(local[1])<.014
            inside=abs(local[0])<spec[0]*.30
            down=previous is not None and local[2]<previous[2]-1e-6
            if aligned and inside and down:
                if not state['entered'] and previous[2]>=spec[2] and local[2]<=spec[2]:
                    state.update(entered=True,cut_x=float(local[0]))
                if state['entered'] and abs(local[0]-state['cut_x'])<.002 and local[2]<=.0008 and local[2]>=-.002:
                    self.split(food,state['cut_x'])
            if state['entered'] and not state['complete'] and (not aligned or abs(local[0]-state['cut_x'])>=.002):
                state.update(entered=False,cut_x=None)
            self.previous_local[food]=local.copy()

    def emit(self,position,velocity):
        if self.emitted>=round(self.initial_ml/PARCEL_ML):return False
        m,d=self.sim.model._model,self.sim.data._data;i=self.emitted
        a=self.parcel_q[i];b=self.parcel_v[i];g=self.parcel_geoms[i];vg=self.parcel_visuals[i]
        d.qpos[a:a+7]=np.r_[position,1,0,0,0];d.qvel[b:b+6]=np.r_[velocity,0,0,0]
        m.body_gravcomp[self.parcel_bids[i]]=0;m.geom_contype[g]=8;m.geom_conaffinity[g]=11;m.geom_rgba[vg,3]=1
        m.body_contype[self.parcel_bids[i]]=8;m.body_conaffinity[self.parcel_bids[i]]=11
        self.emitted+=1
        mujoco.mj_forward(m,d)
        self.inventory.remaining=self.initial_ml-self.emitted*PARCEL_ML
        return True

    def sauce_step(self,dt):
        p,r=self.pose('sauce');rate=1.5*np.clip((-r[2,2]-.174)/.5,0,1)
        self.emission_credit+=float(rate*dt)
        while self.emission_credit>=PARCEL_ML and self.emitted<round(self.initial_ml/PARCEL_ML):
            mouth=p+r@np.array([0,0,.098]);self.emit(mouth,r@[0,0,.15]);self.emission_credit-=PARCEL_ML
        m,d=self.sim.model._model,self.sim.data._data
        touching={};links=[];landed=set()
        for c in d.contact:
            for a,b in ((int(c.geom1),int(c.geom2)),(int(c.geom2),int(c.geom1))):
                if a in self.parcel_lookup:
                    i=self.parcel_lookup[a]
                    if b in self.parcel_lookup:
                        links.append((i,self.parcel_lookup[b]));continue
                    name=m.body(int(m.geom_bodyid[b])).name
                    if name.startswith('bread'):touching[i]=name.split('_')[0]
                    else:landed.add(i)
        # Count a liquid layer supported by other droplets too, not just direct
        # bread contacts. The links are actual current contacts, not attachments.
        for _ in range(8):
            added={i:touching[j] for i,j in links if i not in touching and j in touching}
            if not added:break
            touching.update(added)
        counts={n:0 for n in self.inventory.on_bread};spilled=0;inflight=0
        bread_rotations={n:self.pose(n)[1] for n in counts}
        visual_ids=[];visual_rotations=[];visual_positions=[]
        for i in range(self.emitted):
            pos=d.xpos[self.parcel_bids[i]];dest=touching.get(i)
            self.parcel_destination[i]=dest
            if dest:
                counts[dest]+=1
                # Align visual puddle with bread while collider remains a parcel.
                br=bread_rotations[dest];pr=d.xmat[self.parcel_bids[i]].reshape(3,3)
                visual_ids.append(self.parcel_visuals[i]);visual_rotations.append(pr.T@br)
                visual_positions.append(pr.T@(-br[:,2]*RADIUS*.45))
            elif i in landed or pos[2]<self.table_offset[2]+.009:spilled+=1
            else:inflight+=1
        if visual_ids:
            # One batch avoids repeated SciPy validation for every decorative
            # droplet. Collision geometry and allocation accounting are unchanged.
            m.geom_size[visual_ids]=[RADIUS*1.4,RADIUS*1.4,RADIUS*.42]
            m.geom_quat[visual_ids]=Rotation.from_matrix(np.asarray(visual_rotations)).as_quat()[:,[3,0,1,2]]
            m.geom_pos[visual_ids]=visual_positions
        self.inventory.on_bread={n:c*PARCEL_ML for n,c in counts.items()}
        self.inventory.spilled=spilled*PARCEL_ML;self.inflight_ml=inflight*PARCEL_ML
        self.update_sauce_visuals()

    def update_sauce_visuals(self):
        if not hasattr(self,'inventory'):return
        m=self.sim.model._model;g=m.geom('sauce_liquid').id
        height=max(.0001,self.inventory.remaining*1e-6/(np.pi*.012**2))
        m.geom_pos[g,2]=.006+height/2;m.geom_size[g,1]=height/2

    def mechanics_step(self):
        self.cutting_update();self.sauce_step(self.sim.model.opt.timestep)
        self.sim.step()

    def _post_action(self,action):
        # Full expert collector is deliberately not connected to this prototype.
        raise RuntimeError('WholeFoodPrototype uses mechanics_step; robot controller integration pending')

    def _check_success(self):return False

    def mechanics_status(self):
        on=sum(self.inventory.on_bread.values());flight=getattr(self,'inflight_ml',0)
        return dict(cuts=self.cuts,initial_ml=self.initial_ml,remaining_ml=self.inventory.remaining,
            on_bread_ml=self.inventory.on_bread,spilled_ml=self.inventory.spilled,inflight_ml=flight,
            conservation_error_ml=self.initial_ml-self.inventory.remaining-on-self.inventory.spilled-flight,
            scope='Mechanics prototype; assigned tool motion, not robot expert data',human_review='pending')
