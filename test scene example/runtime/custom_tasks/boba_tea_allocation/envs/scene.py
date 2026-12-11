"""Scene prototype. Reference fill/poses are illustrations, not robot execution.

No success reward until ingredient transfer, history and scoring are implemented.
"""
import copy
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv
from custom_tasks.base_env import CustomTaskEnv
from ..assets.objects import Prop
from ..assets.build import CUP_H, FLOOR, R0, R1, height_for_ml

ROOT=Path(__file__).resolve().parents[1]
MOVABLE=('toppings','milk','tea','cup0','cup1')
FIXED=('basket','mat0','mat1')
SOURCE_SLOTS={'left':(-.135,.265),'right':(-.135,-.34),'center':(-.115,-.015)}
SOURCES=('toppings','milk','tea')

class Placement:
    def sample(self): return {}

class BobaTeaScene(CustomTaskEnv):
    def __init__(self, **kwargs):
        self.control_mode='joint'
        self.instruction='Make two similar portions of boba milk tea. Add pearls first, then milk and tea. Fill each cup to about the 75% line, with milk about 40% of the liquid, leaving enough of each ingredient for the other cup.'
        kwargs.setdefault('controller_configs',dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP')))))
        kwargs.setdefault('table_full_size',(.9,1.,.05))
        kwargs.setdefault('camera_names',['robot0_eye_in_hand'])
        kwargs.setdefault('horizon',18000)
        super().__init__(robots='Panda',**kwargs)

    def _create_task_objects(self):
        for name in MOVABLE+FIXED:
            kind='cup' if name.startswith('cup') else 'mat' if name.startswith('mat') else name
            setattr(self,name,Prop(kind,name,name in FIXED))
        return [getattr(self,name) for name in MOVABLE+FIXED]

    def _task_placement_initializer(self, objects): return Placement()

    def _setup_references(self):
        super()._setup_references()
        for name in MOVABLE+FIXED:
            setattr(self,name+'_id',self.sim.model.body_name2id(getattr(self,name).root_body))

    def pose(self,name):
        bid=getattr(self,name+'_id')
        return self.sim.data.body_xpos[bid].copy(),self.sim.data.body_xmat[bid].reshape(3,3).copy()

    def put(self,name,pos,yaw=0.):
        q=Rotation.from_euler('z',yaw).as_quat()[[3,0,1,2]]
        self.sim.data.set_joint_qpos(getattr(self,name).joints[0],np.r_[pos,q])

    def _reset_internal(self):
        ManipulationEnv._reset_internal(self)
        if not self.deterministic_reset:
            z=self.table_offset[2]
            # Permute identities, not just coordinates within fixed ingredient slots.
            assignment=dict(zip(SOURCES,self.rng.permutation(list(SOURCE_SLOTS))))
            layout={name:SOURCE_SLOTS[assignment[name]] for name in SOURCES}
            layout.update(basket=[-.265,.19],mat0=[-.305,-.215],mat1=[-.295,-.050])
            for name,xy in layout.items():
                xy=np.array(xy)+self.rng.uniform(-.015,.015,2)
                if name in FIXED: self.sim.model.body_pos[getattr(self,name+'_id')]=np.r_[xy,z]
                else: self.put(name,np.r_[xy,z+.001],self.rng.uniform(-.18,.18))
            bp=self.sim.model.body_pos[self.basket_id]
            for i in range(2):
                self.put('cup'+str(i),bp+[self.rng.uniform(-.004,.004),(-.058 if i==0 else .058)+self.rng.uniform(-.005,.005),.005],self.rng.uniform(-.22,.22))
        self.initial_supply={'toppings':float(self.rng.uniform(21,23)), 'milk':float(self.rng.uniform(88,92)), 'tea':float(self.rng.uniform(132,138))}
        self.supply=copy.deepcopy(self.initial_supply)
        self.cups={name:dict(toppings=0.,milk=0.,tea=0.) for name in ('cup0','cup1')}
        self.stage='initial'
        self.sim.forward();self.update_visuals()
        self.reset_manifest={name:dict(position=self.pose(name)[0].tolist(),rotation=self.pose(name)[1].tolist()) for name in MOVABLE+FIXED}
        self.ingredient_slots={name:min(SOURCE_SLOTS,key=lambda slot:np.linalg.norm(self.pose(name)[0][:2]-SOURCE_SLOTS[slot])) for name in SOURCES}
        for name,slot in self.ingredient_slots.items():self.reset_manifest[name]['source_slot']=slot

    def gid(self,name): return self.sim.model.geom_name2id(name)

    def pearls(self,name,amount,count,radius):
        # Cosmetic packing communicates a bulk-volume proxy, not bead dynamics.
        visible=min(count,int(np.ceil(max(0.,amount)/.55)))
        # Readable 8 mm pearls, concentrated near the transparent outer wall.
        # Count is a visualization of equivalent volume, not particle mass.
        radius=.004
        points=[np.array([np.cos(t),np.sin(t)])*.0195 for t in np.linspace(0,2*np.pi,13,endpoint=False)]
        points += [np.array([np.cos(t),np.sin(t)])*.009 for t in np.linspace(0,2*np.pi,6,endpoint=False)]
        points.append(np.zeros(2))
        bead_radius=radius
        for i in range(count):
            layer=i//len(points);xy=points[i%len(points)]
            g=self.gid(name+'_pearl'+str(i))
            self.sim.model.geom_pos[g]=[*xy,.004+radius+layer*radius*1.8]
            self.sim.model.geom_size[g,0]=bead_radius
            self.sim.model.geom_rgba[g]=[.075,.030,.014,1. if i<visible else 0.]

    def update_visuals(self):
        for name in ('milk','tea'):
            radius=.029 if name=='milk' else .031
            height=self.supply[name]*1e-6/(np.pi*(radius-.0022)**2)
            g=self.gid(name+'_liquid')
            self.sim.model.geom_pos[g,2]=.004+height/2
            self.sim.model.geom_size[g,1]=max(.0001,height/2)
        self.pearls('toppings',self.supply['toppings'],100,.0034)
        for name,parts in self.cups.items():
            self.pearls(name,parts['toppings'],60,.0031)
            top=height_for_ml(sum(parts.values()))
            liquid=parts['milk']+parts['tea']
            ratio=parts['milk']/max(liquid,1e-9)
            color=np.array([.43,.18,.032])*(1-ratio)+np.array([.97,.93,.82])*ratio
            # Milk strongly lightens the mixture; approximate appearance only.
            if ratio>0 and parts['tea']>0: color=np.array([.70,.46,.26])*(1-ratio)+np.array([.91,.78,.58])*ratio
            for i in range(32):
                low=top*i/32;high=top*(i+1)/32;mid=(low+high)/2
                g=self.gid(name+'_liquid'+str(i))
                self.sim.model.geom_pos[g,2]=FLOOR+mid
                self.sim.model.geom_size[g,:2]=[R0+(R1-R0)*low/CUP_H-.0003,max(.00001,(high-low)/2)]
                # Clearer bottom band exposes the pearls; upper liquid stays opaque.
                alpha=.06 if mid<.012 else .78
                self.sim.model.geom_rgba[g]=[*color,alpha if liquid>.01 else 0.]
        self.sim.forward()

    def reference_stage(self,stage):
        """Assigned-pose design illustration only; never used by a controller."""
        self.stage=stage;self.supply=copy.deepcopy(self.initial_supply)
        for i,name in enumerate(('cup0','cup1')):
            mat=self.sim.model.body_pos[getattr(self,'mat'+str(i)+'_id')]
            self.put(name,mat+[0,0,.0042])
            parts=({'toppings':10.,'milk':0.,'tea':0.} if stage=='pearls' else
                   {'toppings':10.,'milk':41.,'tea':0.} if stage=='milk' else
                   {'toppings':9.6 if i==0 else 10.4,'milk':40. if i==0 else 42.,'tea':59. if i==0 else 63.} if stage=='finished' else
                   {'toppings':0.,'milk':0.,'tea':0.})
            self.cups[name]=parts
            for ingredient,quantity in parts.items(): self.supply[ingredient]-=quantity
        self.sim.forward();self.update_visuals()

    def _check_success(self): return False

    def evaluator_status(self):
        return dict(success=False,status='scene prototype; transfer/history/evaluator not implemented',stage=self.stage)

    def export_episode_context(self):
        return copy.deepcopy(dict(stage=self.stage,initial_supply=self.initial_supply,supply=self.supply,cups=self.cups,ingredient_slots=self.ingredient_slots))

    def restore_episode_context(self,context):
        for key,value in context.items():setattr(self,key,copy.deepcopy(value))
        self.update_visuals()
