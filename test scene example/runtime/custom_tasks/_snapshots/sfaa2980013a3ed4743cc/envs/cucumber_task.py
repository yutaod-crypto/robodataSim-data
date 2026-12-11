"""Cucumber revision, separate from immutable lettuce demonstration models.

Six bonded rigid sections approximate one cucumber. A downward knife traversal
releases each boundary; this is a discrete cutting model, not tissue fracture.
"""
import copy
from types import SimpleNamespace
import xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
from .whole_task import WholeFoodTask
from .portions import allocation_metrics
from ..assets.build import v

SLICES = tuple(f'cucumber{i}' for i in range(6))


class CucumberSandwichTask(WholeFoodTask):
    cucumber_length_range = (.072, .084)
    cucumber_radius_range = (.0135, .015)
    cucumber_radial_segments = 32
    cucumber_flat_chord = .86

    def _load_model(self):
        super()._load_model()
        # Enable the Panda pads' existing torsional friction at the knife handle.
        # Three-dimensional contacts allowed the long blade to rotate steadily
        # about the pinch axis even while the pads retained its position.
        self.model.worldbody.find(".//geom[@name='knife_handle']").set('condim','4')
        self.cucumber_length = float(self.rng.uniform(*self.cucumber_length_range))
        self.cucumber_radius = float(self.rng.uniform(*self.cucumber_radius_range))
        self.slice_thickness = self.cucumber_length / len(SLICES)
        radius, thickness = self.cucumber_radius, self.slice_thickness
        # The flat chord belongs to both the visible skin and collision hull.
        theta = np.linspace(0, 2*np.pi, self.cucumber_radial_segments, endpoint=False)
        yz = np.c_[radius*np.sin(theta), np.maximum(radius*np.cos(theta), -radius*self.cucumber_flat_chord)]
        self.cucumber_area = float(abs(np.sum(yz[:,0]*np.roll(yz[:,1],-1)-yz[:,1]*np.roll(yz[:,0],-1)))/2)
        verts = np.array([[x,y,z] for x in (-thickness/2, thickness/2) for y,z in yz])
        mass = self.cucumber_area*thickness*950
        ET.SubElement(self.model.asset, 'mesh', name='cucumber_section_mesh', vertex=v(verts.ravel()))
        ET.SubElement(self.model.asset, 'material', name='cucumber_skin_material', rgba='.055 .22 .025 1', specular='.35', shininess='.3')
        for i, name in enumerate(SLICES):
            body = ET.SubElement(self.model.worldbody, 'body', name=name, pos=v([i*thickness,0,-2]))
            ET.SubElement(body, 'freejoint', name=name+'_joint')
            ET.SubElement(body, 'inertial', pos='0 0 0', mass=str(mass),
                diaginertia=v([mass*radius**2/2, mass*(3*radius**2+thickness**2)/12, mass*(3*radius**2+thickness**2)/12]))
            ET.SubElement(body, 'geom', name=name+'_skin', type='mesh', mesh='cucumber_section_mesh',
                material='cucumber_skin_material', mass=str(mass), group='1', contype='2', conaffinity='11',
                friction='1.4 .005 .0001', solref='.008 1')
            for sign in (-1,1):
                # Faces are revealed only on the exposed ends or after cutting.
                ET.SubElement(body, 'geom', name=f'{name}_flesh_{sign}', type='cylinder',
                    pos=v([sign*(thickness/2+.00006),0,0]), quat='.70710678 0 .70710678 0',
                    size=v([radius*.83,.00006]), rgba='.71 .86 .40 1', mass='0', group='1', contype='0', conaffinity='0')
                for j in range(6):
                    a=2*np.pi*j/6
                    ET.SubElement(body, 'geom', name=f'{name}_seed_{sign}_{j}', type='ellipsoid',
                        pos=v([sign*(thickness/2+.00014),radius*.39*np.sin(a),radius*.39*np.cos(a)]),
                        size='.0001 .0012 .0020', rgba='.93 .94 .69 1', group='1', mass='0', contype='0', conaffinity='0')
            ET.SubElement(body, 'site', name=name+'_grasp', pos='0 0 0', size='.002', rgba='0 0 0 0')
            if i:
                ET.SubElement(self.model.equality, 'weld', name=f'cucumber_cut{i-1}', body1=SLICES[i-1], body2=name,
                    relpose=v([thickness,0,0,1,0,0,0]), solref='.004 1')
        # Historical left/right vegetable bodies are dormant compatibility slots;
        # old source snapshots and datasets are not modified.

    def _setup_references(self):
        super()._setup_references()
        m=self.sim.model._model
        self.cucumber_bonds=[m.equality(f'cucumber_cut{i}').id for i in range(5)]
        self.ids.update({name:m.body(name).id for name in SLICES})
        for name in SLICES:
            setattr(self,name,SimpleNamespace(root_body=name,joints=[name+'_joint']))

    def configure_piece(self,name,length,texture_offset,active):
        super().configure_piece(name,length,texture_offset,False if name.startswith('vegetable') else active)

    def set_slice_pose(self,name,p,r):
        m,d=self.sim.model._model,self.sim.data._data
        j=m.joint(name+'_joint').id;qa=m.jnt_qposadr[j];va=m.jnt_dofadr[j]
        d.qpos[qa:qa+7]=np.r_[p,Rotation.from_matrix(r).as_quat()[[3,0,1,2]]]
        d.qvel[va:va+6]=0

    def _reset_internal(self):
        super()._reset_internal()
        if not self.deterministic_reset:
            # The far end of the original board forced low knife strokes toward
            # a shoulder limit and across the meat. Keep the whole cutting span
            # in the previously reachable nearer corridor.
            self.sim.model.body_pos[self.ids['vegetable_board'],0]-=.060
            self.sim.forward()
        self.cucumber_cuts=[dict(entered=False,complete=False) for _ in range(5)]
        self.cucumber_previous={}
        p=self.pose('vegetable_board')[0]+[0,0,.0165+self.cucumber_radius*.86]
        r=Rotation.from_euler('z',self.rng.uniform(-.05,.05)).as_matrix()
        for i,name in enumerate(SLICES):
            self.set_slice_pose(name,p+r@[(i-2.5)*self.slice_thickness,0,0],r)
        for side in ('left','right'):self.put('vegetable_'+side,[0,0,-2])
        self.initial_masses['vegetable']=sum(float(self.sim.model.body_mass[self.ids[n]]) for n in SLICES)
        self.update_cut_faces()
        self.instruction=('Slice the short cucumber and cut the meat. Make two sandwiches, distributing cucumber slices, meat and limited sauce in proportion to the bread sizes. Inspect the sauce before adding fillings and matching bread tops.')
        self.reset_manifest.update(version='cucumber_sandwich_v1.2',cucumber_length_m=self.cucumber_length,
            cucumber_radius_m=self.cucumber_radius,slice_count=6,slice_thickness_m=self.slice_thickness,
            poses={n:self.pose(n)[0].tolist() for n in self.ids})
        self.sim.forward()

    def update_cut_faces(self):
        m,d=self.sim.model._model,self.sim.data._data
        for i,bond in enumerate(self.cucumber_bonds):d.eq_active[bond]=not self.cucumber_cuts[i]['complete']
        for i,name in enumerate(SLICES):
            for sign in (-1,1):
                boundary=i-1 if sign<0 else i
                visible=boundary not in range(5) or self.cucumber_cuts[boundary]['complete']
                for suffix in [f'flesh_{sign}']+[f'seed_{sign}_{j}' for j in range(6)]:
                    m.geom_rgba[m.geom(name+'_'+suffix).id,3]=int(visible)

    def cutting_update(self):
        # Reuse the continuous meat cut without processing dormant lettuce slots.
        specs=self.whole_specs
        self.whole_specs={'meat':specs['meat']}
        try:super().cutting_update()
        finally:self.whole_specs=specs
        if not hasattr(self,'cucumber_cuts'):return
        kp,kr=self.pose('knife');edge=kp+kr@[0,.004,0]
        for i,state in enumerate(self.cucumber_cuts):
            if state['complete']:continue
            p,r=self.pose(SLICES[i]);local=r.T@(edge-p)
            previous=self.cucumber_previous.get(i)
            aligned=abs(kr[:,0]@r[:,0])>.995 and kr[:,2]@r[:,2]>.99
            centered=abs(local[0]-self.slice_thickness/2)<.002 and abs(local[1])<.008
            down=previous is not None and local[2]<previous[2]-1e-6
            if aligned and centered and down:
                if previous[2]>=self.cucumber_radius and local[2]<=self.cucumber_radius:state['entered']=True
                if state['entered'] and -self.cucumber_radius*.86-.002<=local[2]<=-self.cucumber_radius*.86+.0008:
                    state['complete']=True
                    self.events.append(dict(food='cucumber',boundary=i,time=float(self.sim.data.time),event='through_cut'))
                    self.update_cut_faces()
            elif not (aligned and centered):state['entered']=False
            self.cucumber_previous[i]=local.copy()
        self.cuts['vegetable']={'entered':any(c['entered'] for c in self.cucumber_cuts),
            'complete':all(c['complete'] for c in self.cucumber_cuts),'cut_x':None}

    def context(self):
        c=super().context()
        c.update(cucumber_cuts=copy.deepcopy(self.cucumber_cuts),
            cucumber_previous={str(i):p.tolist() for i,p in self.cucumber_previous.items()},
            cucumber_dimensions=[self.cucumber_length,self.cucumber_radius,self.slice_thickness,self.cucumber_area])
        return c

    def restore_context(self,c):
        base=copy.deepcopy(c)
        base['cuts']['vegetable']=dict(entered=False,complete=False,cut_x=None)
        # These compatibility bodies are always dormant. Keep their cached
        # state consistent so replay does not rebuild unchanged food meshes
        # on every frame after the cucumber's final cut.
        self.cuts['vegetable']=base['cuts']['vegetable'].copy()
        super().restore_context(base)
        self.cucumber_cuts=copy.deepcopy(c['cucumber_cuts'])
        self.cucumber_previous={int(i):np.array(p) for i,p in c['cucumber_previous'].items()}
        self.cucumber_length,self.cucumber_radius,self.slice_thickness,self.cucumber_area=c['cucumber_dimensions']
        self.cuts['vegetable']=copy.deepcopy(c['cuts']['vegetable'])
        self.initial_masses['vegetable']=sum(float(self.sim.model.body_mass[self.ids[n]]) for n in SLICES)
        self.update_cut_faces();self.sim.forward()

    def allocation_for_counts(self,counts):
        shares=np.array(self.recipe['shares']);actual=np.asarray(counts)/6
        errors=abs(actual-shares)/shares
        return dict(passed=bool(sum(counts)==6 and min(counts)>0 and np.all(errors<=.20+1e-9)),
            shares=actual.tolist(),target=shares.tolist(),relative_error=errors.tolist())

    def evaluator_status(self):
        foods=set(SLICES)|{'meat_left','meat_right','bread0','bread1','bread2','bread3'}
        graph={n:set() for n in self.ids};reverse={b:n for n,b in self.ids.items()};released=True
        m,d=self.sim.model._model,self.sim.data._data
        for c in d.contact:
            if c.dist>.001:continue
            a,b=[reverse.get(int(m.geom_bodyid[g])) for g in (c.geom1,c.geom2)]
            if a and b:graph[a].add(b);graph[b].add(a)
            names=[m.geom(int(g)).name or '' for g in (c.geom1,c.geom2)]
            if any(n.startswith('gripper0_') for n in names) and (a in foods or b in foods):released=False
        self.add_particle_support(graph)
        meals=[];used=set();meat=[];cucumber=[];sauce=[]
        for i in (0,1):
            bottom,top=f'bread{2*i}',f'bread{2*i+1}'
            bp,br=self.pose(bottom);pp=self.pose(f'plate{i}')[0]
            valid=f'plate{i}' in graph[bottom] and np.linalg.norm(bp[:2]-pp[:2])<.025 and br[2,2]>.9
            inside={bottom} if valid else set()
            for n in foods-{bottom}:
                p,r=self.pose(n);center=d.xipos[self.ids[n]];local=br.T@(center-bp)
                flat=abs(r[2,0])>.9 if n in SLICES else r[2,2]>.9
                margin=self.cucumber_radius if n in SLICES else 0
                tolerance=getattr(self,'cucumber_overhang_m',.003) if n in SLICES else .003
                if flat and abs(local[0])+margin<=.035*self.scales[i]+tolerance and abs(local[1])+margin<=.033+tolerance:
                    inside.add(n)
            supported={bottom} if valid else set()
            for _ in range(12):
                supported|={n for n in inside-supported if any(s in supported and d.xipos[self.ids[n],2]>d.xipos[self.ids[s],2]+.001 for s in graph[n])}
            slices=supported&set(SLICES);fillings=supported&{'meat_left','meat_right'}
            between=all(d.xipos[self.ids[bottom],2]<d.xipos[self.ids[n],2]<d.xipos[self.ids[top],2] for n in slices|fillings)
            meals.append(dict(assembled=bool(valid and top in supported and len(fillings)==1 and slices and between),supported=sorted(supported),cucumber_slices=len(slices)))
            meat.append(sum(float(m.body_mass[self.ids[n]]) for n in fillings))
            cucumber.append(sum(float(m.body_mass[self.ids[n]]) for n in slices))
            sauce.append(self.inventory.on_bread[bottom]);used|=supported
        allocation=allocation_metrics(self.bread_areas,meat,cucumber,sauce,self.initial_masses['meat'],self.initial_masses['vegetable'])
        for key in ('checks','measurements'):allocation[key]['cucumber']=allocation[key].pop('vegetable')
        inv=self.inventory.status();inv['inflight_ml']=getattr(self,'inflight_ml',0)
        inv['conservation_error_ml']-=inv['inflight_ml']
        inv['inventory_pass']=abs(inv['conservation_error_ml'])<1e-8 and inv['remaining_ml']>=-1e-9 and inv['spill_ml']<=.6
        cut=all(c['complete'] for c in self.cucumber_cuts) and self.cuts['meat']['complete']
        return dict(version='cucumber_sandwich_v1',success=bool(cut and used==foods and released and all(x['assembled'] for x in meals) and allocation['allocation_pass'] and inv['inventory_pass']),
            cuts=copy.deepcopy(self.cuts),cucumber_cuts=copy.deepcopy(self.cucumber_cuts),meals=meals,allocation=allocation,inventory=inv,released=released,all_food_used=used==foods)
