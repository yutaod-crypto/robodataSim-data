"""Six supplied cucumber slices: allocation without cucumber cutting."""
import numpy as np
import xml.etree.ElementTree as ET
from scipy.spatial.transform import Rotation
from .cucumber_task import CucumberSandwichTask, SLICES
from ..assets.build import v


class PrecutCucumberTask(CucumberSandwichTask):
    # Original six rounds: 12–14 mm each.
    cucumber_length_range = (.072, .084)
    cucumber_radius_range = (.01485, .0165)  # 10% wider; original thickness.
    cucumber_finger_friction = 5.0
    # Normal compliance must resolve the thin edge instead of letting the
    # closing pads penetrate millimetres and squeeze it out of the pinch.
    cucumber_finger_solref = (.004, 1.)
    cucumber_finger_solimp = (.99, .999, .0001, .5, 2.)
    # Six broad flat side faces shared by visual and collision geometry.
    cucumber_radial_segments = 6
    cucumber_flat_chord = 1.
    # Subtle circumferential grip ridges: 0.25-mm projection, 0.4-mm width.
    cucumber_ridge_height = .00025
    cucumber_ridge_width = .0004
    cucumber_ridge_offsets = (-.30, 0., .30)  # fractions of slice thickness
    # Parcels represent liquid volume, not rigid marbles underneath the meat.
    # Bread still traps them and inventory still follows physical contacts.
    sauce_support_mode = 'non_loadbearing_liquid_v1'

    def configure_piece(self,name,*args,**kwargs):
        super().configure_piece(name,*args,**kwargs)
        self.configure_sauce_support()

    def configure_sauce_support(self):
        m=self.sim.model._model
        changed=False
        for name in ('meat_left','meat_right'):
            g=m.geom(name+'_solid').id;b=int(m.geom_bodyid[g])
            if not m.geom_contype[g]:continue  # Uncut reserve stays inactive.
            liquid=self.sauce_support_mode=='non_loadbearing_liquid_v1'
            # Bit16: solid filling; bit8: sauce. Both still contact bread(bit2)
            # and the hand/table(bit1), but they do not contact each other.
            ct,ca=(16,19) if liquid else (2,11)
            changed=changed or m.geom_contype[g]!=ct or m.geom_conaffinity[g]!=ca
            m.geom_contype[g]=m.body_contype[b]=ct
            m.geom_conaffinity[g]=m.body_conaffinity[b]=ca
        return changed

    def _load_model(self):
        super()._load_model()
        # Each band is a separate convex prism. One hull of all the bands would
        # fill the grooves and erase their physical relief. They share the skin
        # material; this fine texture's tiny mass is neglected in body inertia.
        sides=self.cucumber_radial_segments
        theta=np.linspace(0,2*np.pi,sides,endpoint=False)
        radius=self.cucumber_radius+self.cucumber_ridge_height/np.cos(np.pi/sides)
        yz=np.c_[radius*np.sin(theta),radius*np.cos(theta)]
        verts=np.array([[x,y,z] for x in (-self.cucumber_ridge_width/2,self.cucumber_ridge_width/2) for y,z in yz])
        ET.SubElement(self.model.asset,'mesh',name='cucumber_grip_band_mesh',vertex=v(verts.ravel()))
        # Permit torsional friction at the finger/slice contact, as for the
        # knife handle. Without it a thin round can rotate out of the pinch.
        for name in SLICES:
            body=self.model.worldbody.find(f".//body[@name='{name}']")
            body.find(f"geom[@name='{name}_skin']").set('condim','4')
            grip_geoms=[name+'_skin']
            for i,offset in enumerate(self.cucumber_ridge_offsets):
                ridge=f'{name}_grip_band{i}'
                ET.SubElement(body,'geom',name=ridge,type='mesh',mesh='cucumber_grip_band_mesh',
                    pos=v([offset*self.slice_thickness,0,0]),material='cucumber_skin_material',
                    mass='0',group='1',contype='2',conaffinity='11',condim='4',
                    friction='1.4 .005 .0001',solref='.008 1')
                grip_geoms.append(ridge)
            # Increase edge grip from the previous 3.2 to 5.0.
            # Explicit pairs leave cucumber/board and cucumber/bread friction
            # unchanged. Use the validated stiff normal response for this edge.
            for geom in grip_geoms:
                for finger in (1, 2):
                    ET.SubElement(self.model.contact, 'pair', name=f'{geom}_finger{finger}_grip',
                        geom1=geom, geom2=f'gripper0_right_finger{finger}_pad_collision',
                        condim='4', friction=f'{self.cucumber_finger_friction} {self.cucumber_finger_friction} .05 .0001 .0001',
                        solref=v(self.cucumber_finger_solref), solimp=v(self.cucumber_finger_solimp))

    def model_xml(self):
        # The runtime option lives in auxiliary context. Reserve particle geoms
        # overlap before their masks are restored; keep compilation at zero.
        import xml.etree.ElementTree as ET
        root=ET.fromstring(super().model_xml())
        root.find('option').set('noslip_iterations','0')
        if self.sauce_support_mode=='non_loadbearing_liquid_v1':
            for g in root.iter('geom'):
                if g.get('name') in ('meat_left_solid','meat_right_solid'):
                    g.set('contype','16');g.set('conaffinity','19')
        return ET.tostring(root,encoding='unicode')

    def _reset_internal(self):
        self.sauce_support_mode='non_loadbearing_liquid_v1'
        super()._reset_internal()
        self.configure_sauce_support()
        self.cut_detector_version='v2_directional_crossing'
        self.cucumber_overhang_m=.008
        self.cucumber_cuts=[dict(entered=False,complete=True,supplied_precut=True) for _ in range(5)]
        self.cuts['vegetable']=dict(entered=False,complete=True,cut_x=None)
        self.update_cut_faces()
        board=self.pose('vegetable_board')[0]
        # Spaced flat rounds: 65-mm pitch leaves room for the finger pads.
        slots=self.rng.permutation(6)
        for name,slot in zip(SLICES,slots):
            xy=np.array([(slot//3-.5)*.065,(slot%3-1)*.065])+self.rng.uniform(-.002,.002,2)
            yaw=float(self.rng.uniform(-np.pi,np.pi))
            r=Rotation.from_euler('z',yaw).as_matrix()@Rotation.from_euler('y',-np.pi/2).as_matrix()
            self.set_slice_pose(name,board+[*xy,.0165+self.slice_thickness/2+.0003],r)
        self.sim.forward()
        self.instruction=('Make two sandwiches. Distribute the six ready-cut cucumber slices, meat and limited sauce in proportion to the bread sizes. Cut only the meat. Inspect the sauce and add matching bread tops.')
        self.reset_manifest.update(version='precut_cucumber_sandwich_v9_liquid_support',sauce_support_mode=self.sauce_support_mode,cucumber_radial_segments=self.cucumber_radial_segments,finger_skin_sliding_friction=self.cucumber_finger_friction,finger_skin_solref=list(self.cucumber_finger_solref),finger_skin_solimp=list(self.cucumber_finger_solimp),cucumber_grip_ridges=self.ridge_spec(),cucumber_preparation='six supplied separate flat slices; no cucumber knife action',slice_slots=slots.tolist(),poses={n:self.pose(n)[0].tolist() for n in self.ids})

    def ridge_spec(self):
        return dict(height_m=self.cucumber_ridge_height,width_m=self.cucumber_ridge_width,
                    thickness_offsets=list(self.cucumber_ridge_offsets))

    def context(self):
        c=super().context();c['cucumber_preparation']='supplied_precut'
        c['precut_layout_slots']=self.reset_manifest['slice_slots']
        c['cut_detector_version']=self.cut_detector_version
        c['cucumber_overhang_m']=self.cucumber_overhang_m
        c['contact_noslip_iterations']=int(self.sim.model._model.opt.noslip_iterations)
        c['cucumber_contact_dimension']=int(self.sim.model._model.geom_condim[self.sim.model._model.geom('cucumber0_skin').id])
        c['cucumber_radial_segments']=self.cucumber_radial_segments
        c['cucumber_flat_chord']=self.cucumber_flat_chord
        c['cucumber_grip_ridges']=self.ridge_spec()
        c['sauce_support_mode']=self.sauce_support_mode
        return c

    def restore_context(self,c,*,solve_contact_forces=True):
        # Historical recordings keep their original load-bearing parcels.
        self.sauce_support_mode=c.get('sauce_support_mode','rigid_parcels_v1')
        # Older recordings retain the original velocity-threshold detector.
        self.cut_detector_version=c.get('cut_detector_version','v1')
        self.cucumber_overhang_m=c.get('cucumber_overhang_m',.003)
        self.cucumber_radial_segments=int(c.get('cucumber_radial_segments',32))
        self.cucumber_flat_chord=float(c.get('cucumber_flat_chord',.86))
        ridges=c.get('cucumber_grip_ridges',{})
        self.cucumber_ridge_height=float(ridges.get('height_m',0.))
        self.cucumber_ridge_width=float(ridges.get('width_m',0.))
        self.cucumber_ridge_offsets=tuple(ridges.get('thickness_offsets',()))
        # Restore dormant particle collision masks before enabling post-processing.
        self.sim.model._model.opt.noslip_iterations=0
        super().restore_context(c)
        if self.configure_sauce_support():self.sim.forward()
        iterations=int(c.get('contact_noslip_iterations',0))
        if iterations:
            self.sim.model._model.opt.noslip_iterations=iterations
            if solve_contact_forces:self.sim.forward()
        if 'precut_layout_slots' in c:self.reset_manifest['slice_slots']=list(c['precut_layout_slots'])

    def cutting_update(self):
        if getattr(self,'cut_detector_version','v1')=='v1':
            return super().cutting_update()
        # Detect a downward plane crossing, even during slow fine positioning.
        # The old 1-micrometre-per-physics-step threshold could miss the top
        # surface entirely; alignment and full-depth requirements stay intact.
        state=self.cuts['meat']
        if state['complete']:return
        kp,kr=self.pose('knife');p,r=self.pose('meat_left')
        local=r.T@(kp+kr@[0,.004,0]-p);previous=self.previous_local.get('meat')
        spec=self.whole_specs['meat']
        aligned=abs(kr[:,0]@r[:,0])>.995 and kr[:,2]@r[:,2]>.99 and abs(local[1])<.014
        inside=abs(local[0])<spec[0]*.30
        down=previous is not None and local[2]<previous[2]-1e-10
        if aligned and inside and down:
            if not state['entered'] and previous[2]>=spec[2] and local[2]<=spec[2]:
                state.update(entered=True,cut_x=float(local[0]))
            if state['entered'] and abs(local[0]-state['cut_x'])<.002 and -.002<=local[2]<=.0008:
                self.split('meat',state['cut_x'])
        if state['entered'] and not state['complete'] and (not aligned or abs(local[0]-state['cut_x'])>=.002):
            state.update(entered=False,cut_x=None)
        self.previous_local['meat']=local.copy()

    def evaluator_status(self):
        result=super().evaluator_status()
        result.update(version='precut_cucumber_supported_overhang_v2' if self.cucumber_overhang_m>.003 else 'precut_cucumber_sandwich_v1',cucumber_overhang_m=self.cucumber_overhang_m,cucumber_preparation='supplied_precut',required_robot_cuts=['meat'])
        return result
