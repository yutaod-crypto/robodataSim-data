"""Trusted reset from the public package only; no collection code or demonstrations."""
import copy,hashlib,json,sys,xml.etree.ElementTree as ET
from pathlib import Path
import numpy as np,mujoco
from run_policy import REPOSITORY,PACKAGE,REGISTRY,MAX_STEPS
sys.path.insert(0,str(REPOSITORY/'test scene example/runtime'))
sys.path.insert(0,str(REPOSITORY))
from horizonlogic_eval.heldout import HeldoutScene,restore_context
PHYSICAL=('body_mass','body_inertia','body_pos','body_quat','geom_size','geom_pos','geom_quat','geom_friction','geom_contype','geom_conaffinity','jnt_range','dof_damping','actuator_gainprm','actuator_biasprm')

def task_spec(task):return {'task':task,'proposed_max_control_steps':MAX_STEPS}

def make_scene(task,start,**unused):
    name=task['task'];ep=int(start)
    wrapper=HeldoutScene(name,ep,root=REPOSITORY,render=False,visual_profile='original')
    e=wrapper.env
    try:
        index=json.loads((PACKAGE/'scenes/index.json').read_text())
        visual=index['episodes'][f'{name}/{ep}']
        if 'file' in visual:
            path=PACKAGE/visual['file'];assert hashlib.sha256(path.read_bytes()).hexdigest()==visual['sha256']
            tree=ET.parse(path)
            assets={**wrapper.loader.manifest(REPOSITORY)['assets'],**index['extra_assets']}
            for el in tree.iter():
                if 'file' not in el.attrib:continue
                p=(path.parent/el.get('file')).resolve();rel=str(p.relative_to(REPOSITORY))
                assert rel in assets and hashlib.sha256(p.read_bytes()).hexdigest()==assets[rel]
                el.set('file',str(p))
            xml=ET.tostring(tree.getroot(),encoding='unicode')
            enhanced=mujoco.MjModel.from_xml_string(xml)
            for key in visual['physics_arrays']:np.testing.assert_array_equal(getattr(e.sim.model._model,key),getattr(enhanced,key),err_msg=key)
            del enhanced
            e.reset_from_xml_string(xml);e.sim.reset();e.sim.set_state_from_flattened(wrapper.arrays['state']);e.sim.forward()
            restore_context(e,name,wrapper.context,wrapper.arrays)
            if hasattr(e, 'evaluation_after_restore'):e.evaluation_after_restore()
            # Reapply wrappers after model reload; published scoring only.
            from evaluation import configure
            if not hasattr(e,'evaluation_scoring_profile'):configure(e,name,profile=wrapper.profile)
            for robot in e.robots:
                for controller in robot.composite_controller.part_controllers.values():controller.update(force=True)
                robot.composite_controller.reset()
            e.validation_visual_profile='enhanced-label-frozen-v1' if name=='label_memory' else 'enhanced-amp-frozen-v1'
        else:
            m=e.sim.model._model
            m.vis.headlight.ambient[:]=[.35,.35,.35];m.vis.headlight.diffuse[:]=[.70,.70,.70];m.vis.headlight.specular[:]=[.12,.12,.12]
            for i in range(m.nlight):m.light_ambient[i]=[.10]*3;m.light_diffuse[i]=[.65]*3;m.light_specular[i]=[.12]*3
            for i in range(m.ngeom):
                if (m.geom(i).name or '').startswith('table') and m.geom_matid[i]>=0:
                    mat=m.geom_matid[i];m.mat_specular[mat]=.12;m.mat_shininess[mat]=.15;m.mat_reflectance[mat]=.03
            e.validation_visual_profile=visual['procedural']
        m=e.sim.model._model;before={k:np.array(getattr(m,k)).copy() for k in PHYSICAL}
        r=e.robots[0];ctrl=r.composite_controller.part_controllers['right'];e.validation_native_controller=ctrl.name
        if ctrl.name!='JOINT_POSITION' or ctrl.input_type!='absolute':
            cfg=dict(type='BASIC',body_parts=dict(right=dict(type='JOINT_POSITION',input_type='absolute',input_max=4.,input_min=-4.,output_max=4.,output_min=-4.,kp=150,damping_ratio=1,impedance_mode='fixed',interpolation=None,ramp_ratio=.2,gripper=dict(type='GRIP'))))
            r.composite_controller_config=cfg;r.part_controller_config=copy.deepcopy(cfg['body_parts']);r._load_controller();r.composite_controller.reset()
            from robosuite.utils.buffers import DeltaBuffer
            r.recent_actions=DeltaBuffer(dim=r.action_dim);e._action_dim=sum(x.action_dim for x in e.robots)
        assert e.action_dim==8
        assert all(np.array_equal(v,getattr(m,k)) for k,v in before.items())
        np.testing.assert_array_equal(e.sim.get_state().flatten(),wrapper.arrays['state'])
        e.validation_physics_unchanged=True;e.evaluation_scoring_profile=wrapper.profile
        return e
    except BaseException:e.close();raise
