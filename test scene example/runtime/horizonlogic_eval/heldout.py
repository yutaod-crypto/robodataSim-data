"""Native environments for all 200 published single-arm starts.

Everything in info/context is trusted-evaluator metadata, never policy input.
No trajectories, collection helpers, checkpoints, or author paths are required.
"""
import copy
import importlib
import json
from pathlib import Path
import time

import mujoco
import numpy as np

from .scene import CAMERAS, ROBOT_JOINTS, PACKAGE

REPOSITORY = PACKAGE.parent

def api_modules(root):
    # The editable runtime lives beside the published evaluation/scoring modules.
    import sys
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from evaluation import load_initial_state
    return load_initial_state


def make_native(task, config, context):
    seed=config['seed']
    kw=dict(seed=seed, initialization_noise=None, ignore_done=True,
            has_renderer=False, has_offscreen_renderer=False, use_camera_obs=False)
    initial=context.get('frame_zero_context', context.get('initial_context'))
    package='custom_tasks.'+task
    source=PACKAGE/'runtime/custom_tasks'/task
    if config.get('snapshot'):
        package='custom_tasks._snapshots.'+config['snapshot']
        source=PACKAGE/'runtime/custom_tasks/_snapshots'/config['snapshot']
    def cls(module,name):return getattr(importlib.import_module(package+'.'+module),name)
    if task=='battery_orientation':
        kw.pop('initialization_noise')
        return cls('envs.task01_battery_orientation','BatteryOrientationClosure')(**kw)
    if task=='dishwasher':return cls('envs.capacity','DishwasherCapacityLoading')(**kw)
    if task=='delivery_box':return cls('v2.envs.packing','DeliveryBoxPackingV2')(**kw)
    if task=='filter_installation':return cls('envs.installation','FilterInstallation')(control_mode='joint',**kw)
    if task=='purse_memory':return cls('envs.memory','PurseMemoryRecall')(control_mode='joint',**kw)
    if task=='mapping_memory':return cls('envs.mapping','DrawerMappingMemory')(control_mode='joint',**kw)
    if task=='label_memory':return cls('envs.label','HiddenLabelSorting')(**kw)
    if task=='fridge_memory':return cls('envs.scene','FridgeMemoryScene')(hard_reset=False,**kw)
    if task=='water_recovery':return cls('envs.recovery','WaterBottleRecovery')(branch=config['branch'],**kw)
    if task=='table_setting':
        from custom_tasks.table_setting.envs.setting import TableSettingBranches
        return TableSettingBranches(episode_spec=initial,asset_root=source/'assets',**kw)
    if task=='connector_recovery':
        from custom_tasks.connector_recovery.envs.scene import ConnectorRecoveryDesign
        return ConnectorRecoveryDesign(condition=initial['condition'],asset_root=source/'assets',**kw)
    if task=='individual_packaging':
        from custom_tasks.individual_packaging.assets import objects
        from custom_tasks.individual_packaging.envs.packaging import IndividualPackaging
        objects.ASSET_ROOT=source/'assets'
        return IndividualPackaging(**kw)
    if task=='bench_assembly':return cls('envs.bench','BenchAssembly')(variant=config['variant'],**kw)
    if task=='shelf_assembly':return cls('envs.scene','ShelfAssembly')(root_override=source,**kw)
    if task=='picture_frame_assembly':return cls('envs.scene','PictureFrameAssembly')(root_override=source,**kw)
    if task=='lunchbox_cleanup':
        from custom_tasks.lunchbox_cleanup.envs.scene import LunchboxCleanupScene
        return LunchboxCleanupScene(condition=config['condition'],asset_root=source,randomize_waste=True,hard_reset=False,**kw)
    if task=='boba_tea_allocation':return cls('envs.allocation','BobaTeaAllocation')(**kw)
    if task=='burger_allocation':
        objects=importlib.import_module(package+'.assets.objects')
        # Recorded factory used canonical burger geometry with frozen environment code.
        objects.__file__=str(PACKAGE/'runtime/custom_tasks/burger_allocation/assets/objects.py')
        return cls('envs.precut_cucumber_task','PrecutCucumberTask')(size_case=config['size_case'],**kw)
    if task=='flower_vase_allocation':return cls('envs.scene','FlowerVaseAllocation')(asset_root=source/'assets',**kw)
    if task=='pizza_allocation':return cls('envs.scene','PizzaAllocation')(asset_root=source/'assets',**kw)
    raise ValueError(task)


def restore_context(env,task,context,arrays):
    initial=copy.deepcopy(context.get('frame_zero_context',context.get('initial_context')))
    if task=='burger_allocation':env.restore_context(initial)
    elif task=='fridge_memory':
        from custom_tasks.fridge_memory.envs.metrics import FridgeHistory
        env.original_slots={n:initial[n] for n in ('milk','juice','yogurt')}
        env.history=FridgeHistory(env,copy.deepcopy(context['history_context']))
    elif task=='lunchbox_cleanup':
        from custom_tasks.lunchbox_cleanup.envs.metrics import LunchboxHistory
        env.active_scraps=copy.deepcopy(context['history_context']['active_scraps'])
        env.history=LunchboxHistory(env,copy.deepcopy(context['history_context']))
        env.sim.model._model.geom_rgba[env.history.stain_ids,3]=arrays['stain_alpha']
    elif initial is not None:env.restore_episode_context(initial)


def json_value(value):
    return json.loads(json.dumps(value,default=lambda x:x.tolist() if isinstance(x,np.ndarray) else x.item()))


class HeldoutScene:
    """Official selected single-arm starts, native controllers and published scoring.

    `render=False` is for host diagnostics only. Normal policy observations use
    three separate CHW float32 RGB images in [0,1], and 9-D joint/finger state.
    The wrapper terminates on success, truncates at its step/wall budget, and
    does not invent a failure from an intermediate false success predicate.
    """
    def __init__(self,task,episode_index,*,root=REPOSITORY,render=True,
                 width=480,height=360,visual_profile='enhanced-light-material-v1',
                 max_steps=None,max_wall_seconds=None):
        if mujoco.__version__!='3.9.0':raise RuntimeError('Requires mujoco==3.9.0')
        self.root=Path(root).resolve();self.loader=api_modules(self.root)
        self.record=self.loader.get_record(task,episode_index,self.root)
        registry=json.loads(Path(__file__).with_name('constructors.json').read_text())
        self.config=registry[f'{task}/{episode_index}'];self.task=task
        self.arrays,self.context=self.loader.read_inputs(self.record,self.root)
        self.xml=self.loader.resolved_xml(self.record,self.root)
        self.max_steps=self.config['max_control_steps'] if max_steps is None else max_steps
        self.max_wall_seconds=self.config['max_wall_seconds'] if max_wall_seconds is None else max_wall_seconds
        if isinstance(self.max_steps,bool) or not isinstance(self.max_steps,int) or self.max_steps<1:raise ValueError('Invalid step limit')
        if not np.isfinite(self.max_wall_seconds) or self.max_wall_seconds<=0:raise ValueError('Invalid wall limit')
        if visual_profile not in ('original','enhanced-light-material-v1'):raise ValueError('Unknown visual profile')
        self.visual_profile=visual_profile;self.render_enabled=render;self.width=width;self.height=height
        self.env=None;self.renderer=None;self.closed=False
        self.defaults=json.loads((self.root/'evaluation/defaults.json').read_text())
        self.profile=self.defaults['tasks'][task]
        self.instruction=json.loads(Path(__file__).with_name('instructions.json').read_text())[task]
        try:self.reset()
        except BaseException:self.close();raise

    def reset(self):
        if self.closed:raise RuntimeError('Scene is closed')
        if self.renderer:self.renderer.close();self.renderer=None
        if self.env:self.env.close()
        e=self.env=make_native(self.task,self.config,copy.deepcopy(self.context))
        e.reset();e.reset_from_xml_string(self.xml);e.sim.reset()
        e.sim.set_state_from_flattened(self.arrays['state']);e.sim.forward()
        restore_context(e,self.task,self.context,self.arrays)
        for robot in e.robots:
            for controller in robot.composite_controller.part_controllers.values():controller.update(force=True)
            robot.composite_controller.reset()
        np.testing.assert_allclose(e.sim.get_state().flatten(),self.arrays['state'],atol=1e-8,rtol=0)
        if e.action_dim!=self.config['action_dimension']:raise RuntimeError('Action dimension mismatch')
        if self.profile=='supported_placement_v2':
            from evaluation.supported_placement_v2.placement_rules_v2 import apply
            apply(e,self.task,self.profile)
            self.instruction=e.evaluation_instruction
        elif self.profile in ('mapping_free_choice_v1','fridge_contact_v3','surface_placement_v3'):
            from evaluation import configure
            configure(e,self.task,profile=self.profile)
            self.instruction=e.evaluation_instruction
        elif self.profile=='battery_main_axis_v2':
            from evaluation.battery_main_axis_v2 import apply
            apply(e);self.instruction=e.evaluation_instruction
        elif self.profile!='original':raise ValueError(self.profile)
        m=e.sim.model._model
        if self.visual_profile!='original':
            m.light_ambient[:]=.28;m.light_diffuse[:]=.75
            # Material/light only: no geometry, contacts, masses or reset changes.
            for i in range(m.nmat):m.mat_shininess[i]=.15
        self.joints=[m.joint(n).id for n in ROBOT_JOINTS]
        self.qpos=m.jnt_qposadr[self.joints];self.qvel=m.jnt_dofadr[self.joints]
        if self.render_enabled:
            m.vis.global_.offwidth=max(m.vis.global_.offwidth,self.width)
            m.vis.global_.offheight=max(m.vis.global_.offheight,self.height)
            self.renderer=mujoco.Renderer(m,height=self.height,width=self.width)
        self.steps=0;self.finished=False;self.started=None
        return self.observation(),self.info('reset')

    def observation(self):
        if self.closed:raise RuntimeError('Scene is closed')
        d=self.env.sim.data._data
        if self.profile=='mapping_free_choice_v1':self.instruction=self.env.instruction()
        obs={'task':self.instruction,'observation.state':d.qpos[self.qpos].astype(np.float32).copy(),
             'observation.velocity':d.qvel[self.qvel].astype(np.float32).copy()}
        if self.renderer:
            option=mujoco.MjvOption();option.geomgroup[0]=0
            for camera in CAMERAS:
                self.renderer.update_scene(d,camera=camera,scene_option=option)
                obs['observation.images.'+camera]=self.renderer.render().transpose(2,0,1).astype(np.float32)/255.
        return obs

    def info(self,reason):
        return dict(task=self.task,episode_index=self.record['episode_index'],steps=self.steps,
                    success=bool(self.env._check_success()),termination_reason=reason,
                    scoring_protocol=self.defaults['protocol'],scoring_profile=self.profile,
                    visual_profile=self.visual_profile,control_fps=20,
                    max_control_steps=self.max_steps,max_wall_seconds=self.max_wall_seconds)

    def start(self):
        """Call immediately before the first policy inference, after setup/model loading."""
        if self.started is None:self.started=time.monotonic()

    def step(self,action):
        if self.closed or self.finished:raise RuntimeError('Episode closed/finished; reset before further actions')
        a=np.asarray(action,dtype=float)
        if a.shape!=(self.config['action_dimension'],) or not np.isfinite(a).all():raise ValueError('Invalid native action')
        self.start()
        if time.monotonic()-self.started>=self.max_wall_seconds:
            self.finished=True;info=self.info('wall_timeout');info['success']=False
            return self.observation(),0.,False,True,info
        self.env.step(a);self.steps+=1
        if not np.isfinite(self.env.sim.get_state().flatten()).all():raise RuntimeError('Nonfinite simulator state')
        late=time.monotonic()-self.started>=self.max_wall_seconds
        success=bool(self.env._check_success()) and not late
        truncated=late or (self.steps>=self.max_steps and not success)
        reason='wall_timeout' if late else 'success' if success else 'step_budget' if truncated else 'running'
        self.finished=success or truncated;info=self.info(reason);info['success']=success
        return self.observation(),float(success),success,truncated,info

    def close(self):
        if self.renderer:self.renderer.close();self.renderer=None
        if self.env:self.env.close();self.env=None
        self.closed=True
    def __enter__(self):return self
    def __exit__(self,*args):self.close()
