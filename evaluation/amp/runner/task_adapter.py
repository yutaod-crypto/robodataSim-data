"""Portable AMP single-arm bridge; exact label-memory campaign specialization."""
from pathlib import Path
import os,json,signal
import numpy as np
import horizon_adapter as base
from run_policy import TASK,EPISODE,MAX_STEPS,EFFORT,CONFIG
from sensor_rendering import SensorRenderer
from action_journal import ActionJournal,complete_action_before_shutdown,shutdown_handler
from public_cues import install_wire_hook

def clean(value):return json.loads(json.dumps(value,default=lambda x:x.tolist() if hasattr(x,'tolist') else x.item()))
def context(e):
    if hasattr(e,'export_episode_context'):return clean(e.export_episode_context())
    if hasattr(e,'export_context'):return clean(e.export_context())
    if hasattr(e,'history') and hasattr(e.history,'export'):return clean(e.history.export())
    if hasattr(e,'history') and hasattr(e.history,'status'):return clean(e.history.status())
    return {}
def scoring_conditions(e):
    if hasattr(e,'evaluator_status'):return clean(e.evaluator_status())
    if hasattr(e,'history') and hasattr(e.history,'status'):return clean(e.history.status())
    return {'success':bool(e._check_success())}

class RepairAdapter(base.HorizonAdapter):
    visual_profile='enhanced';scoring_profile=None
    def __init__(self):
        self.writers={};self.action_journal=None;self.failure_event=None
        super().__init__()
    def load(self,task):
        if self.env is not None:return
        self.failure_event=None;super().load(task)
        self.renderer=SensorRenderer(self.renderer,self.m)
    def reset(self,episode):
        if episode!=EPISODE:raise ValueError('Selected reset mismatch')
        self.close();self.load(TASK)
    def horizon(self):return MAX_STEPS
    def public_instruction(self):
        from descriptions import load
        return load(TASK)
    def tasks(self):return [dict(name=TASK,instruction=self.public_instruction(),episode_length_s=MAX_STEPS*.05,attributes=['horizonlogic','heldout','enhanced'])]
    def observe(self):
        frame=super().observe();frame.public_instruction=self.public_instruction();return frame
    def record(self):
        folder=os.environ.get('AMP_VALIDATION_OUTPUT')
        if not folder or self.env is None:return
        import cv2
        frame=self.observe();path=Path(folder)/'videos';path.mkdir(parents=True,exist_ok=True)
        for name,cam in frame.cameras.items():
            if name not in self.writers:
                self.writers[name]=cv2.VideoWriter(str(path/(name+'.mp4')),cv2.VideoWriter_fourcc(*'mp4v'),5,(800,512));assert self.writers[name].isOpened()
            self.writers[name].write(cv2.cvtColor(cam.rgb,cv2.COLOR_RGB2BGR))
    def save_metrics(self):
        folder=os.environ.get('AMP_VALIDATION_OUTPUT')
        if not folder or self.env is None:return
        p=Path(folder)/'simulator_final.json';tmp=p.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(task=TASK,episode=EPISODE,steps=self.steps,task_success=self.success()[0],conditions=scoring_conditions(self.env),early_failure=self.failure_event,scoring_profile=self.env.evaluation_scoring_profile,visual_profile=self.env.validation_visual_profile,reasoning=EFFORT),indent=2)+'\n');tmp.replace(p)
    def apply(self,action):
        if self.steps>=MAX_STEPS:raise RuntimeError('Control-step budget reached')
        with complete_action_before_shutdown():
            folder=os.environ.get('AMP_VALIDATION_OUTPUT')
            if folder and self.action_journal is None:self.action_journal=ActionJournal(folder,self.d.qpos[self.ids],state=self.env.sim.get_state().flatten(),context=context(self.env))
            super().apply(action)
            if TASK=='label_memory' and self.failure_event is None:
                from off_table import detect
                self.failure_event=detect(self.env,self.steps)
            if self.action_journal:self.action_journal.append(self.steps,action,self.d.qpos[self.ids],state=self.env.sim.get_state().flatten(),context=context(self.env))
        if self.steps%4==0:self.record()
        if self.steps%20==0:self.save_metrics()
    def ended(self):return self.failure_event is not None
    def success(self):return (False,0.) if self.failure_event else super().success()
    def close(self):
        if self.action_journal:self.action_journal.close();self.action_journal=None
        if self.env is not None:
            self.record();self.save_metrics()
            if os.environ.get('AMP_VALIDATION_OUTPUT'):np.savez_compressed(Path(os.environ['AMP_VALIDATION_OUTPUT'])/'terminal_state.npz',state=self.env.sim.get_state().flatten())
        for w in self.writers.values():w.release()
        self.writers={};super().close()
    def provenance(self):return dict(benchmark='HorizonLogic',stage='heldout',episode=EPISODE,reasoning=EFFORT,visual_profile=self.env.validation_visual_profile,scoring_profile=self.env.evaluation_scoring_profile,cameras=[800,512],control_hz=20,expert_actions_accessed=False)

if __name__=='__main__':
    install_wire_hook();signal.signal(signal.SIGTERM,shutdown_handler);signal.signal(signal.SIGINT,shutdown_handler)
    base.HorizonAdapter=RepairAdapter;base.main()
