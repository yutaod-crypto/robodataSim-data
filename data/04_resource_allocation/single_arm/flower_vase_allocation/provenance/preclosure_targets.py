"""Preserve recorded OSC pose targets after a bounded pre-closure pause trim."""
from pathlib import Path
import shutil
import numpy as np
from precontact_plan import tool_poses,scene_coordinates,precontact_plan

def run_targets(a,base):
    Parent=base.Episode
    class TargetEpisode(Parent):
        def __init__(self,task,number):
            super().__init__(task,number);self.tracking={};e=self.make()
            try:
                self.positions,self.rotations=tool_poses(e,self.states);self.scene=scene_coordinates(e,self.states)
                if self.kind=='osc':
                    c,model,probe,site=base.osc.setup(e)
                    assert c.position_limits is None and c.orientation_limits is None and c.use_ori
                    positions=[];rotations=[]
                    for pos,rot,action in zip(self.positions,self.rotations,self.actions):
                        c.ref_pos=pos;c.ref_ori_mat=rot
                        delta=c.scale_action(action[:6])
                        gp=c.compute_goal_pos(delta[:3]);gr=c.compute_goal_ori(delta[3:])
                        if c.input_ref_frame=='base':gp=c.origin_pos+c.origin_ori@gp;gr=c.origin_ori@gr
                        positions.append(gp.copy());rotations.append(gr.copy())
                    self.goal_positions=np.asarray(positions);self.goal_rotations=np.asarray(rotations)
                    # Check the analytical path against the actual controller
                    # after independently restoring recorded states.
                    for i in sorted(set([0,len(self.actions)//2,len(self.actions)-1])):
                        e.sim.set_state_from_flattened(self.states[i]);e.sim.forward();c.update(force=True);c.set_goal(self.actions[i,:6])
                        gp=c.goal_pos.copy();gr=c.goal_ori.copy()
                        if c.input_ref_frame=='base':gp=c.origin_pos+c.origin_ori@gp;gr=c.origin_ori@gr
                        np.testing.assert_allclose(gp,self.goal_positions[i],atol=1e-6,rtol=0)
                        np.testing.assert_allclose(gr,self.goal_rotations[i],atol=1e-6,rtol=0)
            finally:e.close()
        def candidate_action(self,e,source_index,output_index):
            if self.kind!='osc' or source_index==output_index:return super().candidate_action(e,source_index,output_index)
            if id(e) not in self.tracking:self.tracking[id(e)]=base.osc.setup(e)
            c,m,probe,site=self.tracking[id(e)]
            raw=base.osc.delta_action(e,c,m,probe,site,self.goal_positions[source_index],self.goal_rotations[source_index])
            return np.r_[raw,self.actions[source_index,-1]]
    base.Episode=TargetEpisode
    ep=TargetEpisode(a.task,a.episode);original_save=base.save
    def planner(actions,phases,stationary,contacts):
        return precontact_plan(actions,phases,ep.positions,ep.rotations,contacts,ep.scene)
    def provenance_save(path,value):
        if value.get('profile')=='original_commands_stationary_pause_trim_v2':
            value['profile']='original_pose_targets_preclosure_wait_v5'
            value['original_pose_target_controller_check_passed']=True
            value['action_semantics']='Original joint goals; OSC deltas retarget the original absolute pose goals after the first removed wait frame.'
        original_save(path,value)
    base.plan=planner;base.save=provenance_save
    try:base.run(a)
    finally:
        if a.out.exists():
            for name in ['preclosure_targets.py','precontact_plan.py']:shutil.copy2(Path(__file__).with_name(name),a.out/name)

if __name__=='__main__':
    import argparse,conservative_episode as base
    p=argparse.ArgumentParser();p.add_argument('--task',required=True);p.add_argument('--episode',type=int,required=True);p.add_argument('--out',type=Path,required=True)
    run_targets(p.parse_args(),base)
