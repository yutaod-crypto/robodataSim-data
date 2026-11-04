"""Approved recovery revisions; optional fresh execution records for final QA."""
import argparse
import json
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

os.environ.setdefault('MUJOCO_GL', 'egl')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')
import h5py
import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def lamp(out):
    from benchmark.environments.table_edge_lamp_dynamics import EdgeLamp
    from scripts.run_table_edge_lamp import Motion
    source = ROOT / 'outputs/portable/22.table_edge_lamp_direct'
    old = mujoco.MjModel.from_xml_path(str(source / 'scenes/demo_3.xml'))
    jid = old.joint('lamp_free').id; qa = old.jnt_qposadr[jid]
    with h5py.File(source / 'data/successes.hdf5', 'r') as h:
        pose = h['data/demo_3/privileged/states'][20, 1+qa:1+qa+7]
    e = EdgeLamp(out / 'assets', required_turns=10.)
    j = e.m.joint('lamp_free').id; q = e.m.jnt_qposadr[j]; v = e.m.jnt_dofadr[j]
    e.d.qpos[q:q+7] = pose; e.d.qvel[v:v+6] = 0.
    root = ET.fromstring(e.xml); b = root.find(".//body[@name='lamp']")
    b.set('pos', ' '.join(map(str, pose[:3]))); b.set('quat', ' '.join(map(str, pose[3:])))
    e.xml = ET.tostring(root, encoding='unicode')
    mujoco.mj_forward(e.m, e.d); e.ikd.qpos[:] = e.d.qpos
    motion = Motion(e, out); failure = None
    try:
        motion.run(None)
    except Exception as ex:
        import traceback
        traceback.print_exc(); failure = repr(ex)
    finally:
        motion.save(failure); e.close()
    notes = json.loads((out/'preview_notes.json').read_text())
    notes['revision'] = dict(id='C22-1', initial_lamp_pose=pose.tolist(),
        source='Sealed demo_3 settled supported lamp pose at 1.0 s; set once before recording',
        unchanged='geometry, screw opening, roles, force-test feedback and local continuation', full_qa=False)
    notes['condition']['only_initial_screw_hinge_and_slide_changed'] = False
    (out/'preview_notes.json').write_text(json.dumps(notes, ensure_ascii=False, indent=2))
    if failure:
        raise RuntimeError(failure)


def candy(out, seed, surface_seed, strength, resume=None, resume_at_count=False, resume_before_pour=False,
          record_execution=False, entry_clearance=0.):
    from benchmark.environments.candy_portioning import CandyPortioning, build_scene
    from benchmark.environments.branch_bookshelf import Bookshelf
    from scripts.collect_candy_air_assist_six import Motion
    snapshot=out/'source_at_collection/scripts/run_recovery_diagnostics.py'
    snapshot.parent.mkdir(parents=True,exist_ok=True)
    snapshot.write_bytes(Path(__file__).read_bytes())

    def scene():
        values = list(build_scene(surface_seed=surface_seed, direct=True,
                                 right_grip_preload=.012, scoop_rest_finger_clearance=True))
        root = ET.fromstring(values[0])
        # C23-2 approved by the user: lower the side/back walls and move
        # the handle 50 mm away from the bowl. Candy and bowl planform stay.
        from scipy.spatial.transform import Rotation
        scoop=root.find(".//body[@name='scoop']")
        for geom in scoop.findall('geom'):
            name=geom.get('name','');pos=np.fromstring(geom.get('pos','0 0 0'),sep=' ')
            if name.startswith(('scoop_side','scoop_back')):
                size=np.fromstring(geom.get('size'),sep=' ')
                pos[2]=.004;size[2]=.004
                geom.set('pos',' '.join(map(str,pos)));geom.set('size',' '.join(map(str,size)))
                if geom.get('mass') and float(geom.get('mass'))>0:
                    geom.set('mass',str(float(geom.get('mass'))*8/28))
            elif name.startswith(('scoop_handle','scoop_band')):
                pos[1]-=.050;geom.set('pos',' '.join(map(str,pos)))
            elif name.startswith('scoop_neck'):
                length=float(np.hypot(.072,.015))
                quat=Rotation.from_euler('x',-np.arctan2(.015,.072)).as_quat()[[3,0,1,2]]
                geom.set('pos','0 -.079 .0115');geom.set('size',f'.010 {length/2} .004')
                geom.set('quat',' '.join(map(str,quat)))
                if geom.get('mass') and float(geom.get('mass'))>0:
                    geom.set('mass',str(.014*length/.036))
        for geom in root.find('worldbody').findall('geom'):
            name=geom.get('name','')
            if name.startswith('spoon_rest_') and not name.startswith('spoon_rest_bowl'):
                pos=np.fromstring(geom.get('pos'),sep=' ');pos[1]-=.050
                geom.set('pos',' '.join(map(str,pos)))
        values[3]['scoop'][1]=-.142
        values[4]['scoop']['approved_clearance_revision']=dict(wall_height_m=.008,handle_center_y_m=-.142)
        # Calibrate candy contacts while retaining their source friction.
        contact=root.find('contact')
        for pair in contact.findall('pair'):
            if pair.get('geom1','').startswith('candy'):
                pair.set('solref','.002 1');pair.set('solimp',f'.995 {strength} .00005')
        source_geoms=[g.get('name') for g in root.find(".//body[@name='source_tray']").iter('geom') if g.get('name','').endswith('_collision')]
        for i in range(24):
            for j in range(i+1,24):
                ET.SubElement(contact,'pair',geom1=f'candy{i:02d}_body_collision',
                    geom2=f'candy{j:02d}_body_collision',condim='4',
                    friction='.65 .65 .006 .001 .001',solref='.002 1',
                    solimp=f'.995 {strength} .00005')
            for finger in (1,2):
                for suffix in ('collision','pad_collision'):
                    ET.SubElement(contact,'pair',geom1=f'candy{i:02d}_body_collision',
                        geom2=f'gripper1_right_finger{finger}_{suffix}',condim='4',
                        friction='2.2 2.2 .015 .002 .002',solref='.003 1',
                        solimp=f'.995 {strength} .00005')
            for other in source_geoms:
                ET.SubElement(contact,'pair',geom1=f'candy{i:02d}_body_collision',geom2=other,
                    condim='4',friction='.65 .65 .006 .001 .001',solref='.002 1',solimp=f'.995 {strength} .00005')
        # The motion also limits advancement when candy contact compresses.
        values[0] = ET.tostring(root, encoding='unicode')
        return tuple(values)

    class RevisedCandy(CandyPortioning):
        def __init__(self):
            Bookshelf.__init__(self, scene)
            self.seed=1;self.surface_seed=surface_seed;self.direct=True
            self.candies=[n for n in self.objects if n.startswith('candy')]
            self.candy_body_ids=np.array([self.objects[n] for n in self.candies])
            self.candy_geoms=np.array([(self.m.geom(i).name or '').startswith('candy') for i in range(self.m.ngeom)])
            self.arm_geoms=np.full(self.m.ngeom,-1,dtype=int)
            for g in range(self.m.ngeom):
                owner=self.m.body(int(self.m.geom_bodyid[g])).name
                for a in (0,1):
                    if owner.startswith((f'robot{a}_',f'gripper{a}_')):self.arm_geoms[g]=a
            self.table_geom=self.m.geom('table_collision').id
            self.target_contact_minimum=0.;self.target_contact_worst=None
            self.interarm_contact_substeps=0;self.interarm_contact_worst=None
            self.requested_controls=[];self.executed_controls=[];self.control_modes=[]
            self.grasp_check_data=mujoco.MjData(self.m)
            self.grasp_check_fingers=[{self.m.geom(f'gripper0_right_finger{k}_{suffix}').id
                for suffix in ('collision','pad_collision')} for k in (1,2)]
            self.grasp_check_scoop=set(np.flatnonzero((self.m.geom_bodyid==self.objects['scoop'])&(self.m.geom_contype!=0)))
        def check_current_scoop_grasp(self):
            # mj_step leaves contact geometry at its last pre-integration
            # substep. Evaluate the current recorded pose in separate data,
            # matching QA without altering live solver state or warm starts.
            check=self.grasp_check_data
            check.time=self.d.time;check.qpos[:]=self.d.qpos
            check.qvel[:]=self.d.qvel;check.act[:]=self.d.act
            mujoco.mj_forward(self.m,check)
            pairs=check.contact.geom[:check.ncon]
            bilateral=all(any((a in finger and b in self.grasp_check_scoop)
                or (b in finger and a in self.grasp_check_scoop) for a,b in pairs)
                for finger in self.grasp_check_fingers)
            if bilateral:return
            distances=[float(mujoco.mj_geomDistance(self.m,check,
                self.m.geom(f'gripper0_right_finger{k}_pad_collision').id,
                self.m.geom('scoop_handle_collision').id,.02,None)) for k in (1,2)]
            if max(distances)>.00005:
                raise RuntimeError(f'Continuous scoop grasp lost at {self.d.time:.6f}: {distances}')
        def scoop_contents(self):
            # The approved longer neck can also support a candy. Count the
            # whole actual load, including contact-connected candies there.
            loaded=set(super().scoop_contents());scoop=self.objects['scoop']
            by_body={self.objects[name]:name for name in self.candies};edges=[]
            for c in self.d.contact:
                if c.dist>.0001:continue
                a,b=[int(self.m.geom_bodyid[g]) for g in c.geom]
                if a==scoop and b in by_body:loaded.add(by_body[b])
                if b==scoop and a in by_body:loaded.add(by_body[a])
                if a in by_body and b in by_body:edges.append((by_body[a],by_body[b]))
            for _ in range(len(self.candies)):
                before=len(loaded)
                for a,b in edges:
                    if a in loaded or b in loaded:loaded.update((a,b))
                if len(loaded)==before:break
            return [name for name in self.candies if name in loaded]

        def ik(self,a,p,r,iterations=15):
            if a==1 and hasattr(self,'helper_joint_target'):
                self.ikd.qpos[self.robot_q[1]]=self.helper_joint_target
                return
            # The helper's extended reach needs additional solver convergence
            # after changing the pinch orientation; physical state is untouched.
            return super().ik(a,p,r,max(iterations,60) if a==1 else iterations)

        def step_control(self, control):
            if record_execution:
                self.requested_controls.append(np.asarray(control).copy())
                self.control_modes.append(2 if getattr(self,'initial_approved_first_stroke',False)
                    else int(bool(getattr(self,'limit_stroke',False))))
                interval_controls=np.full((50,self.m.nu),np.nan)
                self.executed_controls.append(interval_controls)
            self.d.ctrl[:]=control
            if getattr(self,'limit_stroke',False):
                current=self.d.qpos[self.robot_q[0]]
                lead=.080 if getattr(self,'initial_approved_first_stroke',False) else .010
                self.d.ctrl[self.robot_act[0]]=current+np.clip(self.d.ctrl[self.robot_act[0]]-current,-lead,lead)
                if getattr(self,'stroke_stop',False):
                    self.d.ctrl[self.robot_act[0]]=self.stroke_stop_joints
            for substep in range(50):
                if record_execution:interval_controls[substep]=self.d.ctrl
                previous_time=float(self.d.time);warnings=self.d.warning.number.copy()
                mujoco.mj_step(self.m,self.d)
                if self.d.time<previous_time or np.any(self.d.warning.number>warnings):
                    raise RuntimeError(f'Physics warning or automatic reset at {previous_time:.6f} s')
                if record_execution and np.any(self.d.xpos[self.candy_body_ids,2]<.785):
                    raise RuntimeError(f'Fallen candy rejected at {self.d.time:.6f} s')
                if self.d.ncon:
                    pairs=self.d.contact.geom[:self.d.ncon]
                    mask=self.candy_geoms[pairs[:,0]]|self.candy_geoms[pairs[:,1]]
                    aa,bb=self.arm_geoms[pairs[:,0]],self.arm_geoms[pairs[:,1]]
                    collision=(aa>=0)&(bb>=0)&(aa!=bb)&(self.d.contact.dist[:self.d.ncon]<0)
                    if collision.any():
                        self.interarm_contact_substeps+=1
                        indices=np.flatnonzero(collision);k=indices[np.argmin(self.d.contact.dist[indices])]
                        if self.interarm_contact_worst is None or self.d.contact.dist[k]<self.interarm_contact_worst['distance_m']:
                            self.interarm_contact_worst=dict(time_s=float(self.d.time),distance_m=float(self.d.contact.dist[k]),geoms=[self.m.geom(g).name for g in pairs[k]])
                    if record_execution:
                        if collision.any():
                            pair=pairs[np.flatnonzero(collision)[0]]
                            raise RuntimeError(f'Inter-arm collision rejected at {self.d.time:.6f} s: {[self.m.geom(g).name for g in pair]}')
                        spilled=mask&np.any(pairs==self.table_geom,axis=1)&(self.d.contact.dist[:self.d.ncon]<0)
                        if spilled.any():
                            pair=pairs[np.flatnonzero(spilled)[0]]
                            raise RuntimeError(f'Candy spillage rejected at {self.d.time:.6f} s: {[self.m.geom(g).name for g in pair]}')
                    if mask.any():
                        ids=np.flatnonzero(mask);k=ids[np.argmin(self.d.contact.dist[ids])]
                        c=self.d.contact[k]
                        if getattr(self,'limit_stroke',False) and not getattr(self,'initial_approved_first_stroke',False) and c.dist<-.001:
                            if not getattr(self,'stroke_stop',False):
                                self.stroke_stop_joints=self.d.qpos[self.robot_q[0]].copy()
                            self.stroke_stop=True
                            # Hold the first stop configuration. Replacing it
                            # every millisecond with the moving arm position
                            # removed the restoring torque and let the arm sag.
                            self.d.ctrl[self.robot_act[0]]=self.stroke_stop_joints
                        if c.dist<self.target_contact_minimum:
                            self.target_contact_minimum=float(c.dist)
                            self.target_contact_worst=dict(time_s=float(self.d.time),geoms=[self.m.geom(g).name for g in c.geom])
            self.steps+=1
            if getattr(self,'continuous_grasp_guard',False):self.check_current_scoop_grasp()
            if not np.isfinite(self.d.qpos).all():raise RuntimeError('Nonfinite physics')
            if self.d.ncon:
                k=int(np.argmin(self.d.contact.dist[:self.d.ncon]));c=self.d.contact[k]
                if c.dist<self.min_distance:
                    self.min_distance=float(c.dist)
                    self.worst=dict(time=float(self.d.time),distance_m=float(c.dist),geoms=[self.m.geom(g).name for g in c.geom])

    class RevisedMotion(Motion):
        def __init__(self,e,out,seed):
            super().__init__(e,out,seed)
            self.initial_scoop_stroke_length=.130
            self.stroke_delta=None
            self.holder_reference=None
            self.carry_target=None
            self.holder_tracking_max_m=0.
            self.helper_home_joints=e.d.qpos[e.robot_q[1]].copy()
            self.standard_first_box=True
            self.assist_plans=[]
            self.local_plan_checks=[]
            self.entry_clearance=float(entry_clearance)
        def trial_motion(self,operation,**parameters):
            """Test local safety in an independent simulator; live state stays untouched."""
            import copy,contextlib,io
            spec=mujoco.mjtState.mjSTATE_INTEGRATION
            before=np.empty(mujoco.mj_stateSize(self.e.m,spec))
            mujoco.mj_getState(self.e.m,self.e.d,before,spec)
            lengths=(len(self.states),len(self.actions),len(self.e.requested_controls))
            rng_state=copy.deepcopy(self.rng.bit_generator.state)
            memo={id(self.pour_templates):self.pour_templates}
            if hasattr(self,'helper_trial_budget'):
                # Shared planning bookkeeping only; physics data, commands,
                # RNG and recorded episode arrays remain independent.
                memo[id(self.helper_trial_budget)]=self.helper_trial_budget
            shadow=copy.deepcopy(self,memo)
            assert not np.shares_memory(self.e.d.qpos,shadow.e.d.qpos)
            shadow.is_trial=True
            log=io.StringIO();failure=None
            try:
                with contextlib.redirect_stdout(log):
                    getattr(shadow,operation)(**parameters)
                    if operation in ('execute_scoop_attempt','execute_direct_pour','execute_remove_surplus'):
                        # A transient finger contact at the endpoint is not
                        # enough: check that the held tool stays stable into
                        # the following wait. This extra look-ahead is never
                        # appended to the actual episode or copied back.
                        continuation=copy.deepcopy(shadow,{id(shadow.pour_templates):shadow.pour_templates,
                            id(shadow.e.m):shadow.e.m})
                        inventory=(set(shadow.e.scoop_contents()),set(shadow.e.source_contents()),
                            [set(shadow.e.box_contents(k)) for k in range(3)])
                        continuation.hold('local_safety_continuation_only',2.)
                        observed=(set(continuation.e.scoop_contents()),set(continuation.e.source_contents()),
                            [set(continuation.e.box_contents(k)) for k in range(3)])
                        if observed!=inventory:raise RuntimeError('Inventory changed in local held-tool stability check')
            except (RuntimeError,AssertionError) as error:
                failure=str(error)
            after=np.empty_like(before);mujoco.mj_getState(self.e.m,self.e.d,after,spec)
            assert np.array_equal(before,after), 'Local trial modified live physics'
            assert lengths==(len(self.states),len(self.actions),len(self.e.requested_controls))
            assert rng_state==self.rng.bit_generator.state, 'Local trial consumed live randomness'
            result=dict(operation=operation,frame=len(self.states),pass_=failure is None,
                failure=failure,independent_simulator=True,live_state_resets=0)
            if failure:
                result['failure_phase']=shadow.phase
                result['assist_choices']=[dict(name=p['name'],offset=p['offset'],
                    presentation_yaw=p.get('presentation_yaw_degrees',0))
                    for p in shadow.assist_plans[len(self.assist_plans):]]
            result['parameters']={k:v for k,v in parameters.items()
                if isinstance(v,(int,float,str,bool))}
            if operation in ('execute_scoop_attempt','execute_direct_pour','execute_remove_surplus'):
                result['continuation_safety_seconds']=2.
            self.local_plan_checks.append(result)
            print('LOCAL_MOTION_CHECK',json.dumps(result),flush=True)
            return shadow if failure is None else None
        def execute_checked_trial(self,shadow,operation,**parameters):
            start=len(self.states)
            result=getattr(self,operation)(**parameters)
            spec=mujoco.mjtState.mjSTATE_INTEGRATION
            actual=np.empty(mujoco.mj_stateSize(self.e.m,spec));expected=np.empty_like(actual)
            mujoco.mj_getState(self.e.m,self.e.d,actual,spec)
            mujoco.mj_getState(shadow.e.m,shadow.e.d,expected,spec)
            assert np.array_equal(actual,expected), 'Live execution diverged from independent local trial'
            assert np.array_equal(self.states[start:],shadow.states[start:])
            assert np.array_equal(self.actions[start:],shadow.actions[start:])
            self.local_plan_checks.append(dict(operation=operation,frame=start,
                executed_frames=len(self.states)-start,live_execution_matches_trial=True))
            return result
        def close_box(self,box):
            result=super().close_box(box)
            if box==0:self.standard_first_box=False
            return result
        def restore_completed_boxes(self,source):
            z=np.load(source/'trajectory.npz');notes=json.loads((source/'preview_notes.json').read_text())
            if not notes['box_results']:
                raise RuntimeError('Resume requires at least one completed box')
            count=(notes['decisions'][-1]['pour_frame'] if resume_before_pour else
                   notes['decisions'][-1]['frame'] if resume_at_count else notes['box_results'][-1]['frame'])
            e=self.e
            original=mujoco.MjModel.from_xml_path(str(source/'scene.xml'))
            for key in ('body_pos','body_mass','body_inertia','geom_pos','geom_size','geom_friction',
                        'pair_geom1','pair_geom2','pair_friction','pair_solref','pair_solimp'):
                if not np.array_equal(getattr(original,key),getattr(e.m,key)):
                    raise RuntimeError('Cannot resume after changing model field '+key)
            state=z['states'][count] if count<len(z['states']) else z['final_state']
            mujoco.mj_setState(e.m,e.d,state,mujoco.mjtState.mjSTATE_FULLPHYSICS)
            e.d.ctrl[:]=z['actions'][count-1];mujoco.mj_forward(e.m,e.d);e.ikd.qpos[:]=e.d.qpos
            self.states=list(z['states'][:count]);self.actions=list(z['actions'][:count]);self.phases=list(z['phases'][:count])
            self.events=[v for v in notes['timeline'] if v['step']<count]
            self.decisions=[v for v in notes['decisions'] if v['frame']<count or (resume_at_count and v['frame']==count)]
            if resume_at_count:
                for key in ('air_assist_start_frame','before_pour_count','before_pour_candies','pour_frame',
                            'poured_candies','box_after','after_pour_frame','pour_alignment'):
                    self.decisions[-1].pop(key,None)
                self.decisions[-1]['returns']=[]
                self.resume_pending_decision=True
                self.current_box=self.decisions[-1]['box'];self.current_attempt=self.decisions[-1]['attempt']
            if resume_before_pour:
                self.resume_pending_decision=True
                self.current_box=self.decisions[-1]['box'];self.current_attempt=self.decisions[-1]['attempt']
            self.grasp_checks=[v for v in notes['grasp_checks'] if v['frame']<=count]
            self.box_results=notes['box_results'];self.air_transfers=[v for v in notes['air_transfers'] if v['end_frame']<=count]
            self.standard_first_box=not any(v.get('box')==0 for v in self.box_results)
            self.random_choices=notes['random_choices'][:len(self.decisions)]
            for choice in self.random_choices[1:]:
                if notes.get('execution_recording'):
                    self.rng.uniform(-.008,.008,3)
                lane=float(self.rng.choice(choice['kinematically_feasible_lanes']))
                x=lane if notes.get('execution_recording') else lane+self.rng.uniform(-.0001,.0001)
                if abs(x-choice['start'][0])>1e-10:raise RuntimeError('Random-state resume mismatch')
            self.grips=['scoop',None];self.strong_grip=True
            self.pos=[e.eef_position(a) for a in (0,1)];self.rot=[e.eef_rotation(a) for a in (0,1)]
            self.carry_target=(e.position('scoop'),e.rotation('scoop'))
            frame=self.decisions[-1]['frame'];self.random_ready_joint_pose=z['states'][frame,1+e.robot_q[0]].copy()
            self.ready_joint_pose=self.random_ready_joint_pose.copy()
            e.steps=len(self.states);e.target_contact_minimum=0.;e.target_contact_worst=None
            e.worst=notes['final_measurements']['worst_contact']
            e.min_distance=0. if e.worst is None else e.worst['distance_m']
            if e.worst and e.worst['time']>e.d.time:e.worst=None;e.min_distance=0.
            self.resumed_source=str(source.resolve())
            self.resumed_frames=count
        def run(self,boxes=3):
            if not hasattr(self,'resumed_source'):return super().run(boxes)
            if getattr(self,'resume_pending_decision',False):
                if self.e.scoop_contents():self.remove_surplus(self.current_box);self.direct_pour(self.current_box)
            for box in range(len(self.box_results),boxes):
                attempt=len([d for d in self.decisions if d['box']==box])
                while len(self.e.box_contents(box))<3:
                    if attempt>=10:raise RuntimeError('Ten scoop attempts without filling box')
                    self.scoop_attempt(box,3-len(self.e.box_contents(box)),attempt)
                    if self.e.scoop_contents():self.remove_surplus(box);self.direct_pour(box)
                    else:self.hold(f'box{box}_empty_scoop_retry',.5)
                    attempt+=1
                self.close_box(box)
            self.hold('show_all_three_completed_boxes_right_still_holds_scoop',3.)
            if any(len(self.e.box_contents(i))!=3 for i in range(3)):raise RuntimeError('Completed box changed')
            if not self.e.bilateral(0,'scoop'):raise RuntimeError('Scoop lost at end')
        def helper_joint_move(self,name,goal,seconds=2.):
            e=self.e;start=e.d.qpos[e.robot_q[1]].copy();self.phase_start(name)
            try:
                for t in np.linspace(0,1,max(2,round(seconds*20))):
                    blend=t*t*(3-2*t);e.helper_joint_target=start+blend*(goal-start);self.tick()
            finally:
                del e.helper_joint_target
            self.pos[1]=e.eef_position(1);self.rot[1]=e.eef_rotation(1)
        def tick(self):
            from scripts.run_candy_air_assist import Motion as AirMotion
            e=self.e
            if self.standard_first_box:
                # Reuse the actual first-box controller shown in the approved
                # video, rather than applying later loaded-tool repairs to it.
                if self.carry_target is not None:
                    point,rotation=self.carry_target;delta=rotation@e.rotation('scoop').T
                    self.pos[0]=point+delta@(e.eef_position(0)-e.position('scoop'))
                    self.rot[0]=delta@e.eef_rotation(0)
                return AirMotion.tick(self)
            if hasattr(self,'fixed_right'):
                if self.holder_reference is None:
                    self.holder_reference=(e.position('scoop'),e.rotation('scoop'))
                    self.holder_grip=(e.rotation('scoop').T@(e.eef_position(0)-e.position('scoop')),
                                      e.rotation('scoop').T@e.eef_rotation(0))
                point,rotation=self.holder_reference
                self.holder_tracking_max_m=max(self.holder_tracking_max_m,float(np.linalg.norm(point-e.position('scoop'))))
                from scipy.spatial.transform import Rotation
                drift=float(np.linalg.norm(point-e.position('scoop')))
                angle=float(np.linalg.norm(Rotation.from_matrix(rotation@e.rotation('scoop').T).as_rotvec()))
                if e.steps%5==0 and (drift>.003 or angle>.03):
                    self.holder_grip=(e.rotation('scoop').T@(e.eef_position(0)-e.position('scoop')),
                                      e.rotation('scoop').T@e.eef_rotation(0))
                target=(point,rotation)
                grip=self.holder_grip
            else:
                self.holder_reference=None
                target=self.carry_target
                grip=getattr(self,'carry_grip',None)
            if target is not None:
                point,rotation=target
                if grip is None or (getattr(self,'tool_motion_active',False) and not hasattr(self,'fixed_right')):
                    grip=(e.rotation('scoop').T@(e.eef_position(0)-e.position('scoop')),
                          e.rotation('scoop').T@e.eef_rotation(0))
                    self.carry_grip=grip
                self.pos[0]=point+rotation@grip[0]
                self.rot[0]=rotation@grip[1]
            # Keep the grasp transform fixed within each motion/hold. Updating
            # it every tick integrated small tool errors into wrist rotation.
            return AirMotion.tick(self)
        def active_tool_tick(self):
            reference=getattr(self,'stroke_grip_reference',None)
            if getattr(self.e,'limit_stroke',False) and reference is not None:
                measured=self.e.rotation('scoop').T@(self.e.eef_position(0)-self.e.position('scoop'))
                if np.linalg.norm(measured-reference)>self.stroke_grip_drift_limit:
                    raise RuntimeError('Unreached waypoint '+self.phase+': measured grip drift safety stop')
            # Correct measured tool slip during a commanded path. A frozen
            # grasp transform allowed centimetres of lateral blade drift,
            # invalidating the planned arm clearance. Passive holds retain
            # their fixed transform so residual errors are not integrated.
            self.tool_motion_active=True
            try:self.tick()
            finally:self.tool_motion_active=False
        def carry_tool(self,target,label,seconds,desired):
            from scipy.spatial.transform import Rotation,Slerp
            e=self.e;self.phase_start(label)
            start=e.position('scoop');end=np.asarray(target)
            if self.standard_first_box:
                desired=e.rotation('scoop') if desired is None else desired
                sl=Slerp([0,1],Rotation.from_matrix([e.rotation('scoop'),desired]))
                for t in np.linspace(0,1,max(2,round(seconds*20))):
                    blend=t*t*t*(10+t*(-15+6*t))
                    self.carry_target=(start+blend*(end-start),sl([blend]).as_matrix()[0]);self.tick()
                for _ in range(35):
                    error=float(np.linalg.norm(end-e.position('scoop')))
                    angle=float(np.linalg.norm(Rotation.from_matrix(desired@e.rotation('scoop').T).as_rotvec()))
                    if error<.004 and angle<.03:break
                    self.tick()
                if error>.018 or angle>.15:raise RuntimeError(f'Unreached waypoint {label}: {error:.4f}, angle={angle:.4f}')
                return
            self.carry_grip=(e.rotation('scoop').T@(e.eef_position(0)-start),
                             e.rotation('scoop').T@e.eef_rotation(0))
            desired=e.rotation('scoop') if desired is None else desired
            sl=Slerp([0,1],Rotation.from_matrix([e.rotation('scoop'),desired]))
            for t in np.linspace(0,1,max(2,round(seconds*20))):
                blend=t*t*t*(10+t*(-15+6*t))
                self.carry_target=(start+blend*(end-start),sl([blend]).as_matrix()[0]);self.active_tool_tick()
                if 'stroke' in label and getattr(e,'stroke_stop',False):
                    end=e.position('scoop');desired=e.rotation('scoop');self.carry_target=(end,desired)
                    self.carry_grip=(desired.T@(e.eef_position(0)-end),desired.T@e.eef_rotation(0))
                    self.last_stroke_limited=True
                    break
                if ('pour_scoop_directly_into_box' in label and not e.scoop_contents()
                        and set(e.box_contents(self.current_box))==self.pour_expected):
                    end=e.position('scoop');desired=e.rotation('scoop');self.carry_target=(end,desired)
                    self.carry_grip=(desired.T@(e.eef_position(0)-end),desired.T@e.eef_rotation(0))
                    break
            for settle in range(60):
                error=float(np.linalg.norm(end-e.position('scoop')))
                angle=float(np.linalg.norm(Rotation.from_matrix(desired@e.rotation('scoop').T).as_rotvec()))
                if error<.004 and angle<.03:break
                if settle%10==0:
                    # Re-anchor only while a waypoint has a material error.
                    # Passive holds must never integrate residual rotation.
                    self.carry_grip=(e.rotation('scoop').T@(e.eef_position(0)-e.position('scoop')),
                                     e.rotation('scoop').T@e.eef_rotation(0))
                self.active_tool_tick()
            if error>.018 or angle>.15:raise RuntimeError(f'Unreached waypoint {label}: {error:.4f}, angle={angle:.4f}')
        def withdraw_empty_scoop(self,label):
            self.carry_target=None
            if self.standard_first_box:
                super().withdraw_empty_scoop(label)
                self.carry_target=(self.e.position('scoop'),self.e.rotation('scoop'))
                return
            # Every empty return needs whole-arm/tool clearance after a pour.
            e=self.e;rotation=e.rotation('scoop')
            offset=rotation.T@(e.eef_position(0)-e.position('scoop'))
            relative=rotation.T@e.eef_rotation(0);path=None
            for point in ([.18,-.22,1.05],[.24,-.24,1.03],[.12,-.20,1.08]):
                for initial in (e.d.qpos[e.robot_q[0]],e.nominal_q[0]):
                    e.ikd.qpos[:]=e.d.qpos;e.ikd.qpos[e.robot_q[0]]=initial
                    target=np.asarray(point)+rotation@offset
                    e.ik(0,target,rotation@relative,iterations=400);mujoco.mj_forward(e.m,e.ikd)
                    if np.linalg.norm(e.ikd.site_xpos[e.eef[0]]-target)>.003:continue
                    path=self.plan_empty_approach(e.ikd.qpos[e.robot_q[0]].copy(),offset,relative)
                    if path is not None:break
                if path is not None:break
            if path is None:raise RuntimeError('No clear final empty-tool hover route')
            commands=[]
            for qa,qb in zip(path,path[1:]):
                duration=max(.35,float(np.max(np.abs(qb-qa)))/.45)
                u=np.linspace(0,1,max(2,round(duration*20)));blend=u*u*(3-2*u)
                commands.extend(qa[None,:]+blend[:,None]*(qb-qa)[None,:])
            self.right_joint_motion(label,commands)
            if not e.bilateral(0,'scoop'):raise RuntimeError('Lost scoop during final empty retreat')
            self.final_empty_hover=dict(requested_point=point,actual_point=e.position('scoop').tolist(),joint_waypoints=len(path))
            self.carry_target=(self.e.position('scoop'),self.e.rotation('scoop'))
            self.carry_grip=(self.e.rotation('scoop').T@(self.e.eef_position(0)-self.e.position('scoop')),
                             self.e.rotation('scoop').T@self.e.eef_rotation(0))
        def goto(self,name,targets,seconds=1.,rotations=None):
            if name.endswith('_left_clear_before_right_pours'):
                return self.helper_joint_move(name,self.helper_home_joints,2.)
            if not hasattr(self,'fixed_right') or set(targets)!={1}:
                return super().goto(name,targets,seconds,rotations)
            from scipy.spatial.transform import Rotation,Slerp
            self.phase_start(name);start=self.e.eef_position(1);end=np.asarray(targets[1])
            er=(rotations or {}).get(1,self.rot[1])
            sl=Slerp([0,1],Rotation.from_matrix([self.e.eef_rotation(1),er]))
            for v in np.linspace(0,1,max(2,round(seconds*20))):
                u=v*v*(3-2*v);self.pos[1]=start+u*(end-start);self.rot[1]=sl([u]).as_matrix()[0];self.tick()
            for _ in range(35):
                error=float(np.linalg.norm(end-self.e.eef_position(1)))
                if error<.004:break
                self.tick()
            if error>.018:raise RuntimeError(f'Unreached waypoint {name}: {error:.4f}')
        def grab(self,arm,name,rotation=None):
            from scipy.spatial.transform import Rotation
            from benchmark.environments.candy_portioning import TOP
            planned=getattr(self,'planned_assist',None)
            if name.startswith('candy') and planned and planned.get('side_entry'):
                if arm!=1:raise RuntimeError('Only the helper returns surplus')
                e=self.e;rotation=np.asarray(planned['rotation']);self.assist_yaw=planned['yaw']
                self.grips[1]=planned['opening']
                self.goto('left_clear_side_orientation_'+name,{1:np.asarray(planned['staging'])},1.1,{1:rotation})
                self.goto('left_side_approach_'+name,{1:np.asarray(planned['approach'])},1.2,{1:rotation})
                self.hold('preshape_side_'+name,.35)
                point=e.position(name)+np.asarray(planned['offset'])
                self.goto('left_side_entry_'+name,{1:point-rotation[:,2]*.030},.8,{1:rotation})
                self.goto('align_'+name,{1:point},.65,{1:rotation})
                self.goto('follow_suspended_candy_'+name,{1:e.position(name)+np.asarray(planned['offset'])},.4)
                self.grips[1]=name;self.hold('grasp_'+name,1.)
                bilateral=e.bilateral(1,name)
                self.grasp_checks.append(dict(frame=len(self.states),arm=1,object=name,bilateral=bilateral))
                if not bilateral:raise RuntimeError('No bilateral assisting side grasp '+name)
                return
            if name.startswith('candy'):
                others=[n for n in self.e.scoop_contents() if n!=name]
                yaw=0
                if others:
                    neighbor=min(others,key=lambda n:np.linalg.norm(self.e.position(n)-self.e.position(name)))
                    delta=self.e.position(neighbor)-self.e.position(name)
                    yaw=-90 if abs(delta[0])>=abs(delta[1]) else 0
                # Use the higher pinch only while the scoop is most crowded;
                # after one return a deeper side contact prevents tip slip.
                self.air_assist_grasp_height=.009 if self.current_box==2 and len(others)>=5 else .003
                if self.current_box==2 and yaw==-90:yaw=90
                planned=getattr(self,'planned_assist',None)
                if planned and planned['name']==name:
                    yaw=planned['yaw'];self.air_assist_grasp_height=planned['height']
                self.assist_yaw=yaw
                self.air_assist_grasp_rotation=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@TOP
            return super().grab(arm,name,TOP if rotation is None else rotation)
        def transfer_candy(self,arm,name,target,label):
            from benchmark.environments.candy_portioning import TOP
            from scipy.spatial.transform import Rotation
            if arm!=1:raise RuntimeError('Only the helper returns surplus')
            target=np.asarray(target).copy()
            self.grab(arm,name)
            side_entry=bool(getattr(self,'planned_assist',{}).get('side_entry'))
            if side_entry:
                withdrawal=-self.e.eef_rotation(arm)[:,2]*.085+[0,.025,.040]
                self.goto(label+'_lift_and_clear_side',{arm:self.e.eef_position(arm)+withdrawal},1.1)
            else:
                self.goto(label+'_lift',{arm:self.e.eef_position(arm)+[0,0,.12]},.8)
            if not self.e.bilateral(arm,name):raise RuntimeError('Assisting grasp slipped on lift')
            if side_entry:
                # A horizontal pinch cannot cross the holder's forearm on the
                # former upright return route. Clear to the helper's side
                # before changing the wrist orientation about the grasp.
                clear_x=getattr(self,'planned_assist',{}).get('return_clear_x',
                    .28 if getattr(self,'surplus_presentation_adjusted',False) else self.e.position(name)[0])
                self.carry(arm,name,[clear_x,.27,1.11],label+'_clear_holder_on_helper_side',1.2,self.e.rotation(name))
                rotation=(Rotation.from_euler('x',-60,degrees=True).as_matrix()
                    @Rotation.from_euler('z',self.assist_yaw,degrees=True).as_matrix()@TOP)
                center=self.e.position(name)
                offset=rotation@self.e.eef_rotation(arm).T@(self.e.eef_position(arm)-center)
                self.goto(label+'_tilt_about_grasp_in_clear_lane',{arm:center+offset},1.,{arm:rotation})
                if not self.e.bilateral(arm,name):raise RuntimeError('Assisting grasp slipped during clear-lane tilt')
            # Retain the grasp orientation through the return. Level/tilt
            # resets were rolling small candies toward the fingertips.
            for point,suffix,duration in [([.28,.14,1.11],'_outer_lane',1.2),
                    (target+[0,0,.10],'_carry',1.3),(target,'_lower',1.)]:
                self.carry(arm,name,point,label+suffix,duration,self.e.rotation(name))
                if not self.e.bilateral(arm,name):raise RuntimeError('Assisting grasp slipped '+suffix)
                if suffix=='_outer_lane':
                    clear_joints=self.e.d.qpos[self.e.robot_q[1]].copy()
                    if side_entry:continue
                    rotation=(Rotation.from_euler('x',-60,degrees=True).as_matrix()
                        @Rotation.from_euler('z',self.assist_yaw,degrees=True).as_matrix()@TOP)
                    center=self.e.position(name)
                    offset=rotation@self.e.eef_rotation(arm).T@(self.e.eef_position(arm)-center)
                    self.goto(label+'_tilt_about_grasp_for_supply',{arm:center+offset},1.,{arm:rotation})
                    if not self.e.bilateral(arm,name):raise RuntimeError('Assisting grasp slipped during supply tilt')
            self.release(arm,name)
            self.helper_joint_move(label+'_clear_supply_via_outer_lane',clear_joints,2.)
        def remove_surplus(self,box):
            if len(self.e.scoop_contents())<=self.decisions[-1]['needed']:return
            if self.standard_first_box or getattr(self,'is_trial',False):
                return self.execute_remove_surplus(box)
            self.helper_trial_budget={'remaining':24,'poses_remaining':12}
            for presentation_yaw,hover_height in ((0,.17),(0,.18),(0,.16),
                    (-30,.17),(30,.17),(-15,.17),(15,.17),(-30,.18),(30,.18)):
                if min(self.helper_trial_budget.values())<=0:break
                shadow=self.trial_motion('execute_remove_surplus',box=box,
                    presentation_yaw=presentation_yaw,hover_height=hover_height)
                if shadow is None:continue
                self.queued_assist_plans=shadow.assist_plans[len(self.assist_plans):].copy()
                try:
                    return self.execute_checked_trial(shadow,'execute_remove_surplus',
                        box=box,presentation_yaw=presentation_yaw,hover_height=hover_height)
                finally:
                    del self.queued_assist_plans
                    del self.helper_trial_budget
            del self.helper_trial_budget
            raise RuntimeError('No dynamically safe suspended-scoop presentation and return')
        def execute_remove_surplus(self,box,presentation_yaw=0,hover_height=.17):
            from scripts.run_candy_air_assist import Motion as AirMotion
            self.surplus_presentation_adjusted=False
            self.stabilize_holder=True
            self.air_hover_height=hover_height
            self.air_yaw_deg=presentation_yaw
            self.air_retained_pitch_deg=8
            result=AirMotion.remove_surplus(self,box)
            self.latch_current_scoop_reference()
            return result
        def latch_current_scoop_reference(self):
            # The fixed-holder controller can update its measured grasp
            # transform during assistance. Transfer that current pose when
            # returning to the carry controller, so it does not chase the
            # stale pre-assistance target. No physical state is changed.
            e=self.e;point=e.position('scoop');rotation=e.rotation('scoop')
            self.carry_target=(point,rotation)
            self.carry_grip=(rotation.T@(e.eef_position(0)-point),rotation.T@e.eef_rotation(0))
            self.pos[0]=e.eef_position(0);self.rot[0]=e.eef_rotation(0)
            self.holder_reference=None
        def select_surplus_candy(self,names):
            e=self.e;self.planned_assist=None
            if self.standard_first_box:
                return max(names,key=lambda n:(e.rotation('scoop').T@(e.position(n)-e.position('scoop')))[1])
            if hasattr(self,'queued_assist_plans'):
                plan=self.queued_assist_plans.pop(0)
                assert plan['name'] in names
                if plan['presentation_yaw_degrees']:self.present_scoop_for_helper(plan['presentation_yaw_degrees'])
                self.planned_assist=plan;self.assist_plans.append(plan)
                return plan['name']
            for yaw in (0,-30,30,-15,15):
                budget=getattr(self,'helper_trial_budget',None)
                if budget is not None:
                    if budget['poses_remaining']<=0:raise RuntimeError('No safe helper pose within local planning budget')
                    budget['poses_remaining']-=1
                base=self if yaw==0 else self.trial_motion('present_scoop_for_helper',yaw=yaw)
                if base is None:continue
                candidates=[]
                for original in base.assisting_pinch_candidates(names):
                    candidates.append(original)
                    if original['side_entry']:
                        name=original['name'];others=[n for n in names if n!=name]
                        neighbor=min(others,key=lambda n:np.linalg.norm(base.e.position(n)-base.e.position(name)))
                        away=base.e.position(name)-base.e.position(neighbor);away[2]=0.
                        away/=max(float(np.linalg.norm(away)),1e-12)
                        for shift in (.003,.005):
                            shifted=dict(original)
                            shifted['offset']=(np.asarray(original['offset'])+shift*away).tolist()
                            shifted['grasp_xy_shift_m']=shift
                            candidates.append(shifted)
                checked=0;seen=set()
                for candidate in candidates:
                    key=(candidate['name'],round(candidate['yaw']%360,3),candidate['tilt'],candidate['height'],tuple(candidate['offset']))
                    shifted=bool(candidate.get('grasp_xy_shift_m'))
                    if key in seen or (not shifted and candidate['non_target_depth']>.0002):continue
                    seen.add(key)
                    if candidate['side_entry'] and not base.assist_approach_clear(candidate):continue
                    for alternate_return in ((True,) if shifted else (False,True)) if candidate['side_entry'] else (False,):
                        plan=dict(candidate)
                        if alternate_return:plan['return_clear_x']=.28
                        checked+=1
                        budget=getattr(base,'helper_trial_budget',None)
                        if budget is not None:
                            if budget['remaining']<=0:raise RuntimeError('No safe helper return within local planning budget')
                            budget['remaining']-=1
                        if base.trial_motion('trial_helper_return',candidate=plan) is None:continue
                        if yaw:self.present_scoop_for_helper(yaw)
                        self.planned_assist=plan
                        self.assist_plans.append(dict(frame=len(self.states),presentation_yaw_degrees=yaw,
                            dynamic_return_checked=True,**plan))
                        print('ASSIST_GRASP_PLAN',json.dumps(self.assist_plans[-1]),flush=True)
                        return plan['name']
                    if checked>=8:break
            raise RuntimeError('No dynamically safe assisting pinch and return')
        def present_scoop_for_helper(self,yaw):
            from scipy.spatial.transform import Rotation
            e=self.e;before=set(e.scoop_contents());point=e.position('scoop')
            rotation=Rotation.from_euler('z',yaw,degrees=True).as_matrix()@e.rotation('scoop')
            del self.fixed_right
            prefix=f'box{self.current_box}_attempt{self.current_attempt+1}'
            self.carry(0,'scoop',point,prefix+'_present_surplus_with_clear_wrist',2.5,rotation)
            self.hold(prefix+'_verify_load_after_presentation',1.1)
            if set(e.scoop_contents())!=before or not e.bilateral(0,'scoop'):
                raise RuntimeError('Load changed during clearance presentation')
            self.fixed_right=e.d.ctrl[e.robot_act[0]].copy()
            self.holder_reference=None;self.surplus_presentation_adjusted=True
        def trial_helper_return(self,candidate):
            from benchmark.environments.candy_portioning import SOURCE,HOMES,TOP
            self.planned_assist=candidate;name=candidate['name']
            before=set(self.e.scoop_contents());decision=self.decisions[-1]
            target=SOURCE+[self.return_x_offset+.025*len(decision['returns']),.112,.115]
            label=f'box{self.current_box}_attempt{self.current_attempt+1}_left_return_surplus_from_air_{name}'
            self.transfer_candy(1,name,target,label)
            # Validate the actual final helper withdrawal as well: an idle
            # hold misses contacts caused by the moving helper. These extra
            # forecast frames are never included in the formal episode.
            if len(self.e.scoop_contents())==decision['needed']:
                prefix=f'box{self.current_box}_attempt{self.current_attempt+1}'
                self.goto(prefix+'_left_clear_before_right_pours',{1:HOMES[1]},1.,{1:TOP})
                self.hold(prefix+'_verify_needed_quantity_in_suspended_scoop',.8)
                del self.fixed_right
                self.latch_current_scoop_reference()
                self.hold('local_helper_retention_check_only',2.)
            else:self.hold('local_helper_retention_check_only',4.)
            if name not in self.e.source_contents() or set(self.e.scoop_contents())!=before-{name}:
                raise RuntimeError('Helper return did not preserve the intended inventory')
        def assisting_pinch_candidates(self,names):
            e=self.e
            from scipy.spatial.transform import Rotation
            from benchmark.environments.candy_portioning import TOP
            candidates=[]
            for name in names:
                body_yaw=Rotation.from_matrix(e.rotation(name)).as_euler('xyz',degrees=True)[2]
                orientations=[(yaw,0) for yaw in [0,90,-90,180]+[body_yaw+a for a in (0,90,180,270)]]
                orientations += [(yaw,tilt) for yaw in (90,-90) for tilt in (-65,-80,65,80)]
                for yaw,tilt in orientations:
                    rotation=Rotation.from_euler('y',tilt,degrees=True).as_matrix()@Rotation.from_euler('z',yaw,degrees=True).as_matrix()@TOP
                    for height in (.006,.004,.010):
                        point=e.position(name)+[0,0,height];e.ikd.qpos[:]=e.d.qpos
                        e.ik(1,point,rotation,iterations=160);mujoco.mj_forward(e.m,e.ikd)
                        error=np.linalg.norm(e.ikd.site_xpos[e.eef[1]]-point)
                        angle=np.linalg.norm(Rotation.from_matrix(rotation@e.ikd.site_xmat[e.eef[1]].reshape(3,3).T).as_rotvec())
                        if error>.004 or angle>.04:continue
                        for finger,sign in ((1,1),(2,-1)):
                            joint=e.m.joint(f'gripper1_right_finger_joint{finger}').id
                            e.ikd.qpos[e.m.jnt_qposadr[joint]]=.014*sign
                        mujoco.mj_forward(e.m,e.ikd);worst=0.
                        for c in e.ikd.contact:
                            a,b=[e.m.geom(g).name or '' for g in c.geom]
                            if not any(s.startswith(('robot1','gripper1')) for s in (a,b)):continue
                            if (a.startswith('gripper1_right_finger') and b.startswith(name)) or (b.startswith('gripper1_right_finger') and a.startswith(name)):continue
                            worst=min(worst,float(c.dist))
                        candidates.append(dict(name=name,yaw=float(yaw),height=height,non_target_depth=-worst,error=float(error),
                            rotation=rotation.tolist(),offset=[0,0,height],opening=.014,side_entry=bool(tilt),tilt=tilt))
            e.ikd.qpos[:]=e.d.qpos
            candidates.sort(key=lambda p:(p['non_target_depth'],abs(p['tilt']),p['error']))
            return candidates
        def assist_approach_clear(self,candidate):
            from scipy.spatial.transform import Rotation,Slerp
            e=self.e;name=candidate['name'];rotation=np.asarray(candidate['rotation'])
            point=e.position(name)+np.asarray(candidate['offset'])
            approach=point-rotation[:,2]*.11+[0,0,.035]
            staging=approach.copy();staging[1]=.30;staging[2]+=.06
            waypoints=[(e.eef_position(1),e.eef_rotation(1)),(staging,rotation),(approach,rotation),
                (point-rotation[:,2]*.030,rotation),(point,rotation)]
            joints=e.d.qpos[e.robot_q[1]].copy();worst=0.
            for (pa,ra),(pb,rb) in zip(waypoints,waypoints[1:]):
                sl=Slerp([0,1],Rotation.from_matrix([ra,rb]))
                for u in np.linspace(0,1,max(3,int(np.linalg.norm(pb-pa)/.012)+1)):
                    target=pa+(pb-pa)*u;desired=sl([u]).as_matrix()[0]
                    e.ikd.qpos[:]=e.d.qpos;e.ikd.qpos[e.robot_q[1]]=joints
                    e.ik(1,target,desired,iterations=180);mujoco.mj_forward(e.m,e.ikd)
                    joints=e.ikd.qpos[e.robot_q[1]].copy()
                    if np.linalg.norm(e.ikd.site_xpos[e.eef[1]]-target)>.004:return False
                    for finger,sign in ((1,1),(2,-1)):
                        e.ikd.qpos[e.m.jnt_qposadr[e.m.joint(f'gripper1_right_finger_joint{finger}').id]]=candidate['opening']*sign
                    mujoco.mj_forward(e.m,e.ikd)
                    for contact in e.ikd.contact:
                        a,b=[e.m.geom(g).name or '' for g in contact.geom]
                        if not any(n.startswith(('robot1','gripper1')) for n in (a,b)):continue
                        if (a.startswith('gripper1_right_finger') and b.startswith(name)) or (b.startswith('gripper1_right_finger') and a.startswith(name)):continue
                        worst=min(worst,float(contact.dist))
                        if contact.dist<-.0002:return False
            candidate['approach']=approach.tolist()
            candidate['staging']=staging.tolist()
            candidate['non_target_depth']=-worst
            candidate['approach_contact_bound_m']=.0002
            return True
        def release(self,arm,name):
            if name.startswith('candy'):
                self.grips[arm]=None;self.hold('release_'+name,.45)
                # Withdraw toward the helper's workspace while clearing the
                # supply rim; a purely vertical retreat exceeds wrist reach.
                return self.goto('clear_'+name,{arm:self.e.eef_position(arm)+[0,.075,.055]},.8)
            return super().release(arm,name)
        def hold(self,name,seconds):
            if name=='show_all_three_completed_boxes_right_still_holds_scoop':
                # Use existing tool-pose feedback during the final three
                # seconds; the tool must not slowly rotate inside the grip.
                self.latch_current_scoop_reference()
                self.final_hold_feedback_applied=True
                self.tool_motion_active=True
                try:return super().hold(name,seconds)
                finally:self.tool_motion_active=False
            if name.startswith('preshape_candy'):
                candy_name=name[len('preshape_'):]
                axis=self.rot[1][:,0]
                halfwidth=float(np.abs(axis@self.e.rotation(candy_name))@np.array([.012,.010,.010]))
                self.grips[1]=float(np.clip(halfwidth+.0015,.014,.022))
            return super().hold(name,seconds)
        def carry(self,arm,name,target,label,seconds=.8,desired=None):
            if name=='scoop' and 'stroke' in label:
                self.stroke_grip_reference=(self.e.rotation('scoop').T@
                    (self.e.eef_position(0)-self.e.position('scoop'))
                    if getattr(self,'stroke_grip_drift_limit',None) is not None else None)
                self.last_stroke_limited=False
                self.e.stroke_stop=False
                self.e.limit_stroke=True
                self.e.initial_approved_first_stroke=bool(self.standard_first_box and not self.decisions)
                try:
                    self.carry_tool(target,label,seconds*1.7,desired)
                except RuntimeError as ex:
                    if not str(ex).startswith('Unreached waypoint '+label+':') or not self.e.bilateral(0,'scoop'):
                        raise
                    self.last_stroke_limited=True
                    print('CONTACT_LIMITED_STROKE',label,flush=True)
                finally:
                    self.e.limit_stroke=False;self.e.initial_approved_first_stroke=False
                    self.stroke_grip_reference=None
                self.carry_target=(self.e.position('scoop'),self.e.rotation('scoop'))
                self.pos[0]=self.e.eef_position(0);self.rot[0]=self.e.eef_rotation(0)
                return
            if name=='scoop':return self.carry_tool(target,label,seconds,desired)
            return super().carry(arm,name,target,label,seconds,desired)
        def scoop_attempt(self,box,needed,attempt):
            from scipy.spatial.transform import Rotation
            from benchmark.environments.candy_portioning import TOP
            e=self.e;self.current_box=box;self.current_attempt=attempt
            self.grab(0,'scoop',TOP);self.strong_grip=True;first=not self.decisions
            e.continuous_grasp_guard=True
            x=.27;end_y=-.230
            feasible=[];approach_paths={}
            if not first:
                # Leave a candy-width gap between each blade side and tray wall.
                # The former x=.365 lane left only 7 mm and crushed wrappers.
                positions=[e.position(n) for n in e.source_contents()]
                # Sample real working lanes, then validate the actual sampled
                # descent/stroke/lift. Tiny post-planning noise alone did not
                # provide meaningful operation diversity.
                lane_offsets=self.rng.uniform(-.008,.008,3) if record_execution else np.zeros(3)
                lanes=(np.array([.205,.265,.325])+lane_offsets).tolist()
                occupied=[x for x in lanes if any(abs(p[0]-x)<.038 and -.36<p[1]<-.13 for p in positions)]
                feasible=[];approach_joints={};approach_paths={};lane_ends={}
                grip_offset=e.rotation('scoop').T@(e.eef_position(0)-e.position('scoop'))
                grip_rotation=e.rotation('scoop').T@e.eef_rotation(0)
                for candidate in occupied or lanes:
                    ys=[p[1] for p in positions if abs(p[0]-candidate)<.038 and -.36<p[1]<-.13]
                    # Reach the remaining rear candies, then draw the bowl
                    # back while lifting so the load clears the rear wall.
                    lane_ends[candidate]=float(np.clip(max(ys)-.029,-.230,-.175)) if ys else -.230
                    e.ikd.qpos[:]=e.d.qpos;e.ikd.qpos[e.robot_q[0]]=e.nominal_q[0];reachable=True
                    for point,angle in [([candidate,-.34,.90],-20),
                            ([candidate,-.355,.8092+.039*np.sin(np.deg2rad(20))+self.entry_clearance],-20),
                            ([candidate,lane_ends[candidate],.8092+.039*np.sin(np.deg2rad(3))],-3),
                            ([candidate,lane_ends[candidate]-.020,.9043],8),
                            ([candidate,lane_ends[candidate]-.020,.9813],8)]:
                        rotation=Rotation.from_euler('x',angle,degrees=True).as_matrix()
                        goal=np.asarray(point)+rotation@grip_offset;target_rotation=rotation@grip_rotation
                        e.ik(0,goal,target_rotation,iterations=150);mujoco.mj_forward(e.m,e.ikd)
                        if point[2]==.90:approach_joints[candidate]=e.ikd.qpos[e.robot_q[0]].copy()
                        error=np.linalg.norm(e.ikd.site_xpos[e.eef[0]]-goal)
                        rotation_error=np.linalg.norm(Rotation.from_matrix(target_rotation@e.ikd.site_xmat[e.eef[0]].reshape(3,3).T).as_rotvec())
                        if error>.004 or rotation_error>.06:
                            print('LANE_IK_REJECT',candidate,point,error,rotation_error,flush=True)
                            reachable=False;break
                    if reachable:
                        reachable=self.scoop_path_clear(candidate,lane_ends[candidate],
                            approach_joints[candidate],grip_offset,grip_rotation)
                    if reachable:
                        path=self.plan_empty_approach(approach_joints[candidate],grip_offset,grip_rotation)
                        if path is not None:
                            feasible.append(candidate);approach_paths[candidate]=path
                e.ikd.qpos[:]=e.d.qpos
                if not feasible:raise RuntimeError('No reachable occupied scoop lane with current grasp')
                lane=float(self.rng.choice(feasible));x=lane if record_execution else lane+self.rng.uniform(-.0001,.0001)
                end_y=lane_ends[lane]
                if record_execution and not getattr(self,'is_trial',False):
                    # Preserve random lane selection. Feasibility screening
                    # considers only motion safety, never desired scoop yield.
                    safe=None
                    for candidate in [lane]+[v for v in feasible if v!=lane]:
                        parameters=dict(box=box,needed=needed,attempt=attempt,first=False,
                            x=candidate,end_y=lane_ends[candidate],feasible=feasible,
                            approach_path=approach_paths[candidate])
                        shadow=self.trial_motion('execute_scoop_attempt',**parameters)
                        if shadow is not None:
                            safe=parameters;break
                    if safe is None:
                        # If the original stroke loses the handle, stop on a
                        # small measured change of its enclosed grasp before
                        # lifting. This is a 20 Hz policy stop, with unchanged
                        # low-level controller and independent replay rules.
                        for candidate in [lane]+[v for v in feasible if v!=lane]:
                            parameters=dict(box=box,needed=needed,attempt=attempt,first=False,
                                x=candidate,end_y=lane_ends[candidate],feasible=feasible,
                                approach_path=approach_paths[candidate],grip_drift_limit=.001)
                            shadow=self.trial_motion('execute_scoop_attempt',**parameters)
                            if shadow is not None:
                                safe=parameters;break
                    if safe is None:raise RuntimeError('No dynamically safe occupied scoop lane')
                    return self.execute_checked_trial(shadow,'execute_scoop_attempt',**safe)
            return self.execute_scoop_attempt(box,needed,attempt,first,x,end_y,feasible,
                None if first else approach_paths[lane])
        def execute_scoop_attempt(self,box,needed,attempt,first,x,end_y,feasible,approach_path,grip_drift_limit=None):
            from scipy.spatial.transform import Rotation
            e=self.e
            self.stroke_grip_drift_limit=grip_drift_limit
            pitch=-8 if first else -3
            # Keep the lowest blade tip above the tray floor at each pitch.
            # A 20-degree entry clears the low front rim before the stroke.
            start=np.array([x,-.355,.8092+.039*np.sin(np.deg2rad(20))])
            if not first:start[2]+=self.entry_clearance
            end=np.array([x,end_y,.8092+.039*np.sin(np.deg2rad(-pitch))])
            prefix=f'box{box}_attempt{attempt+1}'
            choice=dict(start=start.tolist(),requested_end=end.tolist(),pitch_deg=pitch,
                deficit_used_for_path=False,initial_standard_approach=first,aim=None if first else 'random_occupied_lane')
            if grip_drift_limit is not None:choice['grip_drift_safety_stop_m']=grip_drift_limit
            if not first:choice['kinematically_feasible_lanes']=feasible
            self.random_choices.append(choice)
            approach=[x,-.36,.95] if first else [x,-.34,.90]
            approach_rotation=np.eye(3) if first else Rotation.from_euler('x',-20,degrees=True).as_matrix()
            if first:self.carry(0,'scoop',approach,prefix+'_scoop_above_supply',1.2,approach_rotation)
            else:
                self.carry_target=None
                path=approach_path;commands=[]
                for qa,qb in zip(path,path[1:]):
                    duration=max(.35,float(np.max(np.abs(qb-qa)))/.45)
                    u=np.linspace(0,1,max(2,round(duration*20)));blend=u*u*(3-2*u)
                    commands.extend(qa[None,:]+blend[:,None]*(qb-qa)[None,:])
                self.right_joint_motion(prefix+'_scoop_above_supply',commands)
            self.carry(0,'scoop',start,prefix+'_scoop_lower_over_front_rim',1.1,Rotation.from_euler('x',-20,degrees=True).as_matrix())
            self.carry(0,'scoop',end,prefix+'_scoop_stroke',1.4 if first else 2.8,Rotation.from_euler('x',choice['pitch_deg'],degrees=True).as_matrix())
            attained=e.position('scoop').copy();retained=Rotation.from_euler('x',28 if first else 8,degrees=True).as_matrix()
            # Raise the bowl while curling so its back edge stays above the
            # tray floor. A full vertical lift before curling left pushed
            # candies ahead of the blade and repeatedly returned an empty tool.
            if first:
                self.carry(0,'scoop',attained+[0,.018,.093],prefix+'_scoop_curl',.8,retained)
                self.carry(0,'scoop',attained+[0,.018,.17],prefix+'_scoop_lift',.9,retained)
            else:
                self.carry(0,'scoop',attained+[0,-.020,.093],prefix+'_scoop_curl_with_rear_edge_clear',1.3,retained)
                self.carry(0,'scoop',attained+[0,-.020,.17],prefix+'_scoop_lift',1.1,retained)
            self.hold(prefix+'_inspect_actual_count_in_scoop',1.3)
            found=e.scoop_contents()
            decision=dict(box=box,attempt=attempt,needed=needed,box_before=e.box_contents(box).copy(),
                frame=len(self.states),time=len(self.states)/20,observed_count=len(found),
                branch='short' if len(found)<needed else 'exact' if len(found)==needed else 'excess',
                candies=found.copy(),lifted_candies=found.copy(),returns=[],supplements=[],
                scoop_kind='first scoop' if first else 'rescoop',target_reference=choice,
                contact_limited_stroke=self.last_stroke_limited)
            self.decisions.append(decision);print('DECISION',json.dumps(decision),flush=True)
            if not e.bilateral(0,'scoop'):raise RuntimeError('Scoop slipped during stroke')
            self.random_ready_joint_pose=e.d.qpos[e.robot_q[0]].copy()
        def scoop_path_clear(self,x,end_y,start_joints,offset,relative_rotation):
            from scipy.spatial.transform import Rotation,Slerp
            e=self.e
            points=[(np.array([x,-.34,.90]),-20),
                    (np.array([x,-.355,.8092+.039*np.sin(np.deg2rad(20))+self.entry_clearance]),-20),
                    (np.array([x,end_y,.8092+.039*np.sin(np.deg2rad(3))]),-3),
                    (np.array([x,end_y-.020,.9043]),8),
                    (np.array([x,end_y-.020,.9813]),8)]
            joints=start_joints.copy()
            for (p0,a0),(p1,a1) in zip(points,points[1:]):
                rotations=Slerp([0,1],Rotation.from_euler('x',[a0,a1],degrees=True))
                for u in np.linspace(0,1,max(3,int(np.linalg.norm(p1-p0)/.012)+1)):
                    rotation=rotations([u]).as_matrix()[0];point=p0+(p1-p0)*u
                    e.ikd.qpos[:]=e.d.qpos;e.ikd.qpos[e.robot_q[0]]=joints
                    target=point+rotation@offset;desired=rotation@relative_rotation
                    e.ik(0,target,desired,iterations=150);mujoco.mj_forward(e.m,e.ikd)
                    joints=e.ikd.qpos[e.robot_q[0]].copy()
                    error=np.linalg.norm(e.ikd.site_xpos[e.eef[0]]-target)
                    angle=np.linalg.norm(Rotation.from_matrix(desired@e.ikd.site_xmat[e.eef[0]].reshape(3,3).T).as_rotvec())
                    if error>.004 or angle>.06 or not self.empty_approach_clear(
                            joints,offset,relative_rotation,joints,allow_working_tool_contact=True):
                        print('SCOOP_PATH_REJECT',x,point.tolist(),float(error),float(angle),flush=True)
                        return False
            return True
        def empty_approach_clear(self,goal,offset,relative_rotation,start=None,allow_working_tool_contact=False):
            e=self.e;start=e.d.qpos[e.robot_q[0]].copy() if start is None else start;qa=e.object_q['scoop']
            from scipy.spatial.transform import Rotation
            for u in np.linspace(0,1,max(2,int(np.linalg.norm(goal-start)/.075)+1)):
                e.ikd.qpos[:]=e.d.qpos;e.ikd.qpos[e.robot_q[0]]=start+(goal-start)*u
                mujoco.mj_forward(e.m,e.ikd)
                rotation=e.ikd.site_xmat[e.eef[0]].reshape(3,3)@relative_rotation.T
                e.ikd.qpos[qa:qa+3]=e.ikd.site_xpos[e.eef[0]]-rotation@offset
                e.ikd.qpos[qa+3:qa+7]=Rotation.from_matrix(rotation).as_quat()[[3,0,1,2]]
                mujoco.mj_forward(e.m,e.ikd)
                for c in e.ikd.contact:
                    if c.dist>=-.0005:continue
                    a,b=[e.m.geom(g).name or '' for g in c.geom]
                    if a.startswith('gripper0_right_finger') and b.startswith('scoop_'):continue
                    if b.startswith('gripper0_right_finger') and a.startswith('scoop_'):continue
                    if allow_working_tool_contact and (
                            (a.startswith('scoop_') and b.startswith(('candy','source_'))) or
                            (b.startswith('scoop_') and a.startswith(('candy','source_')))):continue
                    if a.startswith(('robot0','gripper0','scoop_')) or b.startswith(('robot0','gripper0','scoop_')):
                        return False
            return True
        def plan_empty_approach(self,goal,offset,rotation):
            e=self.e;start=e.d.qpos[e.robot_q[0]].copy()
            clear=lambda a,b:self.empty_approach_clear(b,offset,rotation,a)
            if clear(start,goal):return [start,goal]
            if not clear(goal,goal):return None
            ranges=np.array([e.m.joint(f'robot0_joint{i}').range for i in range(1,8)])
            rng=np.random.default_rng(9031)
            trees=[([start],[-1]),([goal],[-1])]
            def extend(tree,target):
                points,parents=tree;k=int(np.argmin([np.linalg.norm(p-target) for p in points]))
                delta=target-points[k];length=np.linalg.norm(delta)
                point=points[k]+delta*min(1.,.25/max(length,1e-9))
                if not clear(points[k],point):return None
                points.append(point);parents.append(k);return len(points)-1
            def chain(tree,k):
                points,parents=tree;result=[]
                while k>=0:result.append(points[k]);k=parents[k]
                return result[::-1]
            for iteration in range(1200):
                side=iteration%2;tree=trees[side];other=trees[1-side]
                target=other[0][-1] if rng.random()<.25 else rng.uniform(ranges[:,0]+.025,ranges[:,1]-.025)
                k=extend(tree,target)
                if k is None:continue
                for _ in range(40):
                    j=extend(other,tree[0][k])
                    if j is None:break
                    if np.linalg.norm(other[0][j]-tree[0][k])<1e-6:
                        path=chain(tree,k)+chain(other,j)[-2::-1]
                        if side:path=path[::-1]
                        for _ in range(80):
                            if len(path)<3:break
                            a,b=sorted(rng.choice(len(path),2,replace=False))
                            if b>a+1 and clear(path[a],path[b]):path=path[:a+1]+path[b:]
                        print('EMPTY_APPROACH_PLAN',iteration,len(path),flush=True)
                        return path
            return None
        def direct_pour(self,box):
            if box==0 or getattr(self,'is_trial',False):
                return self.execute_direct_pour(box)
            # Test the demonstrated alignment first, then nearby release
            # points inside the same box. Every selected motion is freshly
            # executed; trial states and actions never enter the episode.
            from scipy.spatial.transform import Rotation
            measured_yaw=float(Rotation.from_matrix(self.e.rotation('scoop')).as_euler('xyz',degrees=True)[2])
            yaws=[measured_yaw,0.] if abs(measured_yaw)>5 else [0.]
            # A modest change of box-entry direction avoids the wrist limit
            # that displaced the loaded scoop sideways in the failed pour.
            # Keep the original alignment first and verify each alternative
            # dynamically before executing it in the continuous episode.
            alignments=[(yaw,-40,.060,.065) for yaw in dict.fromkeys(yaws+[-30.,30.])]
            alignments.extend((yaw,angle,forward,height) for yaw in yaws
                for angle,forward,height in ((-40,.045,.065),
                    (-50,.060,.065),(-50,.045,.065),(-60,.060,.065),
                    (-40,.030,.065),(-50,.030,.065),(-60,.045,.065),
                    (-40,.045,.055),(-50,.045,.055),(-60,.030,.065)))
            blocked_yaws=set()
            for yaw_degrees,angle,forward,height in alignments:
                if yaw_degrees in blocked_yaws:continue
                shadow=self.trial_motion('execute_direct_pour',box=box,forward=forward,height=height,angle=angle,yaw_degrees=yaw_degrees)
                if shadow is not None:
                    return self.execute_checked_trial(shadow,'execute_direct_pour',
                        box=box,forward=forward,height=height,angle=angle,yaw_degrees=yaw_degrees)
                if 'level_before_pour_alignment' in (self.local_plan_checks[-1].get('failure') or ''):
                    blocked_yaws.add(yaw_degrees)
            raise RuntimeError('No dynamically safe direct pour alignment')

        def execute_direct_pour(self,box,forward=.060,height=.065,angle=-60,yaw_degrees=0.):
            from scipy.spatial.transform import Rotation
            e=self.e;decision=self.decisions[-1]
            before=set(e.scoop_contents());existing=set(e.box_contents(box))
            if not before or len(before)>3-len(existing):raise RuntimeError('Invalid quantity before direct pour')
            decision.update(before_pour_count=len(before),before_pour_candies=sorted(before),pour_frame=len(self.states))
            self.pour_expected=existing|before
            center=e.position(f'box{box}').copy();yaw=Rotation.from_euler('z',90 if box==0 else yaw_degrees,degrees=True).as_matrix()
            prefix=f'box{box}_attempt{decision["attempt"]+1}'
            self.ready_joint_pose=self.random_ready_joint_pose.copy()
            def lateral_center():
                xs=[(e.rotation('scoop').T@(e.position(n)-e.position('scoop')))[0] for n in before]
                return (min(xs)+max(xs))/2
            lateral=lateral_center()
            def pour_point(height):
                # Preserve the demonstrated first-box coordinates exactly;
                # multiplying by a nominal 90-degree matrix adds roundoff.
                if box==0:return center+np.array([.060,-lateral,height])
                return center+yaw@np.array([-lateral,-forward,height])
            if box>0:
                # Level at the current hover before translating. The combined
                # translation/tilt crossed the holder's wrist limit mid-path.
                self.carry(0,'scoop',e.position('scoop'),prefix+'_level_before_pour_alignment',1.2,yaw)
            alignment=yaw if box>0 else yaw@Rotation.from_euler('x',20,degrees=True).as_matrix()
            self.carry(0,'scoop',pour_point(.17),prefix+'_align_held_scoop_for_pour',1.8,alignment)
            lateral=lateral_center()
            decision['pour_alignment']=dict(forward_offset_m=forward,height_m=height,tip_angle_degrees=angle,yaw_degrees=90 if box==0 else yaw_degrees,lateral_load_center_m=float(lateral))
            self.carry(0,'scoop',pour_point(height),prefix+'_lower_scoop_to_box',1.2,yaw)
            self.carry(0,'scoop',pour_point(height),prefix+'_pour_scoop_directly_into_box',2.5,yaw@Rotation.from_euler('x',angle,degrees=True).as_matrix())
            self.hold(prefix+'_settle_direct_pour',1.2)
            print('POUR',box,decision['attempt'],sorted(existing),sorted(before),e.box_contents(box),flush=True)
            if e.scoop_contents() or set(e.box_contents(box))!=existing|before:
                raise RuntimeError('Direct scoop pour incomplete or spilled')
            if not e.bilateral(0,'scoop'):raise RuntimeError('Scoop lost during pouring')
            decision.update(poured_candies=sorted(before),box_after=e.box_contents(box).copy(),after_pour_frame=len(self.states))
            if self.standard_first_box:
                self.carry(0,'scoop',e.position('scoop')+[0,0,.10],prefix+'_clear_box_with_empty_scoop',1.2,e.rotation('scoop'))
            # Later tips can end near a wrist limit. The existing whole-arm
            # empty-tool planner checks the clearance from the actual pour
            # pose, without requiring an unreachable vertical pre-lift.
            self.withdraw_empty_scoop(prefix+'_withdraw_held_scoop_to_supply_work_pose')
            self.hold(prefix+'_inspect_box_and_remaining_deficit',.8)

    e=RevisedCandy();motion=RevisedMotion(e,out,seed);failure=None
    if record_execution:
        if resume:raise ValueError('Formal execution recording requires a fresh initial state')
        integration_spec=int(mujoco.mjtState.mjSTATE_INTEGRATION)
        initial_integration=np.empty(mujoco.mj_stateSize(e.m,integration_spec))
        mujoco.mj_getState(e.m,e.d,initial_integration,integration_spec)
    try:
        if resume:motion.restore_completed_boxes(resume)
        motion.run()
        if len(e.source_contents())!=15 or e.scoop_contents():raise RuntimeError('Final candy inventory is not 9 boxed plus 15 in source')
    except Exception as ex:
        import traceback
        traceback.print_exc();failure=repr(ex)
    finally:motion.save(failure);e.close()
    notes=json.loads((out/'preview_notes.json').read_text())
    if record_execution:
        path=out/'trajectory.npz';arrays=dict(np.load(path))
        arrays['end_of_interval_controls']=arrays['actions']
        arrays['actions']=np.asarray(e.requested_controls)
        arrays['controller_modes']=np.asarray(e.control_modes,dtype=np.uint8)
        arrays['substep_controls']=np.asarray(e.executed_controls)
        arrays['initial_integration']=initial_integration
        arrays['integration_spec']=np.asarray(integration_spec)
        np.savez_compressed(path,**arrays)
        notes['execution_recording']=dict(fresh_reset=True,intermediate_state_resets=0,
            actions='Requested 18D actuator targets before interval-level limiting',
            controller_modes='0: direct targets; 1: contact-limited stroke with fixed stop pose; 2: approved initial standard stroke with 0.08 rad target lead',
            substep_controls='Actual 18D actuator targets before each of 50 one-millisecond steps; retained for independent replay',
            initial_integration=True)
    recorded=np.asarray(motion.states)
    notes['resets_during_episode']=int(np.sum(np.diff(recorded[:,0])<0)) if len(recorded)>1 else 0
    notes['continuous_three_box_trajectory']=bool(failure is None and notes['resets_during_episode']==0 and len(motion.box_results)==3)
    notes['revision']=dict(id=['C23-1','C23-2'],solref=[.002,1],solimp=[.995,strength,.00005],
        candy_geometry_counts_and_friction_unchanged=True,
        approved_geometry=dict(side_back_walls_mm=8,handle_center_offset_mm=142,neck='sloping connection to bowl',handle_rest_shift_mm=50),
        scoop_choices=motion.random_choices,stroke_duration_scale=1.7,
        stroke_joint_target_lead_limit_rad=.010,
        initial_approved_stroke_lead_limit_rad=.080,
        later_stroke_contact_stop='Latch first triggering joint configuration until stroke ends',
        retained_pitch_degrees=dict(initial_standard=28,later_scoops_and_helper_hover=8),
        exploratory_stroke_stop_contact_depth_m=.001,
        helper_revision='Original pinch candidates checked against both arms and nearby candies; independent local dynamics validates the full return, with small in-place presentation yaw and helper-side return clearance alternatives. Formal motion is executed fresh without restoring trial states; fixed grasp transform and existing QA thresholds preserved.',
        helper_contact_solref=[.003,1],contact_scope=['candy/candy','candy/scoop','candy/source','candy/helper fingers'],
        observed_load_scope='Bowl volume plus candies physically supported by any scoop geometry, including the extended neck and contact-connected candies',
        experimental_trial=True,
        target_contact_minimum_m=e.target_contact_minimum,
        target_contact_worst=e.target_contact_worst,holder_tracking_max_m=motion.holder_tracking_max_m,full_qa=False)
    notes['revision']['interarm_contact_substeps']=e.interarm_contact_substeps
    notes['revision']['interarm_contact_worst']=e.interarm_contact_worst
    notes['revision']['helper_grasp_plans']=motion.assist_plans
    notes['revision']['local_motion_checks']=motion.local_plan_checks
    notes['revision']['later_entry_clearance_m']=motion.entry_clearance
    notes['revision']['grasp_check_state']='Current recorded pose evaluated in independent MjData with original QA contact sets and 50 micrometre tolerance; live physics untouched'
    notes['revision']['final_hold_feedback_applied']=getattr(motion,'final_hold_feedback_applied',False)
    if notes['revision']['final_hold_feedback_applied']:
        notes['revision']['final_hold']='Existing three-second hold with measured tool-pose feedback; no extra wait or object-state writes'
    notes['revision']['target_contact_metric_scope']='new suffix only; prior prefix requires separate audit' if resume else 'all simulated substeps'
    if hasattr(motion,'final_empty_hover'):notes['revision']['final_empty_hover']=motion.final_empty_hover
    notes['modeling_revision']='Approved C23-2: side/back walls 28 to 8 mm; handle-center distance 92 to 142 mm; sloping neck and relocated handle support. Candy geometry, bowl planform and task object counts preserved.'
    notes['continuous_grip_control']='Right handle preload -0.012/+0.012 m after bilateral grasp; unchanged 35 N force limit per finger. Only actuator commands drive the scoop; no grasp weld or object state writes.'
    notes['workflow_status']=('CANDIDATE_ROLLOUT_FAILED' if failure else 'FRESH_ROLLOUT_COMPLETE_QA_PENDING') if record_execution else ('FAILED_DIAGNOSTIC_NOT_ACCEPTED' if failure else 'DIAGNOSTIC_ROLLOUT_COMPLETE_RENDER_PENDING')
    if resume:
        notes['saved_state_continuation']=dict(source=str(resume.resolve()),
            source_frames=getattr(motion,'resumed_frames',0),
            full_physics_final_state_restored=True,control_restored=True,
            solver_warmstart_restored=False,action_replay_qa=False)
        notes['saved_state_continuation']['boundary']='before direct pour' if resume_before_pour else 'observed scoop count' if resume_at_count else 'completed box'
    (out/'preview_notes.json').write_text(json.dumps(notes,ensure_ascii=False,indent=2))
    print('REVISED_CONTACT',e.target_contact_minimum,e.target_contact_worst,flush=True)
    if failure:raise RuntimeError(failure)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('task',choices=['lamp','candy']);p.add_argument('--out',type=Path,required=True)
    p.add_argument('--seed',type=int,default=703);p.add_argument('--surface-seed',type=int,default=0)
    p.add_argument('--strength',type=float,default=.9999);p.add_argument('--resume',type=Path);p.add_argument('--resume-at-count',action='store_true');p.add_argument('--resume-before-pour',action='store_true');p.add_argument('--record-execution',action='store_true');p.add_argument('--entry-clearance',type=float,default=0.);a=p.parse_args();a.out.mkdir(parents=True,exist_ok=True)
    if a.task=='lamp':lamp(a.out)
    else:candy(a.out,a.seed,a.surface_seed,a.strength,a.resume,a.resume_at_count,a.resume_before_pour,a.record_execution,a.entry_clearance)
