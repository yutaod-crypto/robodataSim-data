"""No model calls. Check reset, cameras, FK, public instruction and reversible hold replay."""
import argparse,json,os
from pathlib import Path
import numpy as np
from PIL import Image
from task_adapter import RepairAdapter,context,TASK,EPISODE
from amp.geometry.embodiment.arm import ChainArm
p=argparse.ArgumentParser();p.add_argument('output',type=Path);p.add_argument('--hold-steps',type=int,default=0);args=p.parse_args()
args.output.mkdir(parents=True,exist_ok=True)
a=RepairAdapter()
try:
    frame=a.observe();initial=a.env.sim.get_state().flatten().copy();initial_context=context(a.env)
    chain=ChainArm(a.spec.arms[0],a.description)
    pred=chain.fk_flange(frame.q)@np.array(a.spec.end_effectors[0].T_flange_ee).reshape(4,4)
    error=float(np.max(abs(pred-np.linalg.inv(a.body_pose(a.base))@a.body_pose(a.ee))));assert error<1e-7
    cams={}
    for name,c in frame.cameras.items():
        assert c.rgb.shape==(512,800,3) and c.depth.shape==(512,800) and np.isfinite(c.depth).all()
        Image.fromarray(c.rgb).save(args.output/(name+'.png'))
        cams[name]={'K':c.K.tolist(),'T_root_cam':c.T_root_cam.tolist(),'depth_finite':True}
    instruction=a.public_instruction();(args.output/'instruction.txt').write_text(instruction+'\n')
    a.load(TASK);np.testing.assert_array_equal(initial,a.env.sim.get_state().flatten())
    a.close();a=RepairAdapter();np.testing.assert_array_equal(initial,a.env.sim.get_state().flatten());assert context(a.env)==initial_context
    history=[];action=np.r_[frame.q,next(iter(frame.grippers.values()))].astype(np.float32).astype(float)
    for _ in range(args.hold_steps):a.apply(action);a.success();history.append((a.env.sim.get_state().flatten().copy(),context(a.env)))
    a.close();a=RepairAdapter()
    for state,ctx in history:
        a.apply(action);a.success();np.testing.assert_array_equal(state,a.env.sim.get_state().flatten());assert context(a.env)==ctx
    result=dict(passed=True,task=TASK,episode=EPISODE,scope='reset/camera/FK/hold-action adapter test; not policy performance',reset_exact=True,hold_replay_steps=len(history),cameras=cams,fk_error=error,visual_profile=a.env.validation_visual_profile,scoring_profile=a.env.evaluation_scoring_profile)
    (args.output/'check.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
finally:a.close()
