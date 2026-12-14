"""Independent full-action/state replay; never supplied to the policy."""
import json,os,sys
from pathlib import Path
import numpy as np,cv2
run=Path(sys.argv[1]);p=json.loads((run/'protocol.json').read_text())
os.environ.update(AMP_TASK=p['task'],AMP_EVAL_EPISODE=str(p['episode']))
os.environ.pop('AMP_VALIDATION_OUTPUT',None)
from task_adapter import RepairAdapter,context,scoring_conditions
from action_journal import read_journal
final=json.loads((run/'simulator_final.json').read_text());a=RepairAdapter();maximum=0.
try:
    if (run/'applied_actions.jsonl').exists():
        first,rows=read_journal(run/'applied_actions.jsonl');np.testing.assert_array_equal(a.env.sim.get_state().flatten(),first['state']);assert context(a.env)==first['context']
    else:rows=[];assert final['steps']==0
    assert len(rows)==final['steps']
    for row in rows:
        a.apply(row['action']);a.success()
        err=float(np.max(abs(a.env.sim.get_state().flatten()-row['state'])));maximum=max(maximum,err)
        assert err<1e-7;assert context(a.env)==row['context']
    assert scoring_conditions(a.env)==final['conditions'];assert a.failure_event==final['early_failure'];assert a.success()[0]==final['task_success']
    np.testing.assert_allclose(a.env.sim.get_state().flatten(),np.load(run/'terminal_state.npz')['state'],atol=1e-7,rtol=0)
    vids=[]
    for path in (run/'videos').glob('*.mp4'):
        cap=cv2.VideoCapture(str(path));n=0
        while True:
            ok,frame=cap.read()
            if not ok:break
            assert frame.shape[:2]==(512,800);n+=1
        cap.release();assert n>0;vids.append({'camera':path.stem,'frames':n})
    assert len(vids)==3
    result=dict(task=p['task'],episode=p['episode'],task_success=final['task_success'],replay_verified=True,max_state_error=maximum,control_steps=len(rows),videos=vids,early_failure=final['early_failure'],transport=p['transport'],max_calls=p['max_calls'])
    (run/'validated_result.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result))
finally:a.close()
