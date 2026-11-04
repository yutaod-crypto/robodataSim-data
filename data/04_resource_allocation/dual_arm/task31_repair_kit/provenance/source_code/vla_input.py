"""Policy inputs with causal 10 Hz overview sampling; review views stay separate."""
import argparse
import json
from pathlib import Path
import cv2
import h5py
import numpy as np
ROOT=Path(__file__).resolve().parent


def load_frame(demo=1,step=0,include_action=True,root=ROOT):
    root=Path(root);manifest=json.loads((root/'manifest.json').read_text())
    item=next(r for r in manifest['episodes'] if r['demo_id']==f'demo_{demo}')
    with h5py.File(root/manifest['dataset']) as f:
        g=f['data'][item['demo_id']];assert 0<=step<len(g['actions'])
        ids=g['observations/rgb_state_indices'][:];index=int(np.searchsorted(ids,step,side='right')-1)
        assert index>=0 and ids[index]<=step
        cap=cv2.VideoCapture(str(root/item['policy_image_stream']))
        cap.set(cv2.CAP_PROP_POS_FRAMES,index);ok,bgr=cap.read();cap.release();assert ok
        frame={'observation.images.overview':cv2.cvtColor(bgr,cv2.COLOR_BGR2RGB),
            'observation.state':np.asarray(g['observations/proprio'][step],dtype=np.float32),
            'task':g['language_instruction'].asstr()[()]}
        assert frame['observation.images.overview'].shape==(240,320,3)
        assert frame['observation.state'].shape==(32,)
        if manifest['task_number']==31:
            condition=json.loads(g['task_condition'].asstr()[()]);assert frame['task']==condition['language_instruction']
        if include_action:frame['action']=np.asarray(g['actions'][step],dtype=np.float32)
        return frame


def check(root=ROOT):
    root=Path(root);manifest=json.loads((root/'manifest.json').read_text());rows=[]
    for item in manifest['episodes']:
        for step in (0,1,item['action_count']//2,item['action_count']-1):
            f=load_frame(item['ordinal']+1,step,False,root)
            assert set(f)=={'task','observation.images.overview','observation.state'}
            assert np.isfinite(f['observation.state']).all()
        rows.append(item['demo_id'])
    return dict(pass_=True,episodes=rows,policy_image_hz=10,no_future_image=True,
        oracle_labels_excluded=True,trained_model_run=False)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--check',action='store_true');p.add_argument('--demo',type=int,default=1)
    p.add_argument('--step',type=int,default=0);a=p.parse_args()
    print(json.dumps(check() if a.check else {k:(list(v.shape) if isinstance(v,np.ndarray) else v)
        for k,v in load_frame(a.demo,a.step,False).items()},ensure_ascii=False,indent=2))
