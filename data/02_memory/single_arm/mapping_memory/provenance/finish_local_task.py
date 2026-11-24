"""Document, build an offline gallery, and relocation-check a local training export.

No upload or Git operation is performed.
"""
import argparse,json,os,shutil,subprocess,sys,tempfile
from pathlib import Path
from category_one import ROOT,TASKS
from expansion_registry import TASKS as EXPANSION_TASKS
for name,spec in EXPANSION_TASKS.items():TASKS.setdefault(name,spec)
from build_local_review import build

os.environ.setdefault('HF_HOME',str(ROOT/'.cache/huggingface'))
os.environ.setdefault('HF_HUB_OFFLINE','1')


def main():
    parser=argparse.ArgumentParser();parser.add_argument('--task',choices=TASKS,required=True)
    parser.add_argument('--root',type=Path,help='Validate/document a staged replacement before publication')
    parser.add_argument('--expected-episodes',type=int);parser.add_argument('--expected-frames',type=int)
    parser.add_argument('--expansion',action='store_true')
    args=parser.parse_args()
    spec=EXPANSION_TASKS[args.task] if args.expansion else TASKS[args.task];root=args.root or ROOT/spec['output']
    validation=json.loads((root/'validation.json').read_text())
    assert validation['passed'] and not validation['diagnostic']
    assert validation['episodes']==(args.expected_episodes or spec['episodes'])
    conversion=json.loads((root/'provenance/conversion.json').read_text())
    assert validation['frames']==(args.expected_frames or spec.get('frames') or sum(e['frames'] for e in conversion['episodes']))
    build(root, title=args.task.replace('_', ' ').title())
    docs=root/'docs';docs.mkdir(exist_ok=True)
    reference=ROOT/'exports/lerobot/05_ordering/single_arm/bench_assembly/docs/CAMERA_VIEW_SETUP.md'
    guide=reference.read_text().replace('coffee-table',args.task.replace('_',' ')).replace('bench_assembly',args.task)
    guide='# Replicating the '+args.task.replace('_',' ')+' camera and observation format\n'+guide.split('\n',1)[1]
    if 'import xml.etree.ElementTree as ET' not in guide:
        guide=guide.replace('The bundle\'s scene XML already contains all three cameras and relative asset\nreferences.', 'The helper below adds or refreshes the two extra cameras while preserving\nthe default wrist camera, and resolves the portable scene\'s relative asset paths.')
        guide=guide.replace('from cameras import CAMERAS, HEIGHT, WIDTH, set_state\n',
                            'from cameras import CAMERAS, HEIGHT, WIDTH, set_state, augment_xml\nimport xml.etree.ElementTree as ET\n')
        guide=guide.replace('model = mujoco.MjModel.from_xml_path(str(bundle / "scenes/demo_1.xml"))',
                            'scene = (bundle / "scenes/demo_1.xml").resolve()\nxml = ET.parse(scene).getroot()\nfor element in xml.iter():\n    if "file" in element.attrib:\n        element.set("file", str((scene.parent / element.get("file")).resolve()))\nmodel = mujoco.MjModel.from_xml_string(augment_xml(ET.tostring(xml, encoding="unicode")))')
    (docs/'CAMERA_VIEW_SETUP.md').write_text(guide)
    calibrations=[ep['calibration'] for ep in conversion['episodes']]
    assert all(c==calibrations[0] for c in calibrations)
    (docs/'camera_rig.json').write_text(json.dumps(calibrations[0],indent=2)+'\n')
    title=args.task.replace('_',' ').title()
    action_dim=validation['action_dimension']
    joint=conversion['action_semantics']=='joint_position'
    action_description=('7 absolute arm joint targets(rad), then gripper command' if joint else '6 normalized end-effector pose deltas, then gripper command')
    control_description=('JOINT_POSITION with absolute input, KP150, damping ratio1,20 Hz' if joint else 'OSC_POSE with normalized delta input,20 Hz; use provenance/controller.json for scaling and reference frame')
    category=EXPANSION_TASKS[args.task]['category']
    video_packaging=('Each camera stores one video per episode with a zero start offset. This avoids\nfloat32 offset-rounding errors in the standard loader; no custom tolerance is needed.'
                     if conversion.get('video_packaging')=='one_episode_per_file_zero_offset'
                     else 'Videos may contain multiple episodes; the official loader uses episode offsets.')
    (root/'README.md').write_text(f'''# {title} — LeRobot training data

**{validation['episodes']} complete episodes · {validation['frames']:,} timesteps ·20 Hz · three480×360 RGB cameras.**
Official LeRobot0.4.4, dataset formatv3.0. Source trajectories pass task metrics
and exact action replay. Human visual review remains pending.

[Three-camera review](review/watch.html) · [Camera replication guide](docs/CAMERA_VIEW_SETUP.md) · [Validation](validation.json)

| Default wrist | Lower wrist | Ego view |
| --- | --- | --- |
| ![](review/thumbnails/episode_000_robot0_eye_in_hand.jpg) | ![](review/thumbnails/episode_000_wrist_lower.jpg) | ![](review/thumbnails/episode_000_ego.jpg) |

Instruction: “{spec['instruction']}”

{conversion.get('task_notes',spec['notes'])}

| Feature | Meaning |
| --- | --- |
| observation.state | Float32[9]:7 arm joint angles(rad),2 finger positions(m) |
| observation.velocity | Float32[9]: matching velocities(rad/s,m/s) |
| action | Float32[{action_dim}]:{action_description} |
| observation.images.robot0_eye_in_hand | Original wrist camera, unchanged |
| observation.images.wrist_lower | Additional lower wrist camera |
| observation.images.ego | Fixed above-arm side view |
| task | Full instruction via LeRobot task index/table |

All observations precede their paired action. Controller:{control_description}.
Gripper−1 opens,+1 closes;0 holds. Action semantics must match the controller.
Object poses and hidden evaluator history are
excluded from policy observations. Terminal simulator state stays in provenance.

## Load on another computer

Copy this whole folder, including`data/`,`meta/`,`videos/`. In Python3.12 install
`lerobot==0.4.4`; no Hub login or original simulator checkout is required.

```python
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import DataLoader

dataset = LeRobotDataset(
    repo_id="local/{args.task}_three_view",
    root=Path("/path/to/{args.task}"), video_backend="pyav",
)
batch = next(iter(DataLoader(dataset, batch_size=2, num_workers=0)))
print(batch["action"].shape)                  # (2, {action_dim})
print(batch["observation.state"].shape)       # (2, 9)
print(batch["observation.images.ego"].shape)  # (2, 3, 360, 480)
```

{video_packaging}
The included HTML gallery also handles those offsets and opens directly from disk.
Numeric source fidelity, every video frame/timestamp and official loading are
checked in`validation.json`; relocated loading is recorded in`portability_check.json`.
H.264 is lossy. Source physics/replay evidence is retained per episode; conversion
renders saved states using MuJoCo{conversion['mujoco_version']} without stepping physics. No policy training or physical
robot deployment has been tested. This dataset has not been uploaded.

Simulator scenes/assets are in the separate portable bundle:
`exports/success_tasks/{category}/single_arm/{args.task}/` (separate artifact;
its inventory may be older than this conversion).
Its5 fps preview is not the full-rate20 Hz training video used here.
''')
    code='''import json,sys
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from torch.utils.data import DataLoader,Subset
root=Path(sys.argv[1]);manifest=json.loads((root/'provenance/conversion.json').read_text())
d=LeRobotDataset(manifest['repo_id'],root=root,video_backend='pyav')
indices=[];offset=0
for episode in manifest['episodes']:
 indices.extend([offset,offset+episode['frames']//2,offset+episode['frames']-1]);offset+=episode['frames']
for i in indices:
 sample=d[i]
 for key in d.meta.video_keys:
  assert tuple(sample[key].shape)==(3,360,480) and sample[key].isfinite().all()
b=next(iter(DataLoader(Subset(d,indices[:2]),batch_size=2,num_workers=0)))
assert tuple(b['action'].shape)==(2,d.features['action']['shape'][0]) and tuple(b['observation.state'].shape)==(2,9)
print(json.dumps(dict(passed=True,frames=len(d),episodes=d.num_episodes,sampled_indices=indices,dataloader_batch_passed=True)))
'''
    with tempfile.TemporaryDirectory(prefix=args.task+'-lerobot-') as tmp:
        relocated=Path(tmp)/args.task;shutil.copytree(root,relocated)
        env=os.environ.copy();env.pop('PYTHONPATH',None)
        proc=subprocess.run([sys.executable,'-c',code,str(relocated)],cwd=tmp,env=env,text=True,capture_output=True)
        if proc.returncode:raise RuntimeError(proc.stdout+'\n'+proc.stderr)
        report=json.loads(proc.stdout.strip().splitlines()[-1])
    report.update(relocated_outside_repository=True,original_project_not_on_pythonpath=True,scope='Local relocation and official loader check; not cross-platform or policy validation.')
    (root/'portability_check.json').write_text(json.dumps(report,indent=2)+'\n')
    shutil.copy2(Path(__file__),root/'provenance/finish_local_task.py')
    print('LOCAL DATASET READY',root,report)


if __name__=='__main__':main()
