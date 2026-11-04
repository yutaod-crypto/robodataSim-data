"""Resumable per-task quota with independent runs and measured distinctness."""
import argparse
from concurrent.futures import ThreadPoolExecutor,wait,FIRST_COMPLETED
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
WORK=ROOT/'outputs/resource_acceptance_work_20261028'


def save(path,value):
    temp=path.with_suffix('.tmp');temp.write_text(json.dumps(value,ensure_ascii=False,indent=2)+'\n');temp.replace(path)


def run(task,ordinal,attempt):
    seed=20261028+task*100000+ordinal*100+attempt
    folder=WORK/f'task{task}'/f'episode_{ordinal:03d}_attempt_{attempt:02d}'
    folder.mkdir(parents=True,exist_ok=True)
    env=os.environ.copy();env.update(MUJOCO_GL='egl',EGL_PLATFORM='surfaceless',LIBGL_ALWAYS_SOFTWARE='1',
        LP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',PYTHONPATH=str(ROOT))
    for script,options,name in [('collect_resource_acceptance.py',['--seed',str(seed),'--ordinal',str(ordinal)],'collect'),
                                ('qa_resource_episode.py',[],'trajectory_qa')]:
        report=folder/('acceptance_qa.json' if name=='collect' else 'trajectory_acceptance_qa.json')
        if report.exists() and json.loads(report.read_text()).get('pass_'):continue
        with (folder/(name+'.log')).open('w') as log:
            result=subprocess.run([sys.executable,str(ROOT/'scripts'/script),'--task',str(task),
                '--out',str(folder),*options],env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if result.returncode:
            return dict(ordinal=ordinal,attempt=attempt,seed=seed,folder=str(folder),status='REJECTED',
                reason=(folder/(name+'.log')).read_text()[-1600:])
    return candidate(folder,ordinal,attempt,seed)


def candidate(folder,ordinal,attempt,seed):
    qa=json.loads((folder/'trajectory_acceptance_qa.json').read_text())
    return dict(ordinal=ordinal,attempt=attempt,seed=seed,folder=str(folder),status='TRAJECTORY_ACCEPTED',
        action_hash=qa['action_sha256'],initial_hash=qa['initial_state_sha256'],
        variation=json.loads((folder/'variation.json').read_text()))


def distinct(item,accepted):
    current=np.load(Path(item['folder'])/'path_features.npz');comparisons=[]
    for old in accepted:
        if item['action_hash']==old['action_hash']:return False,dict(reason='duplicate actions',other=old['ordinal'])
        other=np.load(Path(old['folder'])/'path_features.npz')
        lookup={};occurrences=Counter()
        for label,sample in zip(other['phase_labels'],other['phase_samples']):
            label=str(label);lookup[(label,occurrences[label])]=sample;occurrences[label]+=1
        differences=[]
        occurrences=Counter()
        for label,sample in zip(current['phase_labels'],current['phase_samples']):
            label=str(label);key=(label,occurrences[label]);occurrences[label]+=1
            if key in lookup and sample.shape==lookup[key].shape:
                differences.append(sample-lookup[key])
        if not differences:return False,dict(reason='No aligned phase comparison',other=old['ordinal'])
        delta=np.concatenate(differences);objects=delta[:,6:]
        max_object=float(np.max(np.linalg.norm(objects.reshape(-1,3),axis=1)))
        rms=float(np.sqrt(np.mean(delta*delta)))
        initial=float(np.max(np.linalg.norm(current['initial_objects']-other['initial_objects'],axis=1)))
        # A sampling filter against tiny perturbations, not a relaxed task gate.
        if max_object<.0005:
            return False,dict(reason='Insufficient actual object-path change',other=old['ordinal'],max_object_difference_m=max_object)
        comparisons.append(dict(other=old['ordinal'],initial_object_max_difference_m=initial,
            aligned_rms_m=rms,aligned_object_max_difference_m=max_object))
    return True,dict(comparisons=comparisons,filter='Reject less than 0.5 mm maximum aligned object-path change; always reject identical actions')


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=int,required=True);p.add_argument('--workers',type=int,default=3)
    p.add_argument('--adaptive',action='store_true',help='Bound plant/kit concurrency while other resource collectors are active')
    p.add_argument('--count',type=int,default=50);a=p.parse_args();folder=WORK/f'task{a.task}';folder.mkdir(parents=True,exist_ok=True)
    path=folder/'collection_index.json'
    state=json.loads(path.read_text()) if path.exists() else dict(task=a.task,requested=a.count,accepted=[],attempts=[],status='COLLECTING')
    pending={};tries={int(k):v for k,v in state.get('retry_counts',{}).items()};host_checked=0.;host_virtual=0.
    # The first fresh post-approval validation run can count; prior previews cannot.
    first=folder/'attempt_000'
    if not state['accepted'] and (first/'trajectory_acceptance_qa.json').exists():
        qa=json.loads((first/'trajectory_acceptance_qa.json').read_text())
        if qa['pass_']:state['accepted'].append(candidate(first,0,0,a.task*10000+1001))
    # Recover completed futures after a graceful concurrency transition, before
    # asking for resources to launch another simulation.
    known={row.get('folder') for row in state['attempts']}
    for source in sorted(folder.glob('episode_*_attempt_*')):
        ordinal,attempt=map(int,(source.name.split('_')[1],source.name.split('_')[3]))
        if ordinal>=a.count or ordinal in {row['ordinal'] for row in state['accepted']} or str(source) in known:continue
        qa_path=source/'trajectory_acceptance_qa.json';progress=source/'progress.json'
        qa=json.loads(qa_path.read_text()) if qa_path.exists() else {}
        status=json.loads(progress.read_text()) if progress.exists() else {}
        seed=20261028+a.task*100000+ordinal*100+attempt
        if qa.get('pass_'):
            item=candidate(source,ordinal,attempt,seed);ok,proof=distinct(item,state['accepted']);item['distinctness']=proof
            if ok:state['accepted'].append(item);print('RECOVERED_ACCEPTED',a.task,ordinal,flush=True)
            else:item.update(status='REJECTED',reason=proof)
        elif status.get('status')=='REJECTED' or (qa_path.exists() and not qa.get('pass_')):
            item=dict(ordinal=ordinal,attempt=attempt,seed=seed,folder=str(source),status='REJECTED',reason=status.get('error') or qa)
        else:continue
        if item['status']=='REJECTED':tries[ordinal]=max(tries.get(ordinal,0),attempt+1)
        state['attempts'].append(item)
    state['accepted'].sort(key=lambda row:row['ordinal']);state['retry_counts']=tries;save(path,state)
    with ThreadPoolExecutor(max_workers=a.workers) as pool:
        while len(state['accepted'])<a.count:
            done_ord={e['ordinal'] for e in state['accepted']};running=set(pending.values())
            limit=a.workers
            if a.adaptive:
                def complete(task):
                    other=WORK/f'task{task}'/'collection_index.json'
                    return other.exists() and len(json.loads(other.read_text()).get('accepted',[]))>=50
                if a.task in (28,31) and not all(complete(t) for t in (29,30)):limit=min(limit,1 if a.task==28 else 2)
                elif a.task==28 and not complete(31):limit=min(limit,3)
                memory=next(int(line.split()[1])*1024 for line in Path('/proc/meminfo').read_text().splitlines() if line.startswith('MemAvailable:'))
                reserve=4*1024**3;peak=(2.5 if a.task==28 else 1.5)*1024**3
                limit=min(limit,len(pending)+max(0,int((memory-reserve)/peak)))
                if time.monotonic()-host_checked>60:
                    host_checked=time.monotonic()
                    try:
                        result=subprocess.check_output(['/mnt/c/Windows/System32/WindowsPowerShell/v1.0/powershell.exe','-NoProfile','-Command',
                            '(Get-CimInstance Win32_OperatingSystem).FreeVirtualMemory'],text=True,timeout=15)
                        host_virtual=float(result.strip())*1024
                    except (subprocess.SubprocessError,ValueError):host_virtual=0.
                limit=min(limit,len(pending)+max(0,int((host_virtual-6*1024**3)/peak)))
            for ordinal in range(a.count):
                if len(pending)>=limit:break
                if ordinal in done_ord or ordinal in running:continue
                attempt=tries.get(ordinal,0)
                if attempt>=8:
                    state['status']='NEEDS_FAILURE_REVIEW';save(path,state);raise RuntimeError(f'Inspect ordinal {ordinal} repeated failures')
                pending[pool.submit(run,a.task,ordinal,attempt)]=ordinal
            if not pending:time.sleep(10);continue
            done,_=wait(pending,timeout=10,return_when=FIRST_COMPLETED)
            for future in done:
                ordinal=pending.pop(future)
                try:item=future.result()
                except Exception as exc:item=dict(ordinal=ordinal,status='REJECTED',reason=repr(exc))
                if item['status']=='TRAJECTORY_ACCEPTED':
                    ok,proof=distinct(item,state['accepted']);item['distinctness']=proof
                    if ok:state['accepted'].append(item);print('ACCEPTED',a.task,ordinal,len(state['accepted']),flush=True)
                    else:item.update(status='REJECTED',reason=proof);print('TOO_SIMILAR',a.task,ordinal,flush=True)
                if item['status']=='REJECTED':
                    tries[ordinal]=tries.get(ordinal,0)+1;print('REJECTED',a.task,ordinal,str(item.get('reason'))[-250:],flush=True)
                state['attempts'].append(item)
            state['accepted'].sort(key=lambda row:row['ordinal']);state['retry_counts']=tries
            state['running_ordinals']=list(pending.values());save(path,state)
    state.update(status='TRAJECTORIES_COMPLETE_MEDIA_PENDING',running_ordinals=[]);save(path,state)


if __name__=='__main__':main()
