"""Collect a recovery task to quota, rejecting failures and near copies."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
WORK = ROOT/'outputs/recovery_acceptance_20261028'
NAMES = {21:'branch_table_cleaning',22:'table_edge_lamp_direct',23:'candy_boxing',24:'four_jam_silicone'}


def save(path, value):
    temporary = path.with_suffix('.tmp.json')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2)+'\n')
    temporary.replace(path)


def features(task, folder):
    variation = json.loads((folder/'variation.json').read_text())
    z = np.load(folder/'trajectory.npz')
    if task == 21:
        from scripts.table_cleaning_process_v3 import SurfaceProcess, XX, YY, REGIONS
        process = SurfaceProcess(variation['initial_surface']); points=[]
        for name in ('first','second'):
            weights = process.soil*REGIONS[name]; total=weights.sum()
            points.extend([float((weights*XX).sum()/total),float((weights*YY).sum()/total)])
        points.append(variation['wipe_lateral_offset_m'])
        return dict(kind='surface_centroids_and_actual_wipe_offset_m', values=points)
    if task == 22:
        return dict(kind='physical_initial_screw_opening_turns',values=[variation['required_turns_environment_only']])
    if task == 23:
        notes = json.loads((folder/'preview_notes.json').read_text())
        return dict(kind='executed_scoop_lane_and_endpoint_sequence_cm',
            values=[[round(c['start'][0]*100),round(c['requested_end'][1]*100)] for c in notes['random_choices']])
    points=[];grasp_fractions=[]
    for jar in range(4):
        for phase,arm in [('lift_detached_lid',0),('lift_reclosed_jar',1)]:
            indices=np.flatnonzero(z['phases']==f'jar{jar}_{phase}')
            sampled=indices[np.round(np.linspace(.2,.8,5)*(len(indices)-1)).astype(int)]
            object_index=jar*2+(1 if phase=='lift_detached_lid' else 0)
            points.extend(z['object_poses'][sampled,object_index,:3].ravel().tolist())
            grasp_fractions.append(float(z['bilateral'][indices,arm,object_index].mean()))
    return dict(kind='measured_loaded_lid_and_jar_object_paths_m',values=points,
        bilateral_grasp_fractions_in_loaded_phases=grasp_fractions)


def too_similar(task, a, b):
    if task == 23:
        return a['values'] == b['values']
    av=np.asarray(a['values']);bv=np.asarray(b['values'])
    # Batch sampling separation, not a new task/physics acceptance threshold.
    separation=.0025 if task==22 else .0005
    return float(np.max(abs(av-bv))) < separation


def collect(task, seed, ordinal):
    out=WORK/f'task{task}/candidate_{seed}'
    path=out/'acceptance_qa.json'
    if not path.exists():
        command=[sys.executable,str(ROOT/'scripts/collect_recovery_acceptance.py'),
            '--task',str(task),'--seed',str(seed),'--ordinal',str(ordinal),'--out',str(out)]
        notes_path=out/('collection.json' if task==24 else 'preview_notes.json')
        if (out/'trajectory.npz').exists() and notes_path.exists():
            notes=json.loads(notes_path.read_text())
            if not notes.get('failure') and (task!=24 or notes.get('observation_alignment')):
                command.append('--validate-existing')
        with (WORK/f'logs/task{task}_{seed}.log').open('w') as log:
            subprocess.run(command,cwd=ROOT,env=dict(os.environ,OPENBLAS_NUM_THREADS='1',
                PYTHONDONTWRITEBYTECODE='1'),stdout=log,stderr=subprocess.STDOUT)
    qa=json.loads(path.read_text()) if path.exists() else dict(pass_all=False,failed_checks=['collector_crash'])
    item=dict(candidate=seed,folder=str(out),pass_all=qa['pass_all'],
              failed_checks=qa.get('failed_checks',[]),trajectory_hash=qa.get('trajectory_hash'),
              initial_state_hash=qa.get('initial_state_hash'))
    if item['pass_all']:
        item['variation_features']=features(task,out)
    return item


def main():
    p=argparse.ArgumentParser();p.add_argument('--task',type=int,choices=NAMES,required=True)
    p.add_argument('--count',type=int,default=50);p.add_argument('--start-seed',type=int,default=1001)
    p.add_argument('--last-seed',type=int,default=2000);p.add_argument('--workers',type=int,default=2);a=p.parse_args()
    if a.workers>1:
        os.execv(sys.executable,[sys.executable,str(ROOT/'scripts/collect_recovery_parallel.py'),
            '--task',str(a.task),'--workers',str(a.workers),'--count',str(a.count),
            '--start-seed',str(a.start_seed),'--last-seed',str(a.last_seed)])
    folder=WORK/f'task{a.task}';folder.mkdir(parents=True,exist_ok=True)
    (WORK/'logs').mkdir(exist_ok=True)
    marker=folder/'collection.lock'
    fd=os.open(marker,os.O_CREAT|os.O_EXCL|os.O_WRONLY);os.write(fd,str(os.getpid()).encode());os.close(fd)
    index=folder/'collection_index.json'
    report=json.loads(index.read_text()) if index.exists() else dict(task=a.task,
        requested_new_count=a.count,accepted=[],attempts=[],status='COLLECTING')
    report['status']='COLLECTING'
    save(index,report)
    baseline=json.loads((ROOT/f'outputs/portable/{a.task}.{NAMES[a.task]}/manifest.json').read_text())
    old_hashes={e['trajectory_hash'] for e in baseline['episodes']}
    seen={e['candidate'] for e in report['attempts']};consecutive=0
    try:
        for offset in range(a.start_seed,a.last_seed+1):
            if len(report['accepted'])>=a.count:break
            seed=a.task*100000+offset
            if seed in seen:continue
            item=collect(a.task,seed,len(report['accepted'])+1)
            if item['pass_all']:
                if item['trajectory_hash'] in old_hashes|{x['trajectory_hash'] for x in report['accepted']}:
                    item.update(pass_all=False,failed_checks=['duplicate_actions'])
                elif any(too_similar(a.task,item['variation_features'],x['variation_features']) for x in report['accepted']):
                    item.update(pass_all=False,failed_checks=['near_copy_of_meaningful_operation'])
            if item['pass_all']:
                item['demo_id']=f'demo_{len(report["accepted"])+1}'
                report['accepted'].append(dict(item));consecutive=0
            else:consecutive+=1
            report['attempts'].append(item);report['accepted_count']=len(report['accepted'])
            report['updated_at_epoch']=time.time();save(index,report)
            print('CANDIDATE',a.task,seed,item['pass_all'],item['failed_checks'],'ACCEPTED',report['accepted_count'],flush=True)
            if consecutive>=5:
                report['status']='NEEDS_FAILURE_REVIEW';save(index,report)
                raise RuntimeError('Five consecutive rejected candidates require inspection before further sampling')
        report['status']='PHYSICS_COLLECTION_COMPLETE' if len(report['accepted'])==a.count else 'INCOMPLETE'
        save(index,report)
        if len(report['accepted'])!=a.count:raise RuntimeError('Accepted quota not reached')
    finally:
        marker.unlink()


if __name__=='__main__':main()
