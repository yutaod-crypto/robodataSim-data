"""Include late validated pause pilots without re-rendering unchanged episodes."""
from pathlib import Path
import os,sys,time,json,shutil,hashlib
os.environ.setdefault('MUJOCO_GL','egl');os.environ.setdefault('HF_HUB_OFFLINE','1')
ROOT=Path('/home/yutao-deng/robosuite');HERE=Path(__file__).resolve().parent;WORK=HERE.parent
sys.path[:0]=[str(WORK),str(ROOT/'custom_tasks/lerobot_pipeline')]
import h5py,numpy as np
from stage_cohorts import package,finish,save
from export_task import convert_episode,digest
from aggregate_episodes import aggregate_episodes
from recompute_image_stats import recompute
from validate_dishwasher import validate

def main():
    old=ROOT/'custom_tasks/categories/01_conditional/delivery_box/demonstrations/tempo_v6_conservative_20261123'
    while not (old/'staged_ready.json').exists():time.sleep(10)
    cohort=json.loads((old/'release_cohort.json').read_text());selected={r['episode']:r for r in cohort['episodes']}
    changed=[]
    for p in (old/'attempts').glob('*/selected.json'):
        row=json.loads(p.read_text());index=row['episode']
        if row['status']=='validated' and row.get('pause_edit_applied') and row['seconds']<selected[index]['seconds']:
            selected[index]=row
    original={r['episode']:r for r in cohort['episodes']}
    changed=[i for i in selected if selected[i]['folder']!=original[i]['folder']]
    if not changed:
        save(HERE/'delivery-finalization.json',dict(status='no_additional_changes_needed'));return
    run=old.parent/'tempo_v7_preclosure_selected_20261123';run.mkdir(exist_ok=False)
    cohort.update(episodes=[selected[i] for i in range(1,51)],
        seconds=sum(r['seconds'] for r in selected.values()),
        original_timing_preserved=sum(bool(r.get('original_timing_preserved')) for r in selected.values()),
        pause_edits_applied=sum(bool(r.get('pause_edit_applied')) for r in selected.values()),
        late_preclosure_updates=changed)
    save(run/'cohort.json',cohort);save(run/'release_cohort.json',cohort)
    shutil.copy2(old/'pace-acceptance.json',run/'pace-acceptance.json')
    source=package('delivery_box',run,cohort)
    previous=json.loads((old/'lerobot/provenance/conversion.json').read_text())
    assert previous['source_sha256']==digest(old/'source.hdf5')
    with h5py.File(old/'source.hdf5') as before,h5py.File(source) as after:
        for i in range(1,51):
            if i in changed:continue
            a=before[f'data/demo_{i}'];b=after[f'data/demo_{i}']
            assert a.attrs['model_file']==b.attrs['model_file']
            for k in ('states','actions','terminal_state'):assert np.array_equal(a[k][:],b[k][:])
    cache_roots=[];results=[]
    signature=hashlib.sha256((digest(source)+digest(Path(__file__))).encode()).hexdigest()
    for i in range(1,51):
        if i in changed:
            dest=run/'conversion_work'/f'demo_{i}'
            result=convert_episode((str(source),f'demo_{i}',str(dest),0,signature,'delivery_box',True,None))
        else:
            dest=old/'conversion_work'/f'demo_{i}'
            result=json.loads((dest/'conversion_complete.json').read_text())
            assert result['signature']==previous['signature']
        cache_roots.append(dest);results.append(result)
    out=run/'lerobot';aggregate_episodes('local/delivery_box_three_view',cache_roots,out)
    recompute(out)
    provenance=out/'provenance';provenance.mkdir(exist_ok=True)
    for file in (old/'lerobot/provenance').iterdir():
        if file.is_file() and file.name not in ('conversion.json','cohort.json','integrity.json'):shutil.copy2(file,provenance/file.name)
    previous.update(source=str(source.relative_to(ROOT)),source_sha256=digest(source),signature=signature,episodes=results,
        task_notes='Original trajectory paths with validated shorter pre-closure waits; unchanged episodes reused after exact source-array/model equality checks.',
        incremental_conversion=dict(changed_episodes=changed,unchanged_source_arrays_verified=50-len(changed),prior_source=str(old/'source.hdf5')))
    save(provenance/'conversion.json',previous);shutil.copy2(__file__,provenance/'finalize_delivery_preclosure.py')
    save(out/'validation.json',validate(source,out))
    ready=finish('delivery_box',run,cohort)
    # Move only the review alias, after every format/loading/training check.
    alias=WORK/'cohort-delivery_box';archive=WORK/'cohort-delivery_box-v6'
    if not archive.exists():archive.symlink_to(old,target_is_directory=True)
    temporary=WORK/'cohort-delivery_box.next';temporary.symlink_to(run,target_is_directory=True);temporary.replace(alias)
    save(HERE/'delivery-finalization.json',dict(status='staged_ready',changed_episodes=changed,ready=ready))
    # The main coordinator may still be finishing the expensive resource tasks.
    # Publish the accurate final frame count after it stops writing status.
    while True:
        status=json.loads((WORK/'conservative-status.json').read_text())
        if status['worker_state']=='complete':
            for row in status['tasks']:
                if row['task']=='delivery_box':row.update(frames=ready['frames'],review_url=ready['review_url'],preclosure_finalization=str(run))
            save(WORK/'conservative-status.json',status);break
        time.sleep(10)
    print('DELIVERY_PRECONTACT_UPDATE_INCLUDED',changed,flush=True)

if __name__=='__main__':main()
