"""Export changed episodes and reuse verified unchanged conversion caches."""
from pathlib import Path
import os, sys, json, shutil, hashlib
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
ROOT = Path('/home/yutao-deng/robosuite')
HERE = Path(__file__).resolve().parent
WORK = HERE.parent
sys.path[:0] = [str(WORK), str(ROOT/'custom_tasks/lerobot_pipeline')]
import h5py, numpy as np
from stage_cohorts import package, finish, save, command
from expansion_registry import DYNAMIC
from export_task import convert_episode, digest
from aggregate_episodes import aggregate_episodes
from recompute_image_stats import recompute
from validate_dishwasher import validate


def export(task, run, old, cohort):
    if (run/'staged_ready.json').exists():
        ready = json.loads((run/'staged_ready.json').read_text())
        assert ready['episodes'] == 50 and ready['validation']['passed']
        return ready
    source = package(task, run, cohort)
    previous = json.loads((old/'lerobot/provenance/conversion.json').read_text())
    assert previous['source_sha256'] == digest(old/'source.hdf5')
    changed = cohort['preclosure_changed_episodes']
    with h5py.File(old/'source.hdf5') as before, h5py.File(source) as after:
        for i in range(1, 51):
            if i in changed:
                continue
            a, b = before[f'data/demo_{i}'], after[f'data/demo_{i}']
            assert set(a.keys()) == set(b.keys())
            for name in a:
                assert np.array_equal(a[name][:], b[name][:]), (i, name)
            for name in ('model_file', 'initial_context', 'final_context', 'volume_keys', 'history_context'):
                assert a.attrs.get(name) == b.attrs.get(name), (i, name)
    visual_root = None
    if task in DYNAMIC:
        visual_root = run/'visuals'
        visual_root.mkdir(exist_ok=True)
        for i in range(1, 51):
            dest = visual_root/f'demo_{i}.hdf5'
            if i not in changed and not dest.exists():
                shutil.copy2(old/'visuals'/dest.name, dest)
        command([ROOT/'venv/bin/python', ROOT/'custom_tasks/lerobot_pipeline/bake_expansion_visuals.py',
                 '--task', task, '--source', source, '--episodes', '50', '--output', visual_root],
                run/'visuals.log', 'baking_full_rate_visuals', task)
    signature = hashlib.sha256((digest(source)+digest(Path(__file__))).encode()).hexdigest()
    jobs = [(str(source), f'demo_{i}', str(run/'conversion_work'/f'demo_{i}'), 0,
             signature, task, True, str(visual_root) if visual_root else None) for i in changed]
    if len(jobs) == 1:
        converted = [convert_episode(jobs[0])]
    else:
        with ProcessPoolExecutor(max_workers=3, mp_context=multiprocessing.get_context('spawn')) as pool:
            converted = list(pool.map(convert_episode, jobs))
    changed_results = {r['source_demo']:r for r in converted}
    roots, results = [], []
    for i in range(1, 51):
        if i in changed:
            dest = run/'conversion_work'/f'demo_{i}'
            result = changed_results[f'demo_{i}']
        else:
            dest = old/'conversion_work'/f'demo_{i}'
            ancestor = previous
            while not (dest/'conversion_complete.json').exists():
                prior_source = Path(ancestor['incremental_conversion']['prior_source'])
                dest = prior_source.parent/'conversion_work'/f'demo_{i}'
                ancestor = json.loads((prior_source.parent/'lerobot/provenance/conversion.json').read_text())
            result = json.loads((dest/'conversion_complete.json').read_text())
            # Incremental predecessors may have reused older signatures. Their
            # manifest must contain the exact cache record being reused.
            prior = next(r for r in previous['episodes'] if r['source_demo'] == f'demo_{i}')
            assert result == prior, (task, i, 'cache manifest mismatch')
            alias = run/'conversion_work'/f'demo_{i}'
            alias.parent.mkdir(exist_ok=True)
            if not alias.exists():
                alias.symlink_to(dest, target_is_directory=True)
        roots.append(dest)
        results.append(result)
    out = run/'lerobot'
    aggregate_episodes('local/'+task+'_three_view', roots, out)
    recompute(out)
    provenance = out/'provenance'
    provenance.mkdir(exist_ok=True)
    shutil.copytree(old/'lerobot/provenance', provenance/'previous_export', dirs_exist_ok=True)
    for name in ('export_task.py', 'lossless_video.py', 'aggregate_episodes.py', 'frame_visuals.py',
                 'recorded_renderer.py', 'cameras.py'):
        shutil.copy2(ROOT/'custom_tasks/lerobot_pipeline'/name, provenance/name)
    for name in ('export_preclosure.py', 'current_preclosure.py', 'preclosure_targets.py', 'precontact_plan.py'):
        shutil.copy2(HERE/name, provenance/name)
    previous.update(source=str(source.relative_to(ROOT)), source_sha256=digest(source),
                    signature=signature, episodes=results,
                    task_notes='Validated shorter pre-closure waits on existing improved trajectories; unchanged episodes reused after exact array and context comparison.',
                    incremental_conversion=dict(changed_episodes=changed,
                        unchanged_episodes_verified=50-len(changed), prior_source=str(old/'source.hdf5'),
                        changed_video_encoding_policy='offline_blocking_no_frame_drop',
                        prior_provenance='previous_export'))
    if visual_root:
        previous['visual_signatures'] = {p.name:digest(p) for p in sorted(visual_root.glob('demo_*.hdf5'))}
    save(provenance/'conversion.json', previous)
    save(out/'validation.json', validate(source, out))
    ready = finish(task, run, cohort)
    alias = WORK/('cohort-'+task)
    archive = WORK/('cohort-'+task+'-before-preclosure')
    if not archive.exists():
        archive.symlink_to(old, target_is_directory=True)
    temporary = WORK/('cohort-'+task+'.next')
    temporary.symlink_to(run, target_is_directory=True)
    temporary.replace(alias)
    return ready


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--task', required=True)
    p.add_argument('--run', type=Path, required=True)
    p.add_argument('--previous', type=Path, required=True)
    a = p.parse_args()
    export(a.task, a.run, a.previous, json.loads((a.run/'cohort.json').read_text()))
