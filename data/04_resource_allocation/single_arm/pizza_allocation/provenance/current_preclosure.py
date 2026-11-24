"""Trim pre-closure waits from an already validated, improved trajectory.

Historical replay evidence is bound to identical arrays and context. Every
changed trajectory is simulated and freshly action-replayed before selection.
"""
from pathlib import Path
import argparse, json, hashlib, sys, copy, shutil
import conservative_episode as base
from preclosure_targets import run_targets
import h5py
import numpy as np

sys.path.insert(0, str(base.WORK))
import retime_water as water

SUPPORTED = {'battery_orientation', 'delivery_box', 'connector_recovery',
             'table_setting', 'individual_packaging', 'pizza_allocation',
             'flower_vase_allocation', 'water_recovery'}


def main(a):
    assert a.task in SUPPORTED
    source = a.source.resolve()
    assert source.name == 'source.hdf5' and source.exists()
    base.TASKS = copy.deepcopy(base.TASKS)
    base.TASKS[a.task]['source'] = str(source)
    Parent = base.Episode

    class CurrentEpisode(Parent):
        def __init__(self, task, number):
            super().__init__(task, number)
            self.kind = ('resource' if task in base.resource.DYNAMIC else
                         'joint' if task in base.joint.SUPPORTED else
                         'water' if task == 'water_recovery' else 'osc')
            if self.kind == 'joint':
                assert Path(self.attrs['tempo_original_recording_folder'], 'sources/assets').is_dir()
            if self.kind == 'water':
                self.volume_keys = json.loads(self.attrs['volume_keys'])
                self.new_volumes = []
                with h5py.File(source) as f:
                    g = f['data'][self.key]
                    self.volumes = g['volumes_ml'][:]
                    self.terminal_volumes = g['terminal_volumes_ml'][:]

        def make(self):
            if self.kind != 'water':
                return super().make()
            e = water.make(self.attrs)
            water.restore(e, self.xml, self.states[0], self.initial)
            return e

        def context(self, e):
            if self.kind == 'water':
                return copy.deepcopy(e.export_episode_context())
            return super().context(e)

        def status(self, e):
            if self.kind == 'water':
                return e.evaluator_status()
            return super().status(e)

        def candidate_action(self, e, source_index, output_index):
            if self.kind == 'water':
                self.new_volumes.append([e.volume[k] for k in self.volume_keys])
            return super().candidate_action(e, source_index, output_index)

        def previous_source_evidence(self):
            recorded = base.ROOT / str(self.attrs['source_path'])
            proof = recorded.parent / 'replay_check.json'
            result_path = recorded.parent / 'result.json'
            old = json.loads(proof.read_text())
            result = json.loads(result_path.read_text())
            assert old['replay_passed'] and old['metric_success']
            assert result['success'] and not result.get('reason')
            assert recorded.stat().st_mtime <= proof.stat().st_mtime
            h = hashlib.sha256()
            with h5py.File(recorded) as f, h5py.File(source) as current:
                g, now = f['data/demo_1'], current['data'][self.key]
                # All datasets must agree, including volumes and all contexts.
                assert set(g.keys()) == set(now.keys())
                for name in g:
                    assert np.array_equal(g[name][:], now[name][:]), name
                    base.digest_value(h, g[name][:])
                for name in ('model_file', 'initial_context', 'final_context',
                             'history_context', 'volume_keys', 'tempo_original_recording_folder'):
                    assert g.attrs.get(name) == now.attrs.get(name), name
                    base.digest_value(h, g.attrs.get(name))
            report = dict(old, original_evidence_reused=True,
                          evidence_path=str(proof),
                          evidence_sha256=hashlib.sha256(proof.read_bytes()).hexdigest(),
                          current_source_payload_sha256=h.hexdigest(),
                          prior_attempt_arrays_and_context_identical=True,
                          validation_origin='Earlier exact replay of identical improved trajectory; not a fresh original replay',
                          contact_inspection='Unknown contacts conservatively protected; stationary scene required for every cut')
            n = len(self.actions)
            return report, dict(contacts=np.ones(n, bool), stationary=np.zeros(n, bool))

        def replay(self, folder, states, actions, terminal, contexts, expected, collect=False):
            if collect:
                return self.previous_source_evidence()
            if self.kind != 'water':
                return super().replay(folder, states, actions, terminal, contexts, expected, collect)
            e = self.make()
            try:
                volumes = np.asarray(self.new_volumes)
                terminal_volumes = np.asarray([expected['volume'][k] for k in self.volume_keys])
                report = water.check(e, self.xml, states, actions, terminal, self.initial,
                                     expected, self.volume_keys, volumes, terminal_volumes)
            finally:
                e.close()
            return report, {}

        def write(self, folder, states, actions, terminal, contexts, final, indices, result):
            super().write(folder, states, actions, terminal, contexts, final, indices, result)
            if self.kind == 'water':
                original = len(actions) == len(self.actions) and np.array_equal(actions, self.actions)
                volumes = self.volumes if original else np.asarray(self.new_volumes)[:len(actions)]
                terminal_volumes = self.terminal_volumes if original else np.asarray([final['volume'][k] for k in self.volume_keys])
                with h5py.File(folder/'demo.hdf5', 'a') as f:
                    g = f['data/demo_1']
                    g.create_dataset('volumes_ml', data=volumes, compression='gzip')
                    g.create_dataset('terminal_volumes_ml', data=terminal_volumes)

    base.Episode = CurrentEpisode
    # The target wrapper delegates joint/water actions to this subclass too.
    run_targets(a, base)
    shutil.copy2(__file__, a.out / Path(__file__).name)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--task', choices=sorted(SUPPORTED), required=True)
    p.add_argument('--episode', type=int, required=True)
    p.add_argument('--source', type=Path, required=True)
    p.add_argument('--out', type=Path, required=True)
    main(p.parse_args())
