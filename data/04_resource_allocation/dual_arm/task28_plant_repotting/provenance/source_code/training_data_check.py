"""Validate the retained training fields; does not claim full soil replay."""
import hashlib
import json
from pathlib import Path
import h5py
import numpy as np


def check_training(root, verify=True):
    root=Path(root);manifest=json.loads((root/'manifest.json').read_text())
    checked=0;external=0
    if verify:
        for rel,digest in json.loads((root/'checksums.json').read_text())['files'].items():
            if not (root/rel).resolve().is_relative_to(root.resolve()):
                external+=1
                continue
            h=hashlib.sha256()
            with (root/rel).open('rb') as stream:
                for block in iter(lambda:stream.read(8*1024*1024),b''):h.update(block)
            assert h.hexdigest()==digest,rel
            checked+=1
    with h5py.File(root/manifest['dataset'],'r') as f:
        assert set(f['data'])=={x['demo_id'] for x in manifest['episodes']}
        for item in manifest['episodes']:
            g=f['data'][item['demo_id']]
            assert 'particle_positions' not in g
            actions=g['actions'][:]
            assert hashlib.sha256(actions.tobytes()).hexdigest()==item['trajectory_hash'],item['demo_id']
            assert len(g['states'])==len(actions)+1
            assert np.isfinite(actions).all()
            for k in range(0,len(g['states']),256):assert np.isfinite(g['states'][k:k+256]).all()
    return {'pass_':True,'mode':'training_data_validation','episodes':len(manifest['episodes']),
            'internal_files_verified':checked,'external_video_files_outside_delivery':external,
            'full_soil_replay_checked':False,'full_soil_replay_supported':False}
