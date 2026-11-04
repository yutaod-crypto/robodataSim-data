"""Repackage an existing conversion from its cached episodes without rendering.

The input is never overwritten. Full source, timeline and loader validation must
pass before a coordinator can replace the canonical dataset with this output.
"""
import argparse
import hashlib
import json
import shutil
from pathlib import Path

import pyarrow.parquet as pq
from aggregate_episodes import aggregate_episodes
from expansion_registry import ROOT, TASKS
from validate_dishwasher import validate


def digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--task', required=True, choices=TASKS)
    parser.add_argument('--input', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    assert not args.output.exists(), args.output
    manifest = json.loads((args.input / 'provenance/conversion.json').read_text())
    source = ROOT / TASKS[args.task]['source']
    assert digest(source) == manifest['source_sha256']
    candidates = [
        ROOT / 'exports/lerobot/_work/expansion_50' / args.task / 'episodes',
        ROOT / 'exports/lerobot/_work/05_ordering/single_arm' / (args.task + '_expansion50'),
    ]
    episode_root = next((candidate for candidate in candidates
                         if all((candidate / episode['source_demo'] / 'conversion_complete.json').is_file()
                                for episode in manifest['episodes'])), None)
    if episode_root is None:
        raise FileNotFoundError(f'No complete episode cache found for {args.task}: {candidates}')
    roots = []
    for episode in manifest['episodes']:
        root = episode_root / episode['source_demo']
        result = json.loads((root / 'conversion_complete.json').read_text())
        # Canonical provenance may gain descriptive fields during normalization.
        # Every originally recorded cache field must still match exactly.
        assert all(key in episode and episode[key] == value
                   for key, value in result.items()), root
        roots.append(root)
    print('Repacking cached videos, no rendering:', args.task, flush=True)
    aggregate_episodes(manifest['repo_id'], roots, args.output)
    shutil.copytree(args.input / 'provenance', args.output / 'provenance')
    for name in ['aggregate_episodes.py', 'repack_episode_videos.py', 'validate_dishwasher.py']:
        shutil.copy2(Path(__file__).with_name(name), args.output / 'provenance' / name)
    manifest['video_packaging'] = 'one_episode_per_file_zero_offset'
    manifest['repackaged_from'] = str(args.input)
    (args.output / 'provenance/conversion.json').write_text(json.dumps(manifest, indent=2) + '\n')
    # Verify every copied compressed video is byte-identical to its cached
    # episode. Metadata offsets change, but neither pixels nor actions change.
    metadata = pq.read_table(sorted((args.output / 'meta/episodes').rglob('*.parquet'))).to_pylist()
    info = json.loads((args.output / 'meta/info.json').read_text())
    for row, root in zip(metadata, roots, strict=True):
        src_info = json.loads((root / 'meta/info.json').read_text())
        src = pq.read_table(sorted((root / 'meta/episodes').rglob('*.parquet'))).to_pylist()[0]
        for key in info['features']:
            if info['features'][key]['dtype'] != 'video':
                continue
            def video_path(base, template, data):
                return base / template.format(video_key=key, chunk_index=data[f'videos/{key}/chunk_index'], file_index=data[f'videos/{key}/file_index'])
            assert digest(video_path(root, src_info['video_path'], src)) == digest(video_path(args.output, info['video_path'], row))
    print('Video byte identity passed; validating complete timelines and official loader', flush=True)
    report = validate(source, args.output)
    report['repack_video_bytes_match_cache'] = True
    (args.output / 'validation.json').write_text(json.dumps(report, indent=2) + '\n')
    print('REPACK VALIDATED', args.task, flush=True)


if __name__ == '__main__':
    main()
