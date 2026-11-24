"""Aggregate numeric data while keeping video timestamps local to each episode.

LeRobot 0.4.4's PyAV loader compares float32 timestamps. Concatenating long
episodes introduces an extra rounded offset and can exceed its default 100-us
tolerance even when every video frame is correctly aligned. Separate video files
avoid that offset; no frames are re-encoded and no tolerance is relaxed.
"""
import json
from pathlib import Path

import pyarrow.parquet as pq
from lerobot.datasets.aggregate import aggregate_datasets


def aggregate_episodes(repo_id, roots, output):
    roots = [Path(root) for root in roots]
    sizes = []
    for root in roots:
        info = json.loads((root / 'meta/info.json').read_text())
        assert info['total_episodes'] == 1, root
        metadata = pq.read_table(sorted((root / 'meta/episodes').rglob('*.parquet'))).to_pydict()
        for key, values in metadata.items():
            if key.startswith('videos/') and key.endswith('/from_timestamp'):
                assert values == [0.0], (root, key, values)
        sizes.extend(p.stat().st_size for p in (root / 'videos').rglob('*.mp4'))
    assert sizes and min(sizes) > 0
    # The official aggregator rotates before appending when the size threshold
    # is exceeded. Below the smallest source forces a fresh file per episode.
    aggregate_datasets([repo_id] * len(roots), repo_id, roots=roots,
                       aggr_root=Path(output), video_files_size_in_mb=min(sizes) / (2 * 1024**2))
    metadata = pq.read_table(sorted((Path(output) / 'meta/episodes').rglob('*.parquet'))).to_pydict()
    for key, values in metadata.items():
        if key.startswith('videos/') and key.endswith('/from_timestamp'):
            assert all(value == 0.0 for value in values), (key, values)
            prefix = key.removesuffix('/from_timestamp')
            files = list(zip(metadata[prefix + '/chunk_index'], metadata[prefix + '/file_index']))
            assert len(set(files)) == len(roots), (key, files)
