"""Build portable dishwasher-style galleries from a packaged LeRobot catalog.

Usage: python build_review.py /path/to/robodataSim-data
Dependencies: pyarrow, av, Pillow. Does not modify training payloads.
"""
import argparse
import hashlib
import html
import json
from pathlib import Path
import shutil

import av
import pyarrow.parquet as pq


def digest(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def thumbnail(path, seconds, dest):
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        container.seek(int(seconds / stream.time_base), stream=stream, backward=True)
        for frame in container.decode(stream):
            if float(frame.time) >= seconds - 0.001:
                image = frame.to_image()
                image.thumbnail((320, 240))
                image.save(dest, quality=88)
                return
    raise ValueError(f'No frame at {seconds}: {path}')


def build(root):
    catalog = json.loads((root / 'catalog.json').read_text())
    # Verify existing entries before updating the manifest; never bless changed data.
    for ds in catalog['datasets']:
        for item in ds['files']:
            if '/review/' in item['path'] or item['path'].endswith('/README.md'):
                continue
            assert digest(root / item['path']) == item['sha256'], item['path']
    template = Path(__file__).with_name('review_template') / 'watch.html'
    text = template.read_text()
    links = []
    for ds in catalog['datasets']:
        task = root / ds['path']
        info = json.loads((task / 'meta/info.json').read_text())
        conversion = json.loads((task / 'provenance/conversion.json').read_text())
        rows = []
        for p in sorted((task / 'meta/episodes').rglob('*.parquet')):
            rows.extend(pq.read_table(p).to_pylist())
        rows.sort(key=lambda r: r['episode_index'])
        assert len(rows) == ds['episodes'] == len(conversion['episodes'])
        review = task / 'review'
        (review / 'thumbnails').mkdir(parents=True, exist_ok=True)
        demos = []
        for row, source in zip(rows, conversion['episodes']):
            assert row['length'] == source['frames']
            views = []
            for cam in ('robot0_eye_in_hand', 'wrist_lower', 'ego'):
                key = 'observation.images.' + cam
                prefix = 'videos/' + key + '/'
                path = info['video_path'].format(video_key=key,
                    chunk_index=row[prefix + 'chunk_index'], file_index=row[prefix + 'file_index'])
                start, end = row[prefix + 'from_timestamp'], row[prefix + 'to_timestamp']
                assert abs(end - start - row['length'] / ds['fps']) < 0.001
                poster = f'thumbnails/episode_{row["episode_index"]:03d}_{cam}.jpg'
                thumbnail(task / path, start, review / poster)
                views.append(dict(src='../' + path, start=start, end=end, poster=poster))
            demos.append(dict(episode_index=row['episode_index'], source=source['source_demo'],
                seed=source.get('seed'), instruction=' '.join(row['tasks']),
                duration=row['length'] / ds['fps'], fps=ds['fps'], views=views))
        title = ds['task'].replace('_', ' ').title()
        page = text.replace('@@TITLE@@', html.escape(title)).replace('@@COUNT@@', str(len(rows)))
        page = page.replace('@@FPS@@', str(ds['fps'])).replace('@@DEMOS@@', json.dumps(demos).replace('<', '\\u003c'))
        (review / 'watch.html').write_text(page)
        readme = task / 'README.md'
        marker = '\n<!-- demonstration-review -->\n'
        base = readme.read_text().split(marker)[0].rstrip()
        readme.write_text(base + marker + '\n[Review all examples in three camera views](review/watch.html). '
            'After cloning and running `git lfs pull`, open this HTML file in a browser. '
            'GitHub displays its source; it does not run the player. '
            'See [review guide](../../../../docs/REVIEW_GALLERIES.md).\n')
        ds['review'] = str(Path(ds['path']) / 'review/watch.html')
        ds['files'] = [dict(path=str(p.relative_to(root)), bytes=p.stat().st_size, sha256=digest(p))
                       for p in sorted(task.rglob('*')) if p.is_file()]
        links.append(f'<li><a href="../../{ds["review"]}">{html.escape(title)}</a> · {len(rows)} examples</li>')
        print(f'{ds["task"]}: {len(rows)} episodes, three cameras', flush=True)
    index = root / 'docs/review/index.html'
    index.parent.mkdir(parents=True, exist_ok=True)
    index.write_text('<!doctype html><html lang="en"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">'
        '<title>Demonstration review</title><style>body{max-width:1000px;margin:40px auto;padding:20px;background:#15191e;color:#eef2f6;font:18px system-ui}'
        'a{color:#8ed5ff}li{margin:20px 0}</style><h1>Demonstration review</h1>'
        '<p>Dishwasher-style galleries · default wrist, lower wrist and ego views.</p><ul>' + ''.join(links) + '</ul>'
        '<p>Open this downloaded file after <code>git lfs pull</code>. No internet or simulation installation is needed for playback.</p></html>')
    catalog['review_index'] = 'docs/review/index.html'
    (root / 'catalog.json').write_text(json.dumps(catalog, indent=2) + '\n')
    (root / 'SHA256SUMS').write_text(''.join(f"{f['sha256']}  {f['path']}\n" for d in catalog['datasets'] for f in d['files']))
    marker = '\n<!-- demonstration-review -->\n'
    readme = root / 'README.md'
    readme.write_text(readme.read_text().split(marker)[0].rstrip() + marker + '\n## Review demonstrations\n\n'
        '[Open the four-task review index](docs/review/index.html). Each gallery uses the dishwasher display format with numbered examples, '
        'starting-layout thumbnails, three camera views, seeking and 1×/2×/4× playback.\n\n'
        'GitHub displays HTML source. After cloning and `git lfs pull`, open `docs/review/index.html` in your browser. '
        'Keep the repository folders together. See the [template and generation guide](docs/REVIEW_GALLERIES.md).\n')
    bundle = root / 'docs/review_template'
    (bundle / 'review_template').mkdir(parents=True, exist_ok=True)
    if Path(__file__).resolve() != (bundle / 'build_review.py').resolve():
        shutil.copy2(__file__, bundle / 'build_review.py')
    if template.resolve() != (bundle / 'review_template/watch.html').resolve():
        shutil.copy2(template, bundle / 'review_template/watch.html')
    server = Path(__file__).with_name('review_template') / 'serve_review.py'
    if not server.exists():
        server = Path(__file__).with_name('serve_review.py')
    if server.resolve() != (bundle / 'serve_review.py').resolve():
        shutil.copy2(server, bundle / 'serve_review.py')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('root', type=Path)
    build(parser.parse_args().root.resolve())
