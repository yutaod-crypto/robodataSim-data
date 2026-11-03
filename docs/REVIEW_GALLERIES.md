# Demonstration galleries and reusable template

![Dishwasher-style three-camera review gallery](figures/review_gallery.jpg)

The review pages follow the original dishwasher display: dark background, numbered
example buttons, expandable starting-layout thumbnails, speed control and a next
example button. Each single-arm Category 1 task shows the **actual three-camera LeRobot
videos**: default wrist, lower wrist and ego. The thumbnail strip uses recorded ego
images, not an inferred layout diagram. It is a video review, not an interactive
MuJoCo simulation. It does not assign new human-review or policy-success labels.

## Open the uploaded examples

1. Clone this private repository with an authorized account and Git LFS installed.
2. Run `git lfs pull` in the checkout to download the video and Parquet payloads.
3. Open `docs/review/index.html` in a browser and select a task.
4. Choose an example, then press **Play**. All three views share the time slider
   and speed selector. **Restart** returns to the episode start; **Next example**
   selects the next recording. Playback stops at the episode boundary.

GitHub's file viewer displays HTML source rather than running the page. These
pages need the downloaded repository; downloading only `watch.html` is insufficient.
Paths are relative, all metadata is embedded, and there are no CDN dependencies or
hardcoded localhost links. If a browser restricts local media, serve the checkout
with `python docs/review_template/serve_review.py .` and open
`http://127.0.0.1:8000/docs/review/index.html` on that computer.
This loopback-only server supports byte-range requests for fast seeking in large
video shards. Python's basic `http.server` does not provide that support.

## Reuse or update the template

Files included in this repository:

| File | Purpose |
| --- | --- |
| `docs/review_template/review_template/watch.html` | Shared dishwasher-style layout and player |
| `docs/review_template/build_review.py` | Generates all task galleries from `catalog.json` |
| `docs/review_template/serve_review.py` | Optional local server with MP4 seeking support |
| `data/<category>/<arm>/<task>/review/watch.html` | Generated task page with episode metadata |
| `data/<category>/<arm>/<task>/review/thumbnails/` | Actual first-frame previews for all three cameras |
| `docs/review/index.html` | Entry point linking Category 1 and the dual-arm dataset index |

The legacy generator supports the three-camera single-arm schema only. Do not
run it against the current mixed single-arm/dual-arm catalog. For a staging copy
containing only compatible single-arm entries, use `pyarrow`, `av` and `Pillow`:

```bash
python docs/review_template/build_review.py .
sha256sum -c SHA256SUMS
```

The generator expects each catalog dataset to provide `path`, `task`, `episodes`,
`fps`, and the existing `files` checksum list. Each task must contain LeRobot v3
`meta/info.json`, `meta/episodes/**/*.parquet`, and `provenance/conversion.json`
with ordered `episodes` entries (`source_demo`, `frames`, optional `seed`). It
uses `info.video_path` and each episode's per-camera chunk/file indices and
`from_timestamp`/`to_timestamp`. The three required image keys are
`observation.images.robot0_eye_in_hand`, `observation.images.wrist_lower`, and
`observation.images.ego`. Missing seeds stay absent in the display.

The generator checks existing non-review payload hashes before generating pages.
It updates review links, task file manifests and `SHA256SUMS`; it does not rewrite
videos, observations, actions or source provenance. It extracts JPEG thumbnails
from the actual episode start frames using PyAV. Re-run it **after** packaging
new tasks, so the index and manifests describe the final packaged contents.

Template tokens: `@@TITLE@@`, `@@COUNT@@`, `@@FPS@@`, `@@DEMOS@@`. The last is an
embedded JSON list with each episode's instruction, source, seed, duration, fps
and three `views` entries (`src`, `start`, `end`, `poster`). `src` and `poster`
are relative to the generated page. Adapt navigation links if changing hierarchy.

The current Category 1 galleries reference separate episode MP4s with zero start
offsets. The player also supports offsets in older concatenated video shards. It corrects secondary-camera drift over 120 ms;
browser playback is approximate, not a frame-accurate annotation tool. Original
20 Hz training timestamps are unchanged. Use the LeRobot loader for aligned
training samples. Review galleries require no new simulator execution.

Before publishing a new gallery, verify example counts, first and last examples,
shard transitions, time seeking, speed changes, next/restart controls, and that
each video stops at its episode boundary. Confirm data checksums and review the
Git diff before pushing. Keep private data in the private repository.

## Historical pilot gallery checks (2026-10-21)

All 42 episode selectors were exercised in Chromium across battery orientation
(10), dishwasher (10), delivery box (10), and filter installation (12). All three
camera streams loaded at each selected episode's start. Playback and next-example
wraparound were checked for all four tasks. The dishwasher's final example also
verified different shard files across cameras, 4× playback, seeking and stopping
at the episode end. The 64 previously published non-README files retained their
original SHA-256 hashes. These are player and data-integrity checks, not a new
visual assessment of demonstration success.

## Category 1 replacement (2026-11-02)

Each of the four galleries now contains 50 episodes with three separate camera
files per episode. The earlier 42-selector browser check above describes the
pilot release; it is not a new browser check of all 200 replacement episodes.
