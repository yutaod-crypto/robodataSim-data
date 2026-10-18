# Benchmark dataset organization and private publication

18 October 2026 — requested private repository: **robodataSim-data**.
The initial release contains only the validated dishwasher LeRobot conversion.
Other categories have reserved folders, not claims of converted datasets.

## Repository layout

```text
robodataSim-data/
  README.md
  catalog.json
  SHA256SUMS
  .gitattributes
  docs/
  data/
    01_conditional/
      single_arm/
        dishwasher/                 # One complete LeRobot dataset root
          data/                     # Parquet signals and actions
          meta/                     # Schema, language, episode offsets, statistics
          videos/                   # Three synchronized RGB streams
          provenance/               # Conversion settings and source mapping
          validation.json
          README.md
      dual_arm/                     # Reserved; no converted dual-arm data yet
    02_memory/{single_arm,dual_arm}/
    03_branching/{single_arm,dual_arm}/
    04_resource_allocation/{single_arm,dual_arm}/
    05_ordering/{single_arm,dual_arm}/
```

Use underscores in directory names. Each task retains the standard LeRobot
internal structure; the outer hierarchy organizes tasks without breaking loading.
Point `LeRobotDataset(root=...)` at the **task** directory. These five category
names match the current project. Do not merge different controllers or arm counts
into one dataset without a documented feature/action mapping.

## What other benchmarks do

| Project | Organization / data | Relevant practice for this benchmark |
|---|---|---|
| [LIBERO](https://github.com/Lifelong-Robot-Learning/LIBERO#datasets) | Task suites, with a download script selecting a suite; Hugging Face downloads are supported separately from the GitHub code checkout. | Category/task catalog and selective downloads. |
| [robomimic](https://robomimic.github.io/docs/datasets/overview.html) | HDF5 datasets with per-demonstration groups, observations/actions and environment metadata; filter keys can identify subsets. | Preserve source trajectories and environment configuration; define splits explicitly. |
| [FurnitureBench](https://clvrai.github.io/furniture-bench/docs/tutorials/dataset.html) | Google Drive downloads grouped by low/medium/high reset randomness and furniture; per-demonstration pickle contains observations, actions and annotations. | Record reset difficulty and embodiment separately from task identity. |
| [LeRobot v3](https://huggingface.co/docs/lerobot/v0.4.4/lerobot-dataset-v3) | Parquet signals, multi-camera MP4 files and relational episode metadata; supports Hugging Face distribution and PyTorch loading. | Keep this standard format within every task directory. |

The common pattern is a documented code/data interface and explicit metadata;
there is no universal benchmark folder layout. Large recordings are often
distributed through a dataset host rather than ordinary Git objects. Our proposed
outer hierarchy is a project choice, while the inner LeRobot format is standard.

## GitHub storage choice

For the requested private GitHub repository, track MP4, Parquet, HDF5 and NumPy
binary files with **Git LFS**. Text documentation and manifests stay in ordinary
Git. LFS stores pointers in Git and the binary payload separately; recipients
need `git lfs pull` after cloning. See [GitHub's LFS documentation](https://docs.github.com/en/repositories/working-with-files/managing-large-files/about-git-large-file-storage).
Storage/transfer allowances and per-file limits depend on the account. The
publisher does not enable paid billing or raise spending limits.

For a larger public release, a GitHub code/catalog repository plus a dataset host
such as Hugging Face would be easier to scale. That is a future option, not an
authorized extra upload in the current request.

## Publication contract

- Package complete, validated episodes only. Do not upload staging directories,
  failed smoke tests, virtual environments, caches or credentials.
- Preserve the full per-task schema, camera calibration, controller convention,
  source hash and episode-to-source mapping. Add file checksums and a task catalog.
- Keep task metrics, human review, technical validation and policy performance
  as separate claims. Do not invent a held-out split for ten development episodes.
- Record license status rather than assigning third-party assets or source data
  a new license implicitly. The initial repository is private; redistribution
  terms require a separate review before a public release.
- Verify the authenticated GitHub owner and **private** visibility before any
  upload. Never fall back to a public repository or force-push remote changes.

## Local preparation and upload

Preparation location: `exports/github/robodataSim-data/`.
The following commands run in the original robosuite workspace, not the published
data-only checkout. Verified GitHub CLI and Git LFS binaries are installed locally
under `.tools/bin`; the publisher adds that directory to its process PATH.

```bash
# Prepare documentation and category folders now; add data when it validates.
python3 custom_tasks/lerobot_pipeline/package_github.py --wait

# After preparation, authenticate locally if needed. Do not paste tokens in chat.
.tools/bin/gh auth login --hostname github.com --git-protocol https --web

# Create the private repository in that account and push the prepared data.
python3 custom_tasks/lerobot_pipeline/publish_github.py
```

The packaging watcher waits for `dishwasher/validation.json`, verifies it is a
full ten-episode conversion and checks the current HDF5 hash before copying data.
It does not upload anything. The publisher requires a completed package and an
accessible GitHub login; publication is not complete until it reports the remote
URL and matching commit. Connecting a GitHub app may expose repository tools,
but it does not automatically establish local Git/LFS credentials.
