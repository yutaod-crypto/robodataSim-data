# Benchmark dataset organization and private publication

Updated 4 November 2026 — private repository: **robodataSim-data**.
Category 1 contains four single-arm datasets with 50 episodes each (200 total).
Categories 1-3 also contain twelve complete dual-arm datasets with 50 episodes each (600 total). The remaining eight dual-arm tasks in Categories 4-5 retain one-episode samples. Total dual-arm inventory: 608 episodes and 3,040 camera videos.
`catalog.json` is the authoritative inventory of published task roots.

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
      dual_arm/                     # Complete conditional dual-arm datasets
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
  as separate claims. Do not invent a held-out split for development demonstrations.
- Record license status rather than assigning third-party assets or source data
  a new license implicitly. The initial repository is private; redistribution
  terms require a separate review before a public release.
- Verify the authenticated GitHub owner and **private** visibility before any
  upload. Never fall back to a public repository or force-push remote changes.

## Local preparation and upload

Publication checkout in the simulator workspace: `exports/github/robodataSim-data/`.
Canonical single-arm sources: `exports/lerobot/<category>/single_arm/<task>/`.

For updates, first incorporate the remote branch, copy complete validated task
roots, verify source and copied-file hashes, update the matching catalog entries
and `SHA256SUMS`, then verify official loading from the publication checkout.
Preserve unrelated datasets, including their catalog records. Commit and push with
Git LFS, then verify the remote commit. Historical pilot packaging scripts target
the original ten-episode release and must not be used to regenerate this inventory.
