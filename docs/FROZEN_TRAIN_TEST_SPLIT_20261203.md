# Frozen OpenVLA / pi0.5 train/test split

This is the actual split frozen on 3 December 2026 for the current 40-task training
campaign, now annotated alongside every dataset. It is **not the last ten episodes**.
There are **1,600 training and 400 test episodes**, with exactly **40 / 10 per task**
and no separate validation set. All indices below are zero-based LeRobot
`episode_index` values (0–49). Do not add or subtract one when loading them.

Dataset source revision: `6c083c3de8e8df6f3526b1e32769f1d13ee32818`.
The published lists were copied from frozen training configurations, not regenerated
to change membership. They match all 40 OpenVLA training protocols, all 40 local
evaluation-plan entries, and all 16 pi0.5 formal protocols created as of the
9 December 2026 audit. Pending pi0.5 tasks use the same frozen task configurations.
No task-success or convergence result is implied by these annotations.

Execution limits and success/failure stopping are defined separately in the
[current campaign evaluation rules](FROZEN_CAMPAIGN_EVALUATION.md). Those limits
do not change episode membership.

## Selection algorithm

1. Within each episode, sort rows by `frame_index`.
2. SHA-256 hash the complete `action` array followed by the complete
   `observation.state` array, each converted to little-endian float32 in row-major
   order. Episode lengths are part of the bytes implicitly; no frames are sampled.
3. Group episodes with identical hashes. Keep each group entirely on one side.
4. Order groups lexicographically by the raw SHA-256 bytes of
   `20261203:<trajectory_sha256>` (UTF-8).
5. Build reachable episode counts in insertion order, starting with `0: []`.
   For each ordered group, iterate a snapshot of existing counts; retain the first
   combination reaching each new count at most 10. The first retained combination
   at count 10 is test; all remaining episodes are train. Sort each final list.

This is a deterministic, fixed-seed, hash-based grouped selection. It is not a
fresh random draw per run or uniform independent episode sampling. Exact duplicate
action/state trajectories cannot straddle train and test; this does not certify
independence of visually similar layouts or near-duplicate trajectories.
Normalization is calculated from training episodes only. Models in this campaign
must use these exact assignments; do not pick checkpoints or tune on the test set.

## Read and verify

Each task's `meta/splits/horizonlogic_20261203.csv` labels all 50 episodes as
`train` or `test`. The adjacent JSON supplies the frozen lists, all fingerprints,
seed, source revision, and SHA-256 of the original server split file.
The [manifest](../splits/horizonlogic_20261203/manifest.json) links all 40 pairs and
records their hashes and original Git object IDs for numeric/episode metadata.

```python
import json
from pathlib import Path
from lerobot.datasets.lerobot_dataset import LeRobotDataset

root = Path("data/01_conditional/single_arm/battery_orientation")
split = json.loads((root / "meta/splits/horizonlogic_20261203.json").read_text())
train = LeRobotDataset("local/battery_orientation", root=root,
                       episodes=split["train"], video_backend="pyav")
```

Apply `split["test"]` only for held-out evaluation. The existing LeRobot
`meta/info.json` `train: 0:50` entry is a storage declaration and is unchanged;
it does not automatically enforce this benchmark split. Existing all-50 dataset
statistics must not substitute for training-only normalization.

## Relationship to other evaluation material

The [6 December proposed evaluation budget](EVALUATION_BUDGET.md) describes a
separate **last-ten (40–49)** protocol. It is not the split used to train the current
OpenVLA or pi0.5 checkpoints. Many of those last-ten episodes are in these models'
training sets, so evaluating these checkpoints on 40–49 must not be reported as
this campaign's held-out result. Adopting that proposal requires a separately
declared compatible training run. Its connector duplicate exclusions and ASPIRE
development partition likewise belong to that proposal, not this split.

The `test scene example` package contains separately sampled development starts;
its scene numbers are not these held-out episode indices. Closed-loop evaluation
requires a verified mapping to the original held-out initial states and an
explicitly pinned scoring version. The annotations change no existing model,
data payload, simulator rule, training budget, or evaluation result.

## Held-out episodes by task

Training episodes are the other 40 indices in 0–49 and are listed explicitly in
each task README and CSV.

| Task | Test episode indices (zero-based) |
|---|---|
| [battery_orientation](../data/01_conditional/single_arm/battery_orientation/README.md#frozen-campaign-split-horizonlogic_20261203) | 6, 8, 13, 20, 21, 23, 29, 30, 41, 43 |
| [bench_assembly](../data/05_ordering/single_arm/bench_assembly/README.md#frozen-campaign-split-horizonlogic_20261203) | 1, 2, 14, 16, 28, 29, 34, 39, 46, 47 |
| [boba_tea_allocation](../data/04_resource_allocation/single_arm/boba_tea_allocation/README.md#frozen-campaign-split-horizonlogic_20261203) | 1, 4, 5, 6, 14, 21, 25, 30, 38, 40 |
| [burger_allocation](../data/04_resource_allocation/single_arm/burger_allocation/README.md#frozen-campaign-split-horizonlogic_20261203) | 15, 21, 27, 29, 34, 36, 38, 41, 45, 47 |
| [connector_recovery](../data/03_branching/single_arm/connector_recovery/README.md#frozen-campaign-split-horizonlogic_20261203) | 1, 5, 10, 13, 31, 33, 41, 44, 46, 48 |
| [delivery_box](../data/01_conditional/single_arm/delivery_box/README.md#frozen-campaign-split-horizonlogic_20261203) | 1, 3, 5, 11, 27, 31, 36, 39, 41, 44 |
| [dishwasher](../data/01_conditional/single_arm/dishwasher/README.md#frozen-campaign-split-horizonlogic_20261203) | 2, 6, 12, 15, 17, 23, 39, 40, 41, 44 |
| [filter_installation](../data/01_conditional/single_arm/filter_installation/README.md#frozen-campaign-split-horizonlogic_20261203) | 11, 17, 19, 21, 24, 25, 27, 34, 38, 42 |
| [flower_vase_allocation](../data/04_resource_allocation/single_arm/flower_vase_allocation/README.md#frozen-campaign-split-horizonlogic_20261203) | 5, 7, 8, 10, 11, 25, 42, 43, 46, 47 |
| [fridge_memory](../data/02_memory/single_arm/fridge_memory/README.md#frozen-campaign-split-horizonlogic_20261203) | 2, 13, 18, 19, 20, 21, 36, 37, 38, 46 |
| [individual_packaging](../data/05_ordering/single_arm/individual_packaging/README.md#frozen-campaign-split-horizonlogic_20261203) | 7, 9, 15, 17, 18, 20, 27, 29, 38, 49 |
| [label_memory](../data/02_memory/single_arm/label_memory/README.md#frozen-campaign-split-horizonlogic_20261203) | 7, 12, 17, 21, 27, 34, 36, 39, 40, 42 |
| [lunchbox_cleanup](../data/03_branching/single_arm/lunchbox_cleanup/README.md#frozen-campaign-split-horizonlogic_20261203) | 11, 14, 18, 24, 27, 28, 32, 33, 46, 48 |
| [mapping_memory](../data/02_memory/single_arm/mapping_memory/README.md#frozen-campaign-split-horizonlogic_20261203) | 1, 5, 7, 15, 19, 29, 31, 39, 43, 44 |
| [picture_frame_assembly](../data/05_ordering/single_arm/picture_frame_assembly/README.md#frozen-campaign-split-horizonlogic_20261203) | 5, 16, 19, 21, 28, 29, 36, 37, 42, 47 |
| [pizza_allocation](../data/04_resource_allocation/single_arm/pizza_allocation/README.md#frozen-campaign-split-horizonlogic_20261203) | 0, 4, 20, 24, 36, 38, 39, 40, 44, 47 |
| [purse_memory](../data/02_memory/single_arm/purse_memory/README.md#frozen-campaign-split-horizonlogic_20261203) | 4, 8, 13, 22, 24, 27, 31, 32, 34, 41 |
| [shelf_assembly](../data/05_ordering/single_arm/shelf_assembly/README.md#frozen-campaign-split-horizonlogic_20261203) | 1, 3, 7, 9, 12, 18, 27, 32, 42, 45 |
| [table_setting](../data/03_branching/single_arm/table_setting/README.md#frozen-campaign-split-horizonlogic_20261203) | 0, 1, 13, 15, 21, 23, 28, 31, 34, 41 |
| [task13_container_transfer](../data/02_memory/dual_arm/task13_container_transfer/README.md#frozen-campaign-split-horizonlogic_20261203) | 1, 2, 6, 7, 12, 19, 21, 33, 35, 38 |
| [task14_weight_sorting](../data/02_memory/dual_arm/task14_weight_sorting/README.md#frozen-campaign-split-horizonlogic_20261203) | 13, 22, 23, 25, 27, 36, 41, 45, 48, 49 |
| [task15_display_restore](../data/02_memory/dual_arm/task15_display_restore/README.md#frozen-campaign-split-horizonlogic_20261203) | 0, 5, 17, 18, 20, 25, 27, 29, 43, 45 |
| [task16_batch_delivery](../data/02_memory/dual_arm/task16_batch_delivery/README.md#frozen-campaign-split-horizonlogic_20261203) | 2, 7, 16, 19, 20, 24, 27, 30, 39, 48 |
| [task21_table_cleaning](../data/03_branching/dual_arm/task21_table_cleaning/README.md#frozen-campaign-split-horizonlogic_20261203) | 12, 15, 19, 23, 26, 27, 29, 33, 43, 48 |
| [task22_lamp_clamping](../data/03_branching/dual_arm/task22_lamp_clamping/README.md#frozen-campaign-split-horizonlogic_20261203) | 0, 6, 8, 9, 14, 34, 37, 38, 39, 44 |
| [task23_candy_packing](../data/03_branching/dual_arm/task23_candy_packing/README.md#frozen-campaign-split-horizonlogic_20261203) | 1, 2, 11, 14, 24, 35, 39, 43, 47, 49 |
| [task24_jam_jars](../data/03_branching/dual_arm/task24_jam_jars/README.md#frozen-campaign-split-horizonlogic_20261203) | 2, 7, 11, 14, 28, 31, 42, 43, 46, 48 |
| [task28_plant_repotting](../data/04_resource_allocation/dual_arm/task28_plant_repotting/README.md#frozen-campaign-split-horizonlogic_20261203) | 11, 17, 20, 22, 27, 29, 31, 40, 41, 46 |
| [task29_cake_decoration](../data/04_resource_allocation/dual_arm/task29_cake_decoration/README.md#frozen-campaign-split-horizonlogic_20261203) | 2, 6, 8, 10, 19, 24, 25, 35, 42, 45 |
| [task30_shelf_display](../data/04_resource_allocation/dual_arm/task30_shelf_display/README.md#frozen-campaign-split-horizonlogic_20261203) | 6, 15, 20, 21, 24, 25, 26, 27, 34, 43 |
| [task31_repair_kit](../data/04_resource_allocation/dual_arm/task31_repair_kit/README.md#frozen-campaign-split-horizonlogic_20261203) | 2, 3, 11, 13, 17, 24, 27, 37, 39, 44 |
| [task37_tea_storage](../data/05_ordering/dual_arm/task37_tea_storage/README.md#frozen-campaign-split-horizonlogic_20261203) | 0, 2, 7, 16, 25, 32, 39, 42, 46, 49 |
| [task38_toy_bridge](../data/05_ordering/dual_arm/task38_toy_bridge/README.md#frozen-campaign-split-horizonlogic_20261203) | 3, 11, 12, 19, 23, 29, 31, 38, 44, 46 |
| [task39_picture_frame](../data/05_ordering/dual_arm/task39_picture_frame/README.md#frozen-campaign-split-horizonlogic_20261203) | 3, 7, 8, 15, 21, 25, 33, 35, 44, 47 |
| [task40_bento_packing](../data/05_ordering/dual_arm/task40_bento_packing/README.md#frozen-campaign-split-horizonlogic_20261203) | 0, 1, 3, 6, 13, 17, 23, 35, 37, 43 |
| [task5_toolbox_sorting](../data/01_conditional/dual_arm/task5_toolbox_sorting/README.md#frozen-campaign-split-horizonlogic_20261203) | 1, 2, 5, 8, 13, 24, 27, 38, 44, 49 |
| [task6_tool_retrieval](../data/01_conditional/dual_arm/task6_tool_retrieval/README.md#frozen-campaign-split-horizonlogic_20261203) | 1, 8, 11, 14, 22, 26, 28, 43, 46, 48 |
| [task7_breakfast_table](../data/01_conditional/dual_arm/task7_breakfast_table/README.md#frozen-campaign-split-horizonlogic_20261203) | 6, 9, 10, 12, 18, 21, 25, 29, 47, 49 |
| [task8_vacuum_dustcup](../data/01_conditional/dual_arm/task8_vacuum_dustcup/README.md#frozen-campaign-split-horizonlogic_20261203) | 3, 13, 15, 16, 18, 21, 26, 30, 39, 40 |
| [water_recovery](../data/03_branching/single_arm/water_recovery/README.md#frozen-campaign-split-horizonlogic_20261203) | 21, 24, 25, 31, 33, 34, 39, 41, 46, 48 |
