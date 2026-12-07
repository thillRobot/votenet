# Custom-features VoteNet results (2026-12-04)

## Runs
All runs: classes inside_fillet, inside_corner, outside_fillet, outside_corner; 1plateA + 2plateA + 3plateA parts
sized like the idetc2025 RealSense scans; 200 pts/unit^2; 40k points per scene; 180 epochs (~40 min).

| run | data dir (`/home/votenet_ws/...`) | what changed |
|---|---|---|
| small | `data_small_20261204` | 864 parts, every side of each part sampled |
| sv | `data_sv_20261204` | + single camera view (ray-cast visibility) |
| layout | `data_layout_20261204` | 972 parts, + random upright placement on 2plateA (incl. L joints), +-180 deg rotation augmentation (had a corner-label bug, fixed after) |
| r1 | `data_r1_20261204` | + fillet radius 0.5 / 1.0 (was 0.25 / 0.5), corner-label fix |
| r3 | `data_r3_20261204` | 1458 parts: fillet radius 0.5 / 0.75 / 1.0 (current `params.py`) |

## Synthetic test set, AP@0.25 (AP@0.5)
Each run's test set is different (harder from left to right), so these are not directly comparable.

| class | small | sv | layout | r1 | r3 |
|---|---|---|---|---|---|
| inside_fillet | 0.89 (0.57) | 0.80 (0.32) | 0.46 (0.05) | 0.55 (0.19) | 0.58 (0.26) |
| inside_corner | 0.92 (0.64) | 0.79 (0.59) | 0.66 (0.02) | 0.54 (0.43) | 0.75 (0.73) |
| outside_fillet | 0.85 (0.20) | 0.60 (0.14) | 0.35 (0.01) | 0.28 (0.00) | 0.46 (0.03) |
| outside_corner | 0.28 (0.01) | 0.21 (0.01) | 0.21 (0.01) | 0.18 (0.01) | 0.21 (0.00) |

## Real scans (22 cropped idetc2025 scans, 33 joints), conf >= 0.3
No hand labels exist, so joints are estimated from the scans: fit the plate planes, take where two plates meet
(`scripts/real_joints.py`, saved in `scripts/real_scan_joints.json`). A joint is found if inside_fillet boxes along it
cover at least half its length; a fillet box is correct if at least half of it runs along a joint (`scripts/real_score.py`).

| run | scans | joints found | fillet boxes on a joint |
|---|---|---|---|
| small | original | 24/33 (0.73) | 40/51 (0.78) |
| small | resampled 200 | 20/33 (0.61) | 34/61 (0.56) |
| sv | original | 14/33 (0.42) | 21/44 (0.48) |
| sv | resampled 200 | 16/33 (0.48) | 29/59 (0.49) |
| layout | original | 9/33 (0.27) | 10/24 (0.42) |
| layout | resampled 200 | 11/33 (0.33) | 16/27 (0.59) |
| **r1** | original | 15/33 (0.45) | 18/19 (0.95) |
| **r1** | **resampled 200** | **22/33 (0.67)** | **31/36 (0.86)** |
| r3 | original | 14/33 (0.42) | 18/33 (0.55) |
| r3 | resampled 200 | 23/33 (0.70) | 29/57 (0.51) |

Images: `real_pred_<run>_scans_<original|resampled200>.png` (red dashed lines = estimated joints).
Real scans resampled to 200 pts/unit^2: `/home/votenet_ws/real_scans_200` (`scripts/resample_scans.py`).

## Notes
- r3 finds 14 of 16 two-plate joints on the resampled scans (r1: 11), but places more stray fillet boxes;
  r1 has the best balance. One training run each, so differences of a few joints are within run-to-run noise.
- Real joints look rounded: scan points stay 0.2-0.45 away from the plate-intersection line, i.e. fillet radius ~0.5-1.0
  (or sensor smoothing). Moving the synthetic radius from 0.25/0.5 to 0.5/1.0 (r1) gave the biggest real-scan gain.
- Synthetic test scores went down as the data got more varied, while real-scan results went up for r1: the synthetic
  test set stopped being a good proxy for real performance once it became harder than the real scans.
- Images made before 2026-12-04 ~16:00 drew predicted boxes in VoteNet's camera frame (x,-z,y) instead of the
  scan frame, so boxes looked misplaced; all images here are redrawn with the fix.

## sensor_data scans (2026-12-05)
`custom_features/CustomFeatures/sensor_data/realsense_images` holds the same scans as `demo_files/idetc2025_scans`, except `2plateD_fig9`, which differs (found by both models).
`sensor_data/archive` has 4 less-cropped 3plateA scans (plates ~10 units). Joints found / fillet boxes on a joint, conf >= 0.3:

| scans | r1 | r3 |
|---|---|---|
| archive as-is | 0/12 | 1/12 |
| archive as-is, resampled 200 | 1/12 | 0/12 |
| archive cropped to 9-unit cube at corner | 2/12 (2/4) | 8/12 (8/9) |
| **archive cropped + resampled 200** | **8/12 (10/11)** | 7/12 (7/21) |

Large uncropped scenes are outside what the model was trained on; cropping near the part fixes it.
Images: `real_pred_*_sensor_data_*.png`. Data: `/home/votenet_ws/real_scans_200/sensor_data_new/`.

## realsense_images + load-time augmentation (2026-12-05)
Test set is now `sensor_data/realsense_images` (20 scans, 31 joints; resampled copies + joints in `/home/votenet_ws/real_scans_200_realsense`).
`aug` = r3 data, retrained with new load-time augmentation in `custom_features_dataset.py`: point thinning (70% of loads keep 15-100% of points),
per-load jitter (sigma 0-0.03), +-5 deg tilt about x/y, and height feature recomputed after augmentation (was stale after scaling).
Checkpoint: `/home/votenet_ws/data_r3_20261204/log_train_aug/checkpoint.tar`. Joints found / fillet boxes on a joint, conf >= 0.3:

| model | original scans | resampled 200 |
|---|---|---|
| r1 | 14/31 (0.45) / 20/22 (0.91) | 23/31 (0.74) / 31/36 (0.86) |
| r3 | 12/31 (0.39) / 16/27 (0.59) | 23/31 (0.74) / 32/52 (0.62) |
| **aug** | **25/31 (0.81) / 42/46 (0.91)** | 24/31 (0.77) / 42/52 (0.81) |

Resampling is no longer needed with `aug`. Remaining misses: mostly the vertical joint of 3-plate parts (stacks of short boxes), and 2plateD_fig1 on the original scan.
Synthetic test AP@0.25 (aug): inside_corner 0.75, inside_fillet 0.59, outside_fillet 0.24, outside_corner 0.15.

## Part-type mix and 3-plate layout (2026-12-05)
All with the load-time augmentation above. Real scans = `realsense_images`, original (not resampled), conf >= 0.3.

| run | data | joints found | vertical | horizontal | fillet boxes on a joint | other-class boxes | synthetic AP@0.25 inside_fillet / inside_corner |
|---|---|---|---|---|---|---|---|
| aug | r3 data: 486 each of 1/2/3-plate | 25/31 (0.81) | 2/5 | 23/26 | 42/46 (0.91) | 9 | 0.59 / 0.75 |
| w1 | `data_w1_20261205`: 1-plate x0.25, 3-plate x2 (1566 parts) | 29/31 (0.94) | 5/5 | 24/26 | 36/48 (0.75) | 7 | 0.68 / 0.77 |

w1 extra boxes are mostly short fillet boxes stacked around the 3-plate corners.
| **w2** | `data_w2_20261205`: w1 + `random_3plate_layout` (1564 parts) | **30/31 (0.97)** | **5/5** | **25/26** | **39/44 (0.89)** | 7 | 0.64 / 0.75 |

Synthetic test split, inside_fillet found at IoU >= 0.25 (vertical / horizontal): aug 0.64 / 0.77, w1 0.87 / 0.80, w2 0.85 / 0.78.
Mean synthetic vertical fillet length: 1.4 (aug, w1) -> 3.3 (w2); real 3-plate vertical joints are ~4.
w2 on the resampled scans: 31/31 joints, 50/59 boxes on a joint.
| w2 repeat | same data as w2, second training run | 31/31 (1.00) | 5/5 | 26/26 | 41/43 (0.95) | 8 | 0.64 / 0.74 |

The repeat confirms w2 (30/31 and 31/31 across two runs). Best checkpoint: `/home/votenet_ws/data_w2_20261205/log_train_w2b/checkpoint.tar`.

## Uncropped scenes (2026-12-05)
`demo_files/idetc2025_scans/transFormed/*.pcd` are the full RealSense scenes (~150 x 165 x 70 units: room, walls, floor, table); the cropped scans were cut from them exactly.
`results/scripts/table_crop.py` crops a scene automatically to the table (largest horizontal plane, ~46-50 x 38-44 units) and what is on it: `/home/votenet_ws/real_scans_tablecrop/`.
w2 (trained without a table) on the table-cropped scenes: 0/33 joints. Next: train with a synthetic table added at load time (`AUG_TABLE_PROB`, `add_table` in custom_features_dataset.py).

## Full scenes without hand cropping (automatic table removal)
Scenes: `demo_files/idetc2025_scans/transFormed/*_transformed.pcd` (whole RealSense view: table, walls, clamps, other objects).
Joints come from the hand-cropped scans (same frame), so 22 scenes, 33 joints. conf 0.3.

| approach | joints found | vertical | horizontal | fillet boxes on a joint |
|---|---|---|---|---|
| w2b on table-cropped scene (`table_crop.py`) | 0/33 | | | 0/0 |
| t1 (trained with synthetic table, prob 0.5) on table-cropped scene | 0/33 | | | 0/0 |
| **w2b + `scripts/scene_infer.py`** (table removed, objects clustered, planarity filter, one inference per object) | **30/33** | 4/5 | 26/28 | 43/63 (0.68) |
| same, no planarity filter (every object on the table) | 25/33 | 4/5 | 21/28 | 32/232 (0.14) |
| t1 + `scene_infer.py` | 26/33 | 3/5 | 23/28 | 42/71 |

Why the synthetic-table training does not work: even on synthetic validation scenes, adding a full-size table (~40 units
across) drops the t1 model from ~12 boxes per scene to ~1 (69% of scenes get none). With 2048 seed points spread over the
table the seeds are ~1 unit apart and only ~5% land on the part, too coarse for fillets. t1 is also slightly worse on the
hand crops (28/31 vs 31/31). Cutting the table away geometrically and running each object on its own keeps seeds dense.

`scene_infer.py` steps: RANSAC table plane -> keep points 0.3-15 above it inside the table's extent -> DBSCAN (eps 1.0)
objects with >=1000 points -> keep objects with >=92% of points on their 4 largest planes (welded plates; clamps/tools
are less planar) -> inference per object -> merge. Settings: `H_MIN` (0.3; 0.5 loses base-plate fillets, 26/33; 0.9 gives
5/33), `PLANAR` (0.92; 0.94 drops some 3-plate parts, 25/33; 0.90 lets clutter in, 30/33 but 43/80 boxes), `MIN_PTS`.
Images: `real_pred_w2b_scenes_auto.png`, `real_pred_w2b_scenes_auto_clutter.png` (clutter scenes, no joints;
in fig1/fig2 clutter the 3-plate part fails the planarity test and is missed).

### Base plate near the table (follow-up)
Parts sit directly on the table: the base plate's top is only ~0.2-0.6 above the fitted table plane (table noise sd ~0.1),
so a single height cut either keeps table noise or cuts off the base-plate top where the horizontal fillets are.
`scene_infer.py` now finds objects with a cut at `H_MIN`=0.5, then adds back points between `LOW`=0.15 and 0.5 only under
each object's own xy footprint (0.25 grid, dilated one cell), so the open table stays out. Object filter is now
planarity >= 0.89 plus size (`MIN_XY`=9 longest side, `MIN_Z`=3 tall) to drop the clamps and the low flat fixture in the
3-plate scenes. Note: the size limits were tuned on these same scenes and would reject a part smaller than 9 units.

| scene_infer settings (w2b) | joints | vertical | horizontal | fillet boxes on a joint |
|---|---|---|---|---|
| cut 0.3, planarity 0.92 (previous) | 30/33 | 4/5 | 26/28 | 43/63 |
| cut 0.3 + low points from 0.15 | 27/33 | 3/5 | 24/28 | 39/60 |
| cut 0.5 + low points from 0.15, planarity 0.92 | 32/33 | 5/5 | 27/28 | 46/107 (clutter objects got in) |
| cut 0.5 + low points from 0.15, planarity 0.94 | 29/33 | 4/5 | 25/28 | 45/68 |
| **cut 0.5 + low points from 0.15, planarity 0.89 + size (new default)** | **31/33** | **5/5** | 26/28 | 46/71 |

Clutter scenes: with the new default only the 3-plate part is kept in all 6 (previously fig1/fig2 lost the part),
see `real_pred_w2b_scenes_auto_clutter.png`.

### Thin table strip in training (t2) — did not help
t2 = w2 data, `AUG_TABLE_PROB=0.5 AUG_TABLE_MARGIN=0.5,2.0` (table only 0.5-2 units around the part), log
`/home/votenet_ws/data_w2_20261205/log_train_t2`. Hand crops: 30/31 joints, 45/50 boxes on a joint (w2b: 31/31, 41/43).
Full scenes with `scene_infer.py` (default settings; `PAD` = units of table kept around each object):

| PAD | t2 joints | t2 boxes on joint | w2b joints | w2b boxes on joint |
|---|---|---|---|---|
| 0 | 26/33 | 39/66 | **32/33** | 45/68 |
| 1 | 28/33 | 49/77 | 26/33 | 40/62 |
| 2 | 26/33 | 48/74 | 24/33 | 34/50 |

w2b with the table removed is still best (31-32/33 between runs). Keeping the table hurts w2b and does not make t2 better.

## Pipe-to-plate welds: circular_fillet class (2026-12-05)
New 6th class `circular_fillet`: the weld ring around the base of a round pipe standing on a plate.
- Generator: `create_pipe_partA` in `datasets/trainingpart.py`. Plate from the usual params; pipe outer radius
  0.5-3, wall 10-30% of the radius, length 2-8, upright (half) or tilted 10-40 deg about the plate x or y axis, random
  spot on the plate. Concave fillet swept around the pipe foot (leg = fillet_radius, at most 0.75x the pipe radius).
  The pipe is an open tube in single-view mode (back half of the ring hidden, as from a real camera).
- Label: one box per ring, flat on the plate, covering the ring plus flat strips (1.5x the leg) on the plate and
  up the pipe; heading 0. The loader keeps the ring's z heading in +-45 deg (round) or +-90 deg (oval), since a ring
  looks the same turned about its axis. Mean size 2.5 x 2.5 x 0.7.
- Dataset `/home/votenet_ws/data_p1_20261205`: same 486 parameter combos, pipe weight 1.0 -> 2093 scenes,
  486 pipe parts. Example parts: `synthetic_pipe_examples.png`.
- Also changed: the loader no longer assumes 19-character scene names (pipeA names are shorter); the result
  scripts read the class count from the checkpoint, so 5-class checkpoints (w2b etc.) still work;
  `scene_infer.py` also accepts objects made of planes plus one cylinder (`PIPES=1`, default; the real-scene score is
  unchanged at 32/33).
- Test without real pipe scans: `/home/votenet_ws/pipe_scenes` = 12 real table scenes with one synthetic pipe part
  each, thinned to scan density (~45 pts/unit^2) with noise and random yaw; `RINGS=.../rings.json` makes
  `scene_infer.py` score rings (found if a circular_fillet box center is within 30% of the ring width and its
  width is 0.5-2x the true width).
- Run p1 (`/home/votenet_ws/data_p1_20261205/log_train_p1`, 6 classes, same training settings as w2b):

| test | p1 | w2b (5 classes) |
|---|---|---|
| synthetic test set, circular_fillet AP@0.25 / AP@0.5 | 0.98 / 0.85 (recall 0.98 / 0.90) | - |
| synthetic, inside_fillet AP@0.25 | 0.63 | 0.64 |
| hand-cropped real scans: joints found | 30/31 (5/5 vertical), 43/52 boxes on a joint | 31/31, 41/43 |
| full real scenes (`scene_infer.py` defaults): joints | 29-30/33 | 31-32/33 |
| pipe test scenes: rings found (see settings below) | 11/12, 12/13 ring boxes on a ring | - |
| real clutter scenes (no pipes): false ring boxes | on the 3-plate part in 2-3 of 6 scenes | - |

- Building the pipe test scenes took three fixes to `make_pipe_scenes.py` (scratchpad): the table extent must be the
  largest piece of the table plane (else pipes landed off the table); parts must sit on the fitted plane (tables
  are tilted up to ~6 deg); and a synthetic part's plate bottom is z=0, not its lowest point (single view hides
  the underside, so the lowest points are the plate top; placing those on the table sank the plate).
- `scene_infer.py` for pipes: the pipe parts' base plates are thin (0.31-0.375) and sit below the 0.5 cut, so the
  object was only the tube. New option `GROW=1` adds the low points (LOW=0.2 .. 0.5) connected to the object
  through other low points < 0.5 apart, so the whole base plate comes back, and checks `MIN_PTS` after growing.
  `CONF_RING` (0.85) is a separate threshold for circular_fillet: on the pipe scenes true rings scored 0.89-1.0
  and false ones (on plate parts) 0.38-0.83 except one at 0.97 (tuned on these 12 scenes only).
  Pipe-scene result 11/12 uses `GROW=1 MIN_XY=5` (the synthetic plates are 5-12 long; with MIN_XY=9: 7/12).
  `GROW` stays off by default: on the plate scenes it scores the same within run-to-run noise (w2b 30/33) but in
  one clutter scene it lost the part.
- Status: rings on synthetic pipes are found reliably, but p1 is slightly worse than w2b on the plate scans and
  makes confident false rings on real 3-plate parts. Use w2b for plate parts. There are no real pipe scans yet;
  a few RealSense scans of pipe-to-plate welds are needed to know if the ring class works on real data.
- Figure: `results/figures/pipe_closeups.png` (p1, GROW=1, MIN_XY=5, ring threshold 0.85).

## Figures for the front page (top-level README.md)
`results/scripts/make_figures.py` writes `results/figures/`:
- `dataset_tiles.png`: 6 random parts of each type from the p1 dataset, with their label boxes
- `real_closeups.png`: w2b detections on 6 hand-cropped RealSense scans, with the joints measured from the scan planes
- `full_scene_pipeline.png`: raw scene -> objects on the table (kept/dropped) -> detections, 3plateA_fig4
- `pipe_closeups.png`: p1 circular_fillet detections on 6 of the pipe test scenes

## Real pipe scans (`demo_files/single_scans/1plate_1tube`)

These are the first real pipe-to-plate scans: two parts (A: pipe diameter about 4.3, B: about 3) on a 0.3-thick plate, three views each. The `*_cropped_scaled40.pcd` versions were run through the full-scene pipeline with the p1 checkpoint. Outputs are in `results/real_pipes/`.

- Ground truth comes from `results/scripts/real_rings.py`. It fits a circle to the pipe wall at heights 1.2–3; the ring centre is placed at the plate top. The output is `results/real_pipes/rings.json`.
- Command: `GROW=1 MIN_XY=5 PLANAR=0.8 RINGS=results/real_pipes/rings.json python results/scripts/scene_infer.py CKPT out.png .../*_cropped_scaled40.pcd`.
  - `PLANAR=0.8` is needed because the part A pipe in fig2 and fig3 scores 0.82–0.86 planarity, below the 0.89 default, so the object was dropped.
- **Repeat runs:** the object segmentation is not deterministic, so the run was repeated 5 times (`p1_real_pipes_repeats.txt`).
  - In **28 of 30** scan-runs there was a ring box scoring ≥0.85 centred on the pipe (within 30% of the pipe diameter).
  - The two misses were both in part A fig1. In those runs the ring box was off-centre by more than 1.3.
  - Off-centre ring boxes scoring ≥0.85 appeared 3 times in 30.
- **Box width** is 1.4–2.4× the pipe diameter. The synthetic label adds the fillet leg plus a margin on each side, so 1.3–1.6× is expected. Part B boxes run large.
- **Straight-fillet boxes:** the pipe wall also triggers `inside_fillet` boxes running up and down the pipe, 0–5 per scan. For pipe parts, keep only the ring boxes.

![real pipes](real_pipes/p1_real_pipes.png)

## Fine-tuning on real scans, tested on held-out parts (ft1)

p1 was fine-tuned on labelled real scans, keeping every view of the test parts out of training.

- **Labels** come from `results/scripts/build_real_ft.py`:
  - Plate joints (plane fits, `joints.json`) become `inside_fillet` boxes 1.0 × 1.0 in cross-section.
  - Pipe rings (circle fit) become `circular_fillet` boxes of width 2·(R + 0.6).
  - Only joints and rings are labelled; real corners and edges count as background.
- **Split, by part** (`real_ft/real_train.txt`, `real_ft/real_test.txt`):
  - Train: 2plateC (2 views), 2plateD (9), pipe part A (3).
  - Test: 2plateB, 3plateA (incl. the 6 clutter scenes), the separate `2plate_fig1` scene, and pipe part B.
- **Training:** started from p1 (epoch 180) and ran 35 more epochs at learning rate 1e-4, on the p1 synthetic set plus real scans oversampled (plates ×15, pipes ×30; about 15% of samples).
  - Output: `/home/votenet_ws/data_ft1_20261206/log_train_ft1`.
  - Synthetic AP is unchanged: circular_fillet 0.98, inside_fillet 0.61.
- **Evaluation:** `results/scripts/ft_eval.sh NAME CKPT`; outputs are in `results/real_ft/`.

Held-out parts only (conf 0.3; ring boxes need 0.85):

| test (held-out parts) | w2b (5-class) | p1 | ft1 |
|---|---|---|---|
| hand crops: joints found | 19/20 | 19/20 | 19/20 (20/20 resampled) |
| hand crops: fillet boxes on a joint | 28/32 (0.88) | 29/35 (0.83) | **26/29 (0.90)** |
| full scenes: joints found | **20/21** | 19/21 | 18/21 |
| full scenes: fillet boxes on a joint | 27/41 (0.66) | 28/36 (0.78) | **24/26 (0.92)** |
| clutter scenes: false ring boxes | - | 2 of 6 scenes | **0 of 6** |
| pipe part B, 5 runs × 3 views: ring box ≥0.85 on the pipe | - | 15/15 | 14/15 (scores 0.84-0.96) |
| pipe part B: ring box width / pipe diameter | - | 1.6-2.7 | 1.7-2.3 |
| pipe part B: straight boxes on the pipe wall | - | 3-5 per view | 0-1 per view |

On the trained-on pipe (part A), ring box widths shrink to 1.3× the pipe diameter, which is about the label width. On the unseen pipe they barely change, so the tighter rings on part A are memorised, not learned. The full-scene miss is `2plate_fig1`, a part not in training. With this few test joints, one joint either way is within noise.

**Verdict:**
- Fine-tuning on a handful of real scans mostly removes false and extra boxes:
  - no false rings on the 3-plate part;
  - far fewer straight boxes on pipe walls;
  - fillet-box precision rises from 0.78 to 0.92 on full scenes.
- Recall stays about the same.
- It doesn't fix the oversized ring boxes on an unseen pipe.
- ft1 is the best single model for mixed plate and pipe scenes; w2b still finds one more plate joint.
- More real pipe parts (different diameters) are what the ring size needs.

![ft1 on the held-out pipe](real_ft/ft1_pipes_partB.png)

## RPLiDAR scans from seam_detection (2026-12-07)

Real scans from [thillRobot/seam_detection](https://github.com/thillRobot/seam_detection) (`main` and `devel` hold the same
scans; only 11 of its 285 point clouds were already here). They come from an RPLiDAR A2 swept by an Aubo arm (i5 for the
tee, i10 for the shapes), not a RealSense. They are ~7x denser than the RealSense scans: ~110 pts/unit^2 on the table (shapes ~102, tee ~137;
RealSense ~15), with points ~0.04 apart along a scan line and lines ~0.1 apart (RealSense: even grid, ~0.15 spacing). `ply_images/`, `cad/`,
`*_blndr*` and `plate_rect_block` are CAD or simulated, so they were not used.

- **Conversion:** `results/scripts/convert_lidar.py` crops the table area around the part (scans are already z up, table
  at z~0, metres), clips z < 0.3 m (a stray line ~0.4 m up), and scales x40. Output: `/home/votenet_ws/external_scans/seam_detection/`.
- **Scenes:** `table_8in10in_tee` x0y24, x4y24_45, longclamps_x4y24_45 (two vertical plates meeting at 90 deg on a base
  plate, plus a long angle/bar at the table edge in every scan); `shape1` (round pipe) and `shape2` (T) at 0/45/60/90 deg;
  `shape3` (square tube) alone and with clutter (pins, aluminium piece, small/large objects, glove).
- **Tee joints** from plane fits (`real_joints.py`) on the tee cut out of each scene above z = 0.9 (table excluded):
  8 joints, 2 vertical, in `external_scans/seam_detection/joints.json`. The repo's own `x0y24.pcd_part2` crop holds only
  one plate face, so it was not used.

Tee scenes (`scene_infer.py`, conf 0.3):

| model | joints found | fillet boxes on a joint | filter off: joints / boxes on a joint |
|---|---|---|---|
| w2b | 1/8 | 1/76 (0.01) | 0/8, 2/112 |
| p1 | 2/8 | 7/45 (0.16) | 1/8, 9/62 |
| ft1 | 1/8 | 3/42 (0.07) | 1/8, 6/61 |

- Boxes on the tee sit along its base but beside the measured joint lines, so few count as on a joint.
- The angle/bar at the table edge passes the object filter and gets 12-40 stacked `inside_fillet` boxes in every scan
  (its inside corner is concave like a fillet, but it is not a weld).

Shape scenes (`GROW=1 MIN_XY=5 MIN_Z=1.5 PLANAR=0.8 MIN_PTS=500 CONF_RING=0.5`; parts are only ~6 units across, so the
default `MIN_XY=9` drops all of them). No joints measured, judged from `lidar/{p1,ft1}_shapes.png`:

- The object finder misses the part in 6 of 17 scenes (shape1 0/45/60 deg, shape3 60 deg, shape3 60 deg 1alum).
- shape1 (round pipe), 90 deg: ft1 puts 2 ring boxes beside the pipe, not around it.
- shape3 (square tube): ring boxes on the square tube in 4 of 9 scenes (ft1) - the weld does loop around the tube, but the
  class is for round pipes.
- Clutter: the large objects in `1large`/`2large` get boxes (ft1: 1 corner + 1 outside_corner, and 6 fillets on the
  vertical clutter piece in `2large`); the glove merges with the part into one object.

**Verdict:** none of the models carries over to these lidar scans: few tee joints found and many boxes on non-weld
objects. Likely causes: the scan-line sampling pattern (nothing like it in training; tested below by thinning), and smaller
parts than the training grid. If lidar matters, the next step is to imitate scan lines in the synthetic data or thinning
augmentation, or to fine-tune on a few labelled lidar scans as ft1 did for the RealSense.

![ft1 on the tee scenes](lidar/ft1_tee_nofilter.png)
![ft1 on the shape scenes](lidar/ft1_shapes.png)

### Thinned lidar scans (2026-12-07)
Does the scan-line pattern or the density cause the failure? The 20 scenes and 3 tee crops were thinned into new
directories (originals untouched) by `results/scripts/thin_scans.py`, at two matched densities, with and without the lines:

| set | method | table density (pts/unit^2) | scan lines |
|---|---|---|---|
| `seam_detection` | original | 107 | yes |
| `seam_detection_rand44` / `_vox15` | random subsample / voxel 0.15 | 45 / 46 | yes / evened out |
| `seam_detection_rand15` / `_vox26` | random subsample / voxel 0.26 | 16 / 19 | yes / evened out |

(Poisson-mesh resampling, `resample_scans.py`, does not work on lidar: the mesh covers only 1-8% of the scan lines.)

Tee crops, network only (`FILES=... JOINTS=... real_score.py`, conf 0.3; 8 joints; repeated runs gave identical numbers):

| set | w2b joints / boxes on a joint | p1 | ft1 |
|---|---|---|---|
| original (107) | 3/8, 4/119 | 3/8, 15/40 | 3/8, 13/47 |
| rand44 (lines) | **5/8**, 8/97 | **5/8, 19/33 (0.58)** | 2/8, 14/33 |
| vox15 (even) | 5/8, 8/111 | 3/8, 18/48 | 2/8, 8/49 |
| rand15 (lines) | 0/8, 3/64 | 3/8, 14/40 | 3/8, 11/33 |
| vox26 (even) | 3/8, 5/82 | 3/8, 15/33 | 1/8, 13/39 |

Full scenes (`lidar_eval.sh`, `MIN_PTS=300`) stay at 0-2/8 for every set: on thinned scenes the object finder often keeps
one object, and in x4y24_45 not always the tee (`lidar/eval_*.txt`).

- Evening out the scan lines does not help: at matched density the line-preserving sets do as well or better.
- Moderate thinning (~45 pts/unit^2) helps a little (p1 3/8 -> 5/8), but every set is far below the RealSense results.
- With only 8 joints in 3 scans, one or two joints either way is noise.
- So the gap is not the sampling pattern. Remaining suspects: the parts themselves (thin base plate, plates meeting
  mid-plate, smaller than the training grid), lidar noise and shadowing at the joint, and the object finder on lidar.
