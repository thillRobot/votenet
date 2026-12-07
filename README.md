# FeatureNet: finding weld joints in 3D scans with VoteNet

> Built on **[VoteNet](https://github.com/facebookresearch/votenet)** by
> [Charles R. Qi](http://charlesrqi.com), Or Litany, Kaiming He and Leonidas Guibas (Facebook AI Research and
> Stanford University). The network, training and evaluation code come from their repository; this project adds the
> synthetic weld dataset, 3-angle box headings, augmentation for real depth-camera scans, and the real-scan tools.
> Their original README is kept in [doc/votenet_README.md](doc/votenet_README.md).

FeatureNet finds weld features (fillets and corners where plates meet) in point clouds from a depth camera
(Intel RealSense). It is [VoteNet](https://github.com/facebookresearch/votenet) (Qi et al., ICCV 2019) trained on
**synthetic** parts: plates and pipes are generated with known geometry, so every weld is labeled automatically,
and the trained network is then used on real scans.

The method is described in our paper (see [Citation](#citation)):
T. Hill and S. Canfield, **Feature Detection From Point Clouds of Manufacturing Parts for Automated Weld Path
Generation**, ASME IDETC-CIE 2025, Paper No. DETC2025-169761, V005T08A075 (10 pages).
[doi:10.1115/DETC2025-169761](https://doi.org/10.1115/DETC2025-169761)

![Synthetic training parts](results/figures/dataset_tiles.png)

## What it detects

Each detection is an oriented 3D box around one weld feature, with a class and a confidence.

| class | where it occurs | box |
|---|---|---|
| `inside_fillet` | concave seam where two plates meet (the usual fillet weld) | long box along the seam |
| `inside_corner` | where three plates meet | small cube at the corner |
| `outside_fillet` | rounded outside edge of a plate | long thin box along the edge |
| `outside_corner` | rounded outside corner of a plate | small cube |
| `circular_fillet` | ring weld around the foot of a round pipe standing on a plate (new) | flat box around the ring |

## Results

On 20 real RealSense scans of welded 2- and 3-plate parts (31 weld joints), the best model (`w2b`) finds
**31/31 joints** (5/5 vertical, 26/26 horizontal), and 41 of its 43 fillet boxes lie on a real joint.
Joints are measured from the scans themselves (plane fits), so no hand labeling of the real data is needed.

![Detections on real scans](results/figures/real_closeups.png)

The scans above were cropped by hand. `scene_infer.py` removes that step: it finds the table, cuts out the objects
standing on it, keeps the ones made of flat plates (or plates and a pipe), and runs the network on each object.
On the 22 full scenes (33 joints) it finds **31-32/33 joints**.

![Full-scene pipeline](results/figures/full_scene_pipeline.png)

### Pipe-to-plate welds (new)

A sixth class, `circular_fillet`, covers the ring weld where a round pipe (upright or tilted) meets a plate. On
synthetic test parts it scores AP 0.98. Placed on real table scans (thinned to scan density), synthetic pipes give
11 of 12 rings.

**Real pipe scans.** On six RealSense scans of two real pipe-to-plate parts (`demo_files/single_scans/1plate_1tube`),
which the network had never seen, a ring box (score >= 0.85) lands on the pipe in 28 of 30 runs (5 repeats per scan).
The ring is found in the right place, but the box is 1.4-2.4x the pipe diameter, wider than the weld. The pipe wall
also gets some straight `inside_fillet` boxes, so for pipe parts only the ring boxes should be used. The 6-class model
still puts confident false rings on some real 3-plate parts, so the 5-class model remains the one to use for plate
parts.

![Real pipe scans](results/real_pipes/p1_real_pipes.png)

**Fine-tuning on real scans.** Fine-tuning the 6-class model on a few labelled real scans (some parts held out for
testing) removed the false rings on the 3-plate part and most extra boxes on parts it never saw, with the same
recall: fillet boxes on a joint went from 0.78 to 0.92 in full scenes. Ring boxes on an unseen pipe are still too
wide. See [results/README.md](results/README.md).

![Pipe detections](results/figures/pipe_closeups.png)

Every experiment, with tables and the reasons behind each change, is in
[results/README.md](results/README.md).

## How it works

1. **Generate synthetic parts** (`datasets/`). `trainingset.py` builds parts from plates (and pipes) over a grid of
   sizes from `params.py`, samples points on their surfaces, adds noise, keeps only what one camera would see from a
   random viewpoint, and writes a box label for every weld feature.
2. **Convert** (`custom_features/batch_load_custom_data.py`) the labels to the arrays VoteNet reads.
3. **Train** (`train.py --dataset custom`). Each sample is changed on load: random thinning (real scans are
   4-5x sparser than the synthetic parts), jitter, small tilts, any rotation about vertical, scaling and shifting.
4. **Use it** on real scans: hand-cropped (`real_infer.py`) or whole scenes (`scene_infer.py`).

## Quick start

### Setup
Tested on Ubuntu 20.04 with an NVIDIA RTX 3070/3090. A Docker setup is in [docker/](docker). Otherwise install
PyTorch with CUDA, then `pip install numpy open3d matplotlib plyfile opencv-python 'trimesh==2.35.39' 'networkx>=2.2,<2.3'`
and build the PointNet++ layers:

```
cd pointnet2 && python setup.py install
```

### 1. Generate a dataset
Set the part types, their mix and the size grid in `datasets/params.py` (`part_types`, `part_type_weights`,
`param_indices`). The default makes about 2,100 parts (about 25 minutes).

```
export D=/path/to/new_dataset            # anywhere with a few GB free
cd datasets && DATA_DIR=$D python trainingset.py
cd $D && python /path/to/votenet/custom_features/batch_load_custom_data.py
```

This writes `$D/CustomFeatures/` with `labels/`, `points/`, `pcds/`, the converted `data/`, and the split lists
`custom_train.txt`, `custom_val.txt`, `custom_test.txt`.

### 2. Train and evaluate
About one hour on one RTX 3090.

```
CUSTOM_FEATURES_DIR=$D/CustomFeatures python train.py --dataset custom --log_dir $D/log_train \
    --batch_size 20 --num_point 40000 --max_epoch 180
CUSTOM_FEATURES_DIR=$D/CustomFeatures python eval.py --dataset custom --checkpoint_path $D/log_train/checkpoint.tar \
    --dump_dir $D/eval --num_point 40000 --cluster_sampling seed_fps --use_3d_nms --use_cls_nms --per_class_proposal
```

Load-time augmentation is set at the top of `custom_features/custom_features_dataset.py` (tilt, jitter, thinning;
`AUG_TABLE_PROB` adds a synthetic table, off by default because it did not help).

### 3. Run on real scans
Scripts are in `results/scripts/`. Scans should be in the camera-to-table frame (table roughly level, z up),
as the `*_transformed.pcd` files are.

```
# hand-cropped scans: draw the detections (CONF = confidence threshold)
CONF=0.3 FILES="scan1_cropped.pcd scan2_cropped.pcd" python real_infer.py CKPT out.png

# whole scenes: find the table, cut out the parts, detect on each part
CONF=0.3 python scene_infer.py CKPT out.png scene1_transformed.pcd scene2_transformed.pcd

# whole scenes with pipe parts (6-class model): grow objects through their thin base plates, allow smaller parts
# (add PLANAR=0.8 for real pipe scans: a pipe lowers the flat-plate score)
GROW=1 MIN_XY=5 python scene_infer.py CKPT out.png scene_transformed.pcd

# score against weld joints measured from the scan planes
CONF=0.3 python real_score.py CKPT
```

`make_figures.py` redraws the figures on this page.

## Project layout

| path | contents |
|---|---|
| `datasets/` | synthetic part generator: `trainingset.py` (driver), `trainingpart.py` (part geometry and labels), `params.py` |
| `custom_features/` | dataset conversion, data loader with augmentation, class list and box sizes (`model_util_custom.py`) |
| `models/`, `pointnet2/`, `utils/` | VoteNet network and PointNet++ layers (3 heading angles per box instead of 1) |
| `train.py`, `eval.py`, `demo.py` | training, evaluation, single-file demo |
| `results/` | experiment log ([README](results/README.md)), figures, and the real-scan scripts in `results/scripts/` |
| `doc/notes.md` | earlier working notes, demo commands and meeting notes |
| `doc/votenet_README.md` | the original VoteNet README (ScanNet / SUN RGB-D instructions) |

## Citation

If you use this work, please cite our paper:

    @inproceedings{hill2025feature,
        author = {Hill, Tristan and Canfield, Stephen},
        title = {Feature Detection From Point Clouds of Manufacturing Parts for Automated Weld Path Generation},
        booktitle = {Proceedings of the ASME 2025 International Design Engineering Technical Conferences and
                     Computers and Information in Engineering Conference (IDETC-CIE2025)},
        volume = {5},
        pages = {V005T08A075},
        number = {DETC2025-169761},
        publisher = {American Society of Mechanical Engineers},
        address = {Anaheim, California, USA},
        year = {2025},
        doi = {10.1115/DETC2025-169761}
    }

## Credits

Built on VoteNet by Charles R. Qi, Or Litany, Kaiming He and Leonidas Guibas:

    @inproceedings{qi2019deep,
        author = {Qi, Charles R and Litany, Or and He, Kaiming and Guibas, Leonidas J},
        title = {Deep Hough Voting for 3D Object Detection in Point Clouds},
        booktitle = {Proceedings of the IEEE International Conference on Computer Vision},
        year = {2019}
    }
