# Documentation

The project overview, results and instructions are in the [top-level README](../README.md). Every experiment, with
tables and the reasons behind each change, is in [results/README.md](../results/README.md).

- [notes.md](notes.md): earlier working notes, demo commands and meeting notes
- [votenet_README.md](votenet_README.md): the original VoteNet README
- [tips.md](tips.md): VoteNet tips for custom datasets

## Recent work (December 2026)

- **Pipe-to-plate welds:** a sixth class, `circular_fillet`, for the ring weld around the foot of a round pipe
  standing on a plate. Synthetic pipe parts (upright and tilted) were added to the dataset generator
  (`datasets/trainingpart.py`, `create_pipe_partA`). On synthetic test parts the class scores AP 0.98.
- **First real pipe scans** (`demo_files/single_scans/1plate_1tube`, two parts, three views each): the 6-class model
  (p1), which had never seen a real pipe, puts a ring box on the pipe in 28 of 30 runs. The rings are in the right
  place but the boxes are too wide (1.4-2.4x the pipe diameter). Figure:
  [results/real_pipes/p1_real_pipes.png](../results/real_pipes/p1_real_pipes.png).
- **Full scenes without hand cropping:** `results/scripts/scene_infer.py` finds the table, cuts out the parts standing
  on it and runs the network on each part (31-32 of 33 real joints with the plate model w2b). For pipe parts use
  `GROW=1 MIN_XY=5 PLANAR=0.8`.
- **Fine-tuning on real scans (ft1):** p1 fine-tuned on labelled real scans of some parts (2plateC, 2plateD, pipe
  part A) and tested on parts it never saw (2plateB, 3plateA, pipe part B, clutter scenes). It removed the false
  rings on the 3-plate part (2 of 6 clutter scenes to 0) and most extra boxes (fillet boxes on a joint 0.78 to 0.92
  in full scenes), with recall about the same (18-19/21 joints). Ring boxes on the unseen pipe are still too wide;
  more real pipe parts are needed. Details: [results/README.md](../results/README.md).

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

This project is built on VoteNet by Charles R. Qi, Or Litany, Kaiming He and Leonidas Guibas
([github.com/facebookresearch/votenet](https://github.com/facebookresearch/votenet)):

    @inproceedings{qi2019deep,
        author = {Qi, Charles R and Litany, Or and He, Kaiming and Guibas, Leonidas J},
        title = {Deep Hough Voting for 3D Object Detection in Point Clouds},
        booktitle = {Proceedings of the IEEE International Conference on Computer Vision},
        year = {2019}
    }
