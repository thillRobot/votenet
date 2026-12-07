#!/bin/bash
# lidar scans (seam_detection) eval for one scan set. usage: lidar_eval.sh SET_DIR TAG [MIN_PTS]
D=$1; TAG=$2; MP=${3:-300}; R=/home/votenet_ws/votenet/results/lidar; cd /home/votenet_ws/votenet/results/scripts
for M in w2b:/home/votenet_ws/data_w2_20261205/log_train_w2b/checkpoint.tar p1:/home/votenet_ws/data_p1_20261205/log_train_p1/checkpoint.tar ft1:/home/votenet_ws/data_ft1_20261206/log_train_ft1/checkpoint.tar; do N=${M%%:*}; C=${M#*:}
  echo "### $TAG $N tee"; NCOL=3 MIN_PTS=$MP JOINTS=$D/joints.json python -W ignore scene_infer.py $C $R/${TAG}_${N}_tee.png $D/table_*_transformed.pcd 2>/dev/null | grep -E "^\[|objects|^    "
  [ $N = w2b ] && continue
  echo "### $TAG $N shapes"; NCOL=5 GROW=1 MIN_XY=5 MIN_Z=1.5 PLANAR=0.8 MIN_PTS=$MP CONF_RING=0.5 python -W ignore scene_infer.py $C $R/${TAG}_${N}_shapes.png $D/shape*_transformed.pcd 2>/dev/null | grep objects
done
