#!/bin/bash
# held-out evaluation for a real-scan fine-tune. usage: ft_eval.sh NAME CKPT [plates-only]
NAME=$1; CK=$2; O=/home/votenet_ws/votenet/results/real_ft; mkdir -p $O; cd /home/votenet_ws/votenet/results/scripts
T=/votenet/custom_features/CustomFeatures/demo_files/idetc2025_scans/transFormed; PD=/votenet/custom_features/CustomFeatures/demo_files/single_scans/1plate_1tube
{
echo "### $NAME  $CK"
echo "-- hand crops, held-out parts (2plateB, 3plateA)"; ONLY='2plateB 3plateA' CONF=0.3 python -W ignore real_score.py $CK 2>/dev/null | grep "^\["
echo "-- hand crops, training parts (2plateC, 2plateD; seen in fine-tuning)"; ONLY='2plateC 2plateD' CONF=0.3 python -W ignore real_score.py $CK 2>/dev/null | grep "^\["
echo "-- full scenes, held-out (2plateB, 3plateA, 2plate_fig1)"
JOINTS=/home/votenet_ws/real_scans_200/joints.json python -W ignore scene_infer.py $CK $O/${NAME}_scenes_heldout.png $T/2plateB_fig?_transformed.pcd $T/3plateA_fig?_transformed.pcd $T/2plate_fig1_transformed.pcd 2>/dev/null | grep "^\[\|^    "
echo "-- clutter scenes (3plateA held out): ring boxes >= CONF_RING"
python -W ignore scene_infer.py $CK $O/${NAME}_clutter.png $T/*clutter_transformed.pcd 2>/dev/null | grep -o "objects.*" 
if [ "$3" != plates-only ]; then
for part in B A; do
echo "-- real pipe part $part ($( [ $part = B ] && echo held out || echo seen in fine-tuning)), 5 repeats, GROW=1 MIN_XY=5 PLANAR=0.8"
for i in 1 2 3 4 5; do GROW=1 MIN_XY=5 PLANAR=0.8 CONF_RING=0.3 RING_SCORES=1 RINGS=/home/votenet_ws/votenet/results/real_pipes/rings.json python -W ignore scene_infer.py $CK /tmp/ft_eval_scratch.png $PD/*part${part}*_cropped_scaled40.pcd 2>/dev/null | grep "ring boxes" | tr -d ' ' | tr '\n' ' '; echo; done
NCOL=3 GROW=1 MIN_XY=5 PLANAR=0.8 python -W ignore scene_infer.py $CK $O/${NAME}_pipes_part$part.png $PD/*part${part}*_cropped_scaled40.pcd 2>/dev/null | grep "objects"
done; fi
} 2>&1 | tee $O/${NAME}_eval.txt
