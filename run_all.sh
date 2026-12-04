#!/usr/bin/env bash
# Every protocol in the paper, five seeds each, then the summary tables.
#   FVPAD=/data/FVPAD-USM SCUT=/data/SCUT-SFVD IDIAP=/data/IDIAP bash run_all.sh
set -euo pipefail
OUT=${OUT:-runs}
for seed in 0 1 2 3 4; do
  for mats in glossy hq display glossy,hq glossy,display hq,display glossy,hq,display; do
    python train.py --dataset fvpad --data "$FVPAD" --train-materials "$mats" --seed "$seed" --out "$OUT"
  done
  python train.py --dataset idiap --data "$IDIAP" --seed "$seed" --out "$OUT"
  python train.py --dataset scut  --data "$SCUT"  --seed "$seed" --out "$OUT"
done
python summarize.py "$OUT"
