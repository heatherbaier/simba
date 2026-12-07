#!/usr/bin/env bash
# Replicates the Western Africa DHS wealth analysis (paper: "DHS Wealth Index"), from training to SIMBA and tables.
# Run from the repository root:  bash replication/dhs.sh
# Needs a GPU, `pip install -r requirements.txt`, and the Planet imagery in $DATA_ROOT (see README).
#
# Data note: western_africa_ys.json labels only the first image (_1) of each DHS cluster, so the
# code uses 12,671 instances, one per cluster (80/10/10 split: 10,136 / 1,267 / 1,268). The other
# nine sampled images per cluster appear only in western_africa_coords.json and are not used.
# SIMBA on the 1,268 test instances: a few seconds each for the batched models, roughly a
# minute each for GeoConv (about a day in total for GeoConv).
set -euo pipefail

DATA_ROOT=./data          # western_africa_coords.json, western_africa_ys.json and the .tiff images
PREFIX=western_africa
OUT=./artifacts           # one run folder per model is created here
TRAIN_ARGS="--dataset json --data-root $DATA_ROOT --prefix $PREFIX --epochs 200 --batch-size 64 --lr 0.00001"
EXPLAIN_ARGS="--data-root $DATA_ROOT --prefix $PREFIX --split test --distances 0.25,1,2,5,10,15 --m 16 --n-null 100 --seed 0"

# ---------------------------------------------------------------------------
# 1. Train the four models (paper Sec. 4.2). Each run writes model_epoch*.torch,
#    records.txt and the val/test split lists (seed 1337, 80/10/10) to its folder.
# ---------------------------------------------------------------------------

# Create the LateFusion run folder
mkdir -p $OUT/dhs_r18_wc
# Train LateFusion (coordinates through an MLP, concatenated before the final layer)
python3 -m simba.cli.main train --model r18_wc --ckpt-dir $OUT/dhs_r18_wc $TRAIN_ARGS

# Create the CoordConv run folder
mkdir -p $OUT/dhs_coordConv
# Train CoordConv (coordinates as two extra input channels)
python3 -m simba.cli.main train --model coordConv --ckpt-dir $OUT/dhs_coordConv $TRAIN_ARGS

# Create the BiasField run folder
mkdir -p $OUT/dhs_biasField
# Train BiasField (coordinates mapped to a bias added to the image features)
python3 -m simba.cli.main train --model biasField --ckpt-dir $OUT/dhs_biasField $TRAIN_ARGS

# Create the GeoConv run folder
mkdir -p $OUT/dhs_geoconv
# Train GeoConv (coordinates generate conv weights; runs at batch 1 with gradients accumulated over 64)
python3 -m simba.cli.main train --model geoconv --ckpt-dir $OUT/dhs_geoconv $TRAIN_ARGS

# ---------------------------------------------------------------------------
# 2. Predict on the test split with the best checkpoint, without augmentation
#    (Table 2 inputs). Writes test_preds_epoch<N>.csv (name, key, pred, label).
# ---------------------------------------------------------------------------

# Test-set predictions for LateFusion
python3 -m simba.cli.main validate --model r18_wc --dataset json --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/dhs_r18_wc
# Test-set predictions for CoordConv
python3 -m simba.cli.main validate --model coordConv --dataset json --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/dhs_coordConv
# Test-set predictions for BiasField
python3 -m simba.cli.main validate --model biasField --dataset json --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/dhs_biasField
# Test-set predictions for GeoConv
python3 -m simba.cli.main validate --model geoconv --dataset json --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/dhs_geoconv

# ---------------------------------------------------------------------------
# 3. SIMBA local variograms + location-randomized null on the test split
#    (paper Sec. 3, Tables 3-5, Figures 1, 2 and 4). Writes <run>/simba/:
#    config.json, local_results.csv, local_results_bh.csv, global_summary.csv.
#    Interrupted runs resume where they stopped.
# ---------------------------------------------------------------------------

# SIMBA for LateFusion
python3 -m simba.cli.main explain --model r18_wc --ckpt-dir $OUT/dhs_r18_wc $EXPLAIN_ARGS
# SIMBA for CoordConv
python3 -m simba.cli.main explain --model coordConv --ckpt-dir $OUT/dhs_coordConv $EXPLAIN_ARGS
# SIMBA for BiasField
python3 -m simba.cli.main explain --model biasField --ckpt-dir $OUT/dhs_biasField $EXPLAIN_ARGS
# SIMBA for GeoConv (unbatched, so much slower: roughly a minute per instance)
python3 -m simba.cli.main explain --model geoconv --ckpt-dir $OUT/dhs_geoconv $EXPLAIN_ARGS

# ---------------------------------------------------------------------------
# 4. Tables 2-5 and the effect-size table (written to tables/dhs/).
# ---------------------------------------------------------------------------

# Build all tables from the four runs' predictions and SIMBA results
python3 -m simba.cli.main tables --out-dir tables/dhs \
  --run "DHS Wealth Index|Late Fusion|$OUT/dhs_r18_wc" \
  --run "DHS Wealth Index|CoordConv|$OUT/dhs_coordConv" \
  --run "DHS Wealth Index|BiasField|$OUT/dhs_biasField" \
  --run "DHS Wealth Index|GeoConv|$OUT/dhs_geoconv"
