#!/usr/bin/env bash
# Replicates the Philippines NAT analysis (paper: "PHL NAT Scores"), from training to SIMBA and tables.
# Run from the repository root:  bash replication/phl.sh
# Needs a GPU, `pip install -r requirements.txt`, and the Planet imagery in $DATA_ROOT (see README).
set -euo pipefail

DATA_ROOT=./data          # phl_coords.json, phl_ys.json and the .tiff images
PREFIX=phl
OUT=./artifacts           # one run folder per model is created here
TRAIN_ARGS="--dataset json --data-root $DATA_ROOT --prefix $PREFIX --epochs 200 --batch-size 64 --lr 0.00001"
EXPLAIN_ARGS="--data-root $DATA_ROOT --prefix $PREFIX --split test --distances 0.25,1,2,5,10,15 --m 16 --n-null 100 --seed 0"

# ---------------------------------------------------------------------------
# 1. Train the four models (paper Sec. 4.2). Each run writes model_epoch*.torch,
#    records.txt and the val/test split lists (seed 1337, 80/10/10) to its folder.
# ---------------------------------------------------------------------------

# Create the LateFusion run folder
mkdir -p $OUT/phl_r18_wc
# Train LateFusion (coordinates through an MLP, concatenated before the final layer)
python3 -m simba.cli.main train --model r18_wc --ckpt-dir $OUT/phl_r18_wc $TRAIN_ARGS

# Create the CoordConv run folder
mkdir -p $OUT/phl_coordConv
# Train CoordConv (coordinates as two extra input channels)
python3 -m simba.cli.main train --model coordConv --ckpt-dir $OUT/phl_coordConv $TRAIN_ARGS

# Create the BiasField run folder
mkdir -p $OUT/phl_biasField
# Train BiasField (coordinates mapped to a bias added to the image features)
python3 -m simba.cli.main train --model biasField --ckpt-dir $OUT/phl_biasField $TRAIN_ARGS

# Create the GeoConv run folder
mkdir -p $OUT/phl_geoconv
# Train GeoConv (coordinates generate conv weights; runs at batch 1 with gradients accumulated over 64)
python3 -m simba.cli.main train --model geoconv --ckpt-dir $OUT/phl_geoconv $TRAIN_ARGS

# ---------------------------------------------------------------------------
# 2. Predict on the test split with the best checkpoint, without augmentation
#    (Table 2 inputs). Writes test_preds_epoch<N>.csv (name, key, pred, label).
# ---------------------------------------------------------------------------

# Test-set predictions for LateFusion
python3 -m simba.cli.main validate --model r18_wc --dataset json --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/phl_r18_wc
# Test-set predictions for CoordConv
python3 -m simba.cli.main validate --model coordConv --dataset json --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/phl_coordConv
# Test-set predictions for BiasField
python3 -m simba.cli.main validate --model biasField --dataset json --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/phl_biasField
# Test-set predictions for GeoConv
python3 -m simba.cli.main validate --model geoconv --dataset json --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/phl_geoconv

# ---------------------------------------------------------------------------
# 3. SIMBA local variograms + location-randomized null on the test split
#    (paper Sec. 3, Tables 3-4, Figures 1 and 3). Writes <run>/simba/:
#    config.json, local_results.csv, local_results_bh.csv, global_summary.csv.
#    Interrupted runs resume where they stopped.
# ---------------------------------------------------------------------------

# SIMBA for LateFusion
python3 -m simba.cli.main explain --model r18_wc --ckpt-dir $OUT/phl_r18_wc $EXPLAIN_ARGS
# SIMBA for CoordConv
python3 -m simba.cli.main explain --model coordConv --ckpt-dir $OUT/phl_coordConv $EXPLAIN_ARGS
# SIMBA for BiasField
python3 -m simba.cli.main explain --model biasField --ckpt-dir $OUT/phl_biasField $EXPLAIN_ARGS
# SIMBA for GeoConv (unbatched, so much slower: roughly a minute per instance)
python3 -m simba.cli.main explain --model geoconv --ckpt-dir $OUT/phl_geoconv $EXPLAIN_ARGS

# ---------------------------------------------------------------------------
# 4. Tables 2-5 and the effect-size table (written to tables/phl/).
# ---------------------------------------------------------------------------

# Build all tables from the four runs' predictions and SIMBA results
python3 -m simba.cli.main tables --out-dir tables/phl \
  --run "PHL NAT Scores|Late Fusion|$OUT/phl_r18_wc" \
  --run "PHL NAT Scores|CoordConv|$OUT/phl_coordConv" \
  --run "PHL NAT Scores|BiasField|$OUT/phl_biasField" \
  --run "PHL NAT Scores|GeoConv|$OUT/phl_geoconv"
