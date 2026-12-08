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
TRAIN_ARGS="--data-root $DATA_ROOT --prefix $PREFIX --epochs 200 --batch-size 64 --lr 0.00001"
EXPLAIN_ARGS="--data-root $DATA_ROOT --prefix $PREFIX --split test --distances 0.25,1,2,5,10,15 --m 16 --n-null 100 --seed 0"

# ---------------------------------------------------------------------------
# 0. Download pretrained weights for the ViT models (ImageNet ViT-S/16 from timm, SatCLIP L10 and
#    L40 location encoders) into the Hugging Face cache. Run this on a node with internet access
#    if the GPU nodes have none; training then reads the cache.
# ---------------------------------------------------------------------------

# Cache the ViT and SatCLIP weights
python3 -c "import timm; from huggingface_hub import hf_hub_download as d; timm.create_model('vit_small_patch16_224', pretrained=True); d('microsoft/SatCLIP-ViT16-L10', 'satclip-vit16-l10.ckpt'); d('microsoft/SatCLIP-ViT16-L40', 'satclip-vit16-l40.ckpt')"

# ---------------------------------------------------------------------------
# 1. Train the models (paper Sec. 4.2), all with the same settings. Each run writes model_epoch*.torch,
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

# Create the ViT-SatCLIP L10 run folder
mkdir -p $OUT/dhs_vit_satclip_l10
# Train ViT-SatCLIP late fusion, L10 (ViT-S/16 image embedding + frozen SatCLIP L=10 location embedding, fused at the head)
python3 -m simba.cli.main train --model vit_satclip_l10 --ckpt-dir $OUT/dhs_vit_satclip_l10 $TRAIN_ARGS

# Create the ViT-SatCLIP L40 run folder
mkdir -p $OUT/dhs_vit_satclip_l40
# Train ViT-SatCLIP late fusion, L40 (as above with the finer-resolution SatCLIP L=40 encoder)
python3 -m simba.cli.main train --model vit_satclip_l40 --ckpt-dir $OUT/dhs_vit_satclip_l40 $TRAIN_ARGS

# Create the ViT coordinate-token run folder
mkdir -p $OUT/dhs_vit_coordtoken
# Train ViT coordinate token (SatCLIP L=40 embedding enters the ViT as an extra token every patch attends to)
python3 -m simba.cli.main train --model vit_coordtoken --ckpt-dir $OUT/dhs_vit_coordtoken $TRAIN_ARGS

# ---------------------------------------------------------------------------
# 2. Predict on the test split with the best checkpoint, without augmentation
#    (Table 2 inputs). Writes test_preds_epoch<N>.csv (name, key, pred, label).
# ---------------------------------------------------------------------------

# Test-set predictions for LateFusion
python3 -m simba.cli.main validate --model r18_wc --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/dhs_r18_wc
# Test-set predictions for CoordConv
python3 -m simba.cli.main validate --model coordConv --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/dhs_coordConv
# Test-set predictions for BiasField
python3 -m simba.cli.main validate --model biasField --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/dhs_biasField
# Test-set predictions for GeoConv
python3 -m simba.cli.main validate --model geoconv --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/dhs_geoconv
# Test-set predictions for ViT-SatCLIP L10
python3 -m simba.cli.main validate --model vit_satclip_l10 --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/dhs_vit_satclip_l10
# Test-set predictions for ViT-SatCLIP L40
python3 -m simba.cli.main validate --model vit_satclip_l40 --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/dhs_vit_satclip_l40
# Test-set predictions for ViT coordinate token
python3 -m simba.cli.main validate --model vit_coordtoken --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $OUT/dhs_vit_coordtoken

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
# SIMBA for ViT-SatCLIP L10 (image embedded once per instance; only the location path is re-run)
python3 -m simba.cli.main explain --model vit_satclip_l10 --ckpt-dir $OUT/dhs_vit_satclip_l10 $EXPLAIN_ARGS
# SIMBA for ViT-SatCLIP L40 (same cached path)
python3 -m simba.cli.main explain --model vit_satclip_l40 --ckpt-dir $OUT/dhs_vit_satclip_l40 $EXPLAIN_ARGS
# SIMBA for ViT coordinate token (full ViT pass per coordinate, batched: about 10k passes per instance)
python3 -m simba.cli.main explain --model vit_coordtoken --ckpt-dir $OUT/dhs_vit_coordtoken $EXPLAIN_ARGS

# Baselines to compare with SIMBA: coordinate gradient, GeoShapley-style Shapley value and
# location ablation. Writes <run>/simba/baselines.csv, which `tables` picks up.
BASELINE_ARGS="--data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0"
python3 -m simba.cli.main baselines --model r18_wc --ckpt-dir $OUT/dhs_r18_wc $BASELINE_ARGS
python3 -m simba.cli.main baselines --model coordConv --ckpt-dir $OUT/dhs_coordConv $BASELINE_ARGS
python3 -m simba.cli.main baselines --model biasField --ckpt-dir $OUT/dhs_biasField $BASELINE_ARGS
python3 -m simba.cli.main baselines --model geoconv --ckpt-dir $OUT/dhs_geoconv $BASELINE_ARGS
python3 -m simba.cli.main baselines --model vit_satclip_l10 --ckpt-dir $OUT/dhs_vit_satclip_l10 $BASELINE_ARGS
python3 -m simba.cli.main baselines --model vit_satclip_l40 --ckpt-dir $OUT/dhs_vit_satclip_l40 $BASELINE_ARGS
python3 -m simba.cli.main baselines --model vit_coordtoken --ckpt-dir $OUT/dhs_vit_coordtoken $BASELINE_ARGS

# ---------------------------------------------------------------------------
# 4. Tables 2-5 and the effect-size table (written to tables/dhs/).
# ---------------------------------------------------------------------------

# Build all tables from the runs' predictions and SIMBA results
python3 -m simba.cli.main tables --out-dir tables/dhs \
  --run "DHS Wealth Index|Late Fusion|$OUT/dhs_r18_wc" \
  --run "DHS Wealth Index|CoordConv|$OUT/dhs_coordConv" \
  --run "DHS Wealth Index|BiasField|$OUT/dhs_biasField" \
  --run "DHS Wealth Index|GeoConv|$OUT/dhs_geoconv" \
  --run "DHS Wealth Index|ViT-SatCLIP L10|$OUT/dhs_vit_satclip_l10" \
  --run "DHS Wealth Index|ViT-SatCLIP L40|$OUT/dhs_vit_satclip_l40" \
  --run "DHS Wealth Index|ViT CoordToken|$OUT/dhs_vit_coordtoken"

# ---------------------------------------------------------------------------
# 5. Map of each test instance's displacement-induced prediction shift, one panel per model
#    (writes figures/dhs_map.png and .pdf; runs without SIMBA results become placeholders).
# ---------------------------------------------------------------------------

# Draw the map figure
python3 -m simba.cli.main map --out figures/dhs_map.png --coords-json $DATA_ROOT/western_africa_coords.json \
  --run "DHS Wealth Index|LateFusion|$OUT/dhs_r18_wc" \
  --run "DHS Wealth Index|CoordConv|$OUT/dhs_coordConv" \
  --run "DHS Wealth Index|BiasField|$OUT/dhs_biasField" \
  --run "DHS Wealth Index|ViT-SatCLIP L10|$OUT/dhs_vit_satclip_l10" \
  --run "DHS Wealth Index|ViT-SatCLIP L40|$OUT/dhs_vit_satclip_l40" \
  --run "DHS Wealth Index|ViT CoordToken|$OUT/dhs_vit_coordtoken"

# Draw the global variogram figure (RMS shift as % of RMSE against distance, one line per model)
python3 -m simba.cli.main variograms --out figures/dhs_variograms.png \
  --run "DHS Wealth Index|LateFusion|$OUT/dhs_r18_wc" \
  --run "DHS Wealth Index|CoordConv|$OUT/dhs_coordConv" \
  --run "DHS Wealth Index|BiasField|$OUT/dhs_biasField" \
  --run "DHS Wealth Index|ViT-SatCLIP L10|$OUT/dhs_vit_satclip_l10" \
  --run "DHS Wealth Index|ViT-SatCLIP L40|$OUT/dhs_vit_satclip_l40" \
  --run "DHS Wealth Index|ViT CoordToken|$OUT/dhs_vit_coordtoken"
