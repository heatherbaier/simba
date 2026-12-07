#!/usr/bin/env bash
# Reruns the PHL analysis on the already-trained checkpoints (the *_v4 runs), without retraining:
# test-set predictions without augmentation, SIMBA with the location-randomized null, then tables.
# Run from the repository root:  bash replication/phl_rerun_existing.sh
# Old outputs in the run folders (epoch<N>_preds.csv, local_variogram_summaries/) are not touched;
# new ones go to test_preds_epoch<N>.csv and simba/.
set -euo pipefail

DATA_ROOT=/scratch/hbaier/data_jsons                 # EDIT: folder with phl_coords.json, phl_ys.json and images
RUNS=/home/hbaier/projects/simba_v1/artifacts        # EDIT: folder holding the phl_bs64_*_v4 run folders
PREFIX=phl
EXPLAIN_ARGS="--data-root $DATA_ROOT --prefix $PREFIX --split test --distances 0.25,1,2,5,10,15 --m 16 --n-null 100 --seed 0"

# ---------------------------------------------------------------------------
# 1. Test-set predictions with the best checkpoint, no augmentation (Table 2 inputs)
# ---------------------------------------------------------------------------

# Test-set predictions for LateFusion
python3 -m simba.cli.main validate --model r18_wc --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/phl_bs64_r18wc_v4
# Test-set predictions for CoordConv
python3 -m simba.cli.main validate --model coordConv --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/phl_bs64_coordConv_v4
# Test-set predictions for BiasField
python3 -m simba.cli.main validate --model biasField --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/phl_bs64_biasField_v4
# Test-set predictions for GeoConv
python3 -m simba.cli.main validate --model geoconv --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/phl_bs64_gc_v4

# ---------------------------------------------------------------------------
# 2. SIMBA on the test split (writes <run>/simba/; resumes if interrupted)
# ---------------------------------------------------------------------------

# SIMBA for LateFusion
python3 -m simba.cli.main explain --model r18_wc --ckpt-dir $RUNS/phl_bs64_r18wc_v4 $EXPLAIN_ARGS
# SIMBA for CoordConv
python3 -m simba.cli.main explain --model coordConv --ckpt-dir $RUNS/phl_bs64_coordConv_v4 $EXPLAIN_ARGS
# SIMBA for BiasField
python3 -m simba.cli.main explain --model biasField --ckpt-dir $RUNS/phl_bs64_biasField_v4 $EXPLAIN_ARGS
# SIMBA for GeoConv (unbatched, so much slower: roughly a minute per instance)
python3 -m simba.cli.main explain --model geoconv --ckpt-dir $RUNS/phl_bs64_gc_v4 $EXPLAIN_ARGS

# ---------------------------------------------------------------------------
# 3. Tables 2-5 and the effect-size table (written to tables/phl_v4/)
# ---------------------------------------------------------------------------

# Build all tables from the four runs' predictions and SIMBA results
python3 -m simba.cli.main tables --out-dir tables/phl_v4 \
  --run "PHL NAT Scores|Late Fusion|$RUNS/phl_bs64_r18wc_v4" \
  --run "PHL NAT Scores|CoordConv|$RUNS/phl_bs64_coordConv_v4" \
  --run "PHL NAT Scores|BiasField|$RUNS/phl_bs64_biasField_v4" \
  --run "PHL NAT Scores|GeoConv|$RUNS/phl_bs64_gc_v4"
