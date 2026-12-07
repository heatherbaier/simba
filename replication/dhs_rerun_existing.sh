#!/usr/bin/env bash
# Reruns the wa analysis on the already-trained checkpoints (the *_v4 runs), without retraining:
# test-set predictions without augmentation, SIMBA with the location-randomized null, then tables.
# Run from the repository root:  bash replication/wa_rerun_existing.sh
# Old outputs in the run folders (epoch<N>_preds.csv, local_variogram_summaries/) are not touched;
# new ones go to test_preds_epoch<N>.csv and simba/.
set -euo pipefail

DATA_ROOT=/data/hbaier/data_jsons                 # EDIT: folder with wa_coords.json, wa_ys.json and images
RUNS=/data/hbaier/simba/artifacts        # EDIT: folder holding the wa_bs64_*_v4 run folders
PREFIX=western_africa
EXPLAIN_ARGS="--data-root $DATA_ROOT --prefix $PREFIX --split test --distances 0.25,1,2,5,10,15 --m 16 --n-null 100 --seed 0"

# ---------------------------------------------------------------------------
# 1. Test-set predictions with the best checkpoint, no augmentation (Table 2 inputs)
# ---------------------------------------------------------------------------

# Test-set predictions for LateFusion
python3 -m simba.cli.main validate --model r18_wc --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/wa_bs64_r18wc_v4
# Test-set predictions for CoordConv
python3 -m simba.cli.main validate --model coordConv --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/wa_bs64_coordConv_v4
# Test-set predictions for BiasField
python3 -m simba.cli.main validate --model biasField --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/wa_bs64_biasField_v4
# Test-set predictions for GeoConv
# python3 -m simba.cli.main validate --model geoconv --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/wa_bs64_gc_v4

# ---------------------------------------------------------------------------
# 2. SIMBA on the test split (writes <run>/simba/; resumes if interrupted)
# ---------------------------------------------------------------------------

# SIMBA for LateFusion
python3 -m simba.cli.main explain --model r18_wc --ckpt-dir $RUNS/wa_bs64_r18wc_v4 $EXPLAIN_ARGS
# SIMBA for CoordConv
python3 -m simba.cli.main explain --model coordConv --ckpt-dir $RUNS/wa_bs64_coordConv_v4 $EXPLAIN_ARGS
# SIMBA for BiasField
python3 -m simba.cli.main explain --model biasField --ckpt-dir $RUNS/wa_bs64_biasField_v4 $EXPLAIN_ARGS
# SIMBA for GeoConv (unbatched, so much slower: roughly a minute per instance)
# python3 -m simba.cli.main explain --model geoconv --ckpt-dir $RUNS/wa_bs64_gc_v4 $EXPLAIN_ARGS

# ---------------------------------------------------------------------------
# 3. Tables 2-5 and the effect-size table (written to tables/wa_v4/)
# ---------------------------------------------------------------------------

# Build all tables from the four runs' predictions and SIMBA results
python3 -m simba.cli.main tables --out-dir tables/wa_v4 \
  --run "DHS Western Africa Scores|Late Fusion|$RUN/wa_bs64_r18wc_v4" \
  --run "DHS Western Africa Scores|CoordConv|$RUNS/wa_bs64_coordConv_v4" \
  --run "DHS Western Africa Scores|BiasField|$RUNS/wa_bs64_biasField_v4"# \
  # --run "DHS Western Africa Scores|GeoConv|$RUNS/wa_bs64_gc_v4"
