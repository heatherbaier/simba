#!/usr/bin/env bash
# Reruns the PHL analysis on the already-trained checkpoints (the *_v4 runs), without retraining:
# test-set predictions without augmentation, SIMBA with the location-randomized null, then tables.
# Run from the repository root:  bash replication/phl_rerun_existing.sh
# Old outputs in the run folders (epoch<N>_preds.csv, local_variogram_summaries/) are not touched;
# new ones go to test_preds_epoch<N>.csv and simba/.
set -euo pipefail

DATA_ROOT=/data/hbaier/data_jsons                 # EDIT: folder with phl_coords.json, phl_ys.json and images
RUNS=/data/hbaier/simba/artifacts        # EDIT: folder holding the phl_bs64_*_v4 run folders
PREFIX=phl


python3 -m simba.cli.main validate --model r18_wc --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/phl_bs64_r18wc_v4

python3 -m simba.cli.main validate --model coordConv --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/phl_bs64_coordConv_v4

python3 -m simba.cli.main validate --model biasField --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/phl_bs64_biasField_v4

python3 -m simba.cli.main validate --model vit_satclip_l10 --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/phl_vit_satclip_l10

python3 -m simba.cli.main validate --model vit_satclip_l40 --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/phl_vit_satclip_l40

python3 -m simba.cli.main validate --model vit_coordtoken --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/phl_vit_coordtoken

PREFIX=western_africa

python3 -m simba.cli.main validate --model r18_wc --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/wa_bs64_r18wc_v4

python3 -m simba.cli.main validate --model coordConv --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/wa_bs64_coordConv_v4

python3 -m simba.cli.main validate --model biasField --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/wa_bs64_biasField_v4

python3 -m simba.cli.main validate --model vit_satclip_l10 --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/wa_vit_satclip_l10

python3 -m simba.cli.main validate --model vit_satclip_l40 --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/wa_vit_satclip_l40

python3 -m simba.cli.main validate --model vit_coordtoken --data-root $DATA_ROOT --prefix $PREFIX --ckpt-dir $RUNS/wa_vit_coordtoken