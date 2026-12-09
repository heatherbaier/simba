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



python3 -m simba.cli.main baselines --model r18_wc --ckpt-dir $RUNS/phl_bs64_r18wc_v4 --data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0

python3 -m simba.cli.main baselines --model coordConv --ckpt-dir $RUNS/phl_bs64_coordConv_v4 --data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0

python3 -m simba.cli.main baselines --model biasField --ckpt-dir $RUNS/phl_bs64_biasField_v4 --data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0

python3 -m simba.cli.main baselines --model vit_satclip_l10 --ckpt-dir $RUNS/phl_vit_satclip_l10 --data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0

python3 -m simba.cli.main baselines --model vit_satclip_l40 --ckpt-dir $RUNS/phl_vit_satclip_l40 --data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0

python3 -m simba.cli.main baselines --model vit_coordtoken --ckpt-dir $RUNS/phl_vit_coordtoken --data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0



PREFIX=western_africa

python3 -m simba.cli.main baselines --model r18_wc --ckpt-dir $RUNS/wa_bs64_r18wc_v4 --data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0

python3 -m simba.cli.main baselines --model coordConv --ckpt-dir $RUNS/wa_bs64_coordConv_v4 --data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0

python3 -m simba.cli.main baselines --model biasField --ckpt-dir $RUNS/wa_bs64_biasField_v4 --data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0

python3 -m simba.cli.main baselines --model vit_satclip_l10 --ckpt-dir $RUNS/wa_vit_satclip_l10 --data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0

python3 -m simba.cli.main baselines --model vit_satclip_l40 --ckpt-dir $RUNS/wa_vit_satclip_l40 --data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0

python3 -m simba.cli.main baselines --model vit_coordtoken --ckpt-dir $RUNS/wa_vit_coordtoken --data-root $DATA_ROOT --prefix $PREFIX --split test --n-background 64 --seed 0