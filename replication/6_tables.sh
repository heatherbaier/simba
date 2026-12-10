#!/usr/bin/env bash
# Paper Tables 3-7 for both datasets, from the existing runs (no retraining, no SIMBA reruns):
#   Table 3  accuracy: R2, RMSE, MAE, and MAE with test coordinates shuffled across instances
#   Table 4  displacement uncertainty: shift as % of RMSE under the DHS urban and rural schemes,
#            with the median and 90th-percentile instance
#   Table 5  shape and gradient agreement: alpha with its 95% CI, gradient fidelity at 1, 2, 5 km
#   Table 6  reliance against displacement sensitivity: RMS location Shapley value and ablation
#            effect, SIMBA shift at 5 km (all % of RMSE), per-instance rho(gamma, |phi_loc|)
#   Table 7  accuracy-sensitivity trade-off, both datasets side by side: R2, RMSE, % RMSE increase
#            and % of predictions moved by > 10% of RMSE (PHL at 2 km, DHS under the rural scheme)
# Step 1 reruns `validate --shuffle-coords` (test-set predictions only; fast). It rewrites each
# run's test_preds_epoch<N>.csv with the same predictions plus a pred_shuffled column.
# Run from the repository root:  bash replication/6_tables.sh
set -euo pipefail

DATA_ROOT=/data/hbaier/data_jsons        # EDIT: folder with the <prefix>_coords.json / _ys.json and images
RUNS=/data/hbaier/simba/artifacts        # EDIT: folder holding the run folders

# ---------------------------------------------------------------------------
# 1. Shuffled-coordinate predictions (adds pred_shuffled; prefix given on every line)
# ---------------------------------------------------------------------------
V="python3 -m simba.cli.main validate --data-root $DATA_ROOT --shuffle-coords"

$V --prefix phl --model r18_wc          --ckpt-dir $RUNS/phl_bs64_r18wc_v4
$V --prefix phl --model coordConv       --ckpt-dir $RUNS/phl_bs64_coordConv_v4
$V --prefix phl --model biasField       --ckpt-dir $RUNS/phl_bs64_biasField_v4
$V --prefix phl --model vit_satclip_l10 --ckpt-dir $RUNS/phl_vit_satclip_l10
$V --prefix phl --model vit_satclip_l40 --ckpt-dir $RUNS/phl_vit_satclip_l40
$V --prefix phl --model vit_coordtoken  --ckpt-dir $RUNS/phl_vit_coordtoken

$V --prefix western_africa --model r18_wc          --ckpt-dir $RUNS/wa_bs64_r18wc_v4
$V --prefix western_africa --model coordConv       --ckpt-dir $RUNS/wa_bs64_coordConv_v4
$V --prefix western_africa --model biasField       --ckpt-dir $RUNS/wa_bs64_biasField_v4
$V --prefix western_africa --model vit_satclip_l10 --ckpt-dir $RUNS/wa_vit_satclip_l10
$V --prefix western_africa --model vit_satclip_l40 --ckpt-dir $RUNS/wa_vit_satclip_l40
$V --prefix western_africa --model vit_coordtoken  --ckpt-dir $RUNS/wa_vit_coordtoken

# ---------------------------------------------------------------------------
# 2. Tables 3-6, one folder per dataset (paper_table3_accuracy.csv ... paper_table6_reliance.csv)
# ---------------------------------------------------------------------------
python3 -m simba.cli.main paper-tables --which 3,4,5,6 --out-dir tables/paper/phl_nat \
  --run "PHL NAT Scores|LateFusion|$RUNS/phl_bs64_r18wc_v4" \
  --run "PHL NAT Scores|CoordConv|$RUNS/phl_bs64_coordConv_v4" \
  --run "PHL NAT Scores|BiasField|$RUNS/phl_bs64_biasField_v4" \
  --run "PHL NAT Scores|ViT-SatCLIP L10|$RUNS/phl_vit_satclip_l10" \
  --run "PHL NAT Scores|ViT-SatCLIP L40|$RUNS/phl_vit_satclip_l40" \
  --run "PHL NAT Scores|ViT CoordToken|$RUNS/phl_vit_coordtoken"

python3 -m simba.cli.main paper-tables --which 3,4,5,6 --out-dir tables/paper/western_africa \
  --run "DHS Western Africa|LateFusion|$RUNS/wa_bs64_r18wc_v4" \
  --run "DHS Western Africa|CoordConv|$RUNS/wa_bs64_coordConv_v4" \
  --run "DHS Western Africa|BiasField|$RUNS/wa_bs64_biasField_v4" \
  --run "DHS Western Africa|ViT-SatCLIP L10|$RUNS/wa_vit_satclip_l10" \
  --run "DHS Western Africa|ViT-SatCLIP L40|$RUNS/wa_vit_satclip_l40" \
  --run "DHS Western Africa|ViT CoordToken|$RUNS/wa_vit_coordtoken"

# ---------------------------------------------------------------------------
# 3. Table 7, both datasets in one table (tables/paper/paper_table7_tradeoff.csv)
# ---------------------------------------------------------------------------
python3 -m simba.cli.main paper-tables --which 7 --out-dir tables/paper \
  --run "PHL NAT Scores|LateFusion|$RUNS/phl_bs64_r18wc_v4" \
  --run "PHL NAT Scores|CoordConv|$RUNS/phl_bs64_coordConv_v4" \
  --run "PHL NAT Scores|BiasField|$RUNS/phl_bs64_biasField_v4" \
  --run "PHL NAT Scores|ViT-SatCLIP L10|$RUNS/phl_vit_satclip_l10" \
  --run "PHL NAT Scores|ViT-SatCLIP L40|$RUNS/phl_vit_satclip_l40" \
  --run "PHL NAT Scores|ViT CoordToken|$RUNS/phl_vit_coordtoken" \
  --run "DHS Western Africa|LateFusion|$RUNS/wa_bs64_r18wc_v4" \
  --run "DHS Western Africa|CoordConv|$RUNS/wa_bs64_coordConv_v4" \
  --run "DHS Western Africa|BiasField|$RUNS/wa_bs64_biasField_v4" \
  --run "DHS Western Africa|ViT-SatCLIP L10|$RUNS/wa_vit_satclip_l10" \
  --run "DHS Western Africa|ViT-SatCLIP L40|$RUNS/wa_vit_satclip_l40" \
  --run "DHS Western Africa|ViT CoordToken|$RUNS/wa_vit_coordtoken"
