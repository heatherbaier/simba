#!/usr/bin/env bash
# Reruns the PHL analysis on the already-trained checkpoints (the *_v4 runs), without retraining:
# test-set predictions without augmentation, SIMBA with the location-randomized null, then tables.
# Run from the repository root:  bash replication/phl_rerun_existing.sh
# Old outputs in the run folders (epoch<N>_preds.csv, local_variogram_summaries/) are not touched;
# new ones go to test_preds_epoch<N>.csv and simba/.
set -euo pipefail

DATA_ROOT=/data/hbaier/data_jsons                 # EDIT: folder with phl_coords.json, phl_ys.json and images
RUNS=/data/hbaier/simba/artifacts        # EDIT: folder holding the phl_bs64_*_v4 run folders
PREFIX=western_africa
EXPLAIN_ARGS="--data-root $DATA_ROOT --prefix $PREFIX --split test --distances 0.25,1,2,5,10,15 --m 16 --n-null 100 --seed 0"


python3 -m simba.cli.main variograms --out figures/variograms.png \
  --run "PHL NAT Scores|LateFusion|$RUNS/phl_bs64_r18wc_v4" \
  --run "PHL NAT Scores|CoordConv|$RUNS/phl_bs64_coordConv_v4" \
  --run "PHL NAT Scores|BiasField|$RUNS/phl_bs64_biasField_v4" \
  --run "PHL NAT Scores|ViT-SatCLIP L10|$RUNS/phl_vit_satclip_l10" \
  --run "PHL NAT Scores|ViT-SatCLIP L40|$RUNS/phl_vit_satclip_l40" \
  --run "PHL NAT Scores|ViT CoordToken|$RUNS/phl_vit_coordtoken" \
  --run "DHS Western Africa|LateFusion|$RUNS/wa_bs64_r18wc_v4" \
  --run "DHS Western Africa|CoordConv|$RUNS/wa_bs64_coordConv_v4" \
  --run "DHS Western Africa|BiasField|$RUNS/wa_bs64_biasField_v4" \
  --run "DHS Western Africa|BiasField|$RUNS/wa_bs64_biasField_v4" \
  --run "DHS Western Africa|ViT-SatCLIP L10|$RUNS/wa_vit_satclip_l10" \
  --run "DHS Western Africa|ViT-SatCLIP L40|$RUNS/wa_vit_satclip_l40" \
  --run "DHS Western Africa|ViT CoordToken|$RUNS/wa_vit_coordtoken"
  

python3 -m simba.cli.main map --out figures/phl_map.png --coords-json /data/hbaier/data_jsons/phl_coords.json --run "PHL NAT Scores|LateFusion|$RUNS/phl_bs64_r18wc_v4" --run "PHL NAT Scores|CoordConv|$RUNS/phl_bs64_coordConv_v4" --run "PHL NAT Scores|BiasField|$RUNS/phl_bs64_biasField_v4" --run "PHL NAT Scores|ViT-SatCLIP L10|$RUNS/phl_vit_satclip_l10" --run "PHL NAT Scores|ViT-SatCLIP L40|$RUNS/phl_vit_satclip_l40" --run "PHL NAT Scores|ViT CoordToken|$RUNS/phl_vit_coordtoken"


python3 -m simba.cli.main map --out figures/wa_map.png --coords-json /data/hbaier/data_jsons/western_africa_coords.json --run "DHS Western Africa|LateFusion|$RUNS/wa_bs64_r18wc_v4" --run "DHS Western Africa|CoordConv|$RUNS/wa_bs64_coordConv_v4" --run "DHS Western Africa|BiasField|$RUNS/wa_bs64_biasField_v4" --run "DHS Western Africa|ViT-SatCLIP L10|$RUNS/wa_vit_satclip_l10" --run "DHS Western Africa|ViT-SatCLIP L40|$RUNS/wa_vit_satclip_l40" --run "DHS Western Africa|ViT CoordToken|$RUNS/wa_vit_coordtoken"


python3 -m simba.cli.main fidelity --out figures/fidelity.png \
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


python3 -m simba.cli.main shapley-scatter --out figures/shapley_vs_simba.png \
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