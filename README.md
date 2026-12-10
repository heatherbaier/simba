# SIMBA — Philippines NAT Reproduction

Instructions for reproducing the Philippines National Achievement Test (NAT) results.

## 1. Get access to Planet imagery

Imagery is not distributed with this repository and must be obtained directly from Planet.

1. Register for an account at https://www.planet.com/ and request access to Planet Basemaps. Academic access is available through Planet's Education and Research program.
2. Once approved, retrieve your API key from your account settings.

## 2. Download the imagery

School coordinates are in `./data/phl_coords.json`. For each school, download the Q2 2016 monthly basemap composite over a 1 km buffer centered on the school coordinate, at 256x256 pixels.

Use the Planet Basemaps API with your API key.

Place the downloaded imagery in `./data/`, alongside `phl_coords.json` and `phl_ys.json`.

## 3. Train a model

Use the following line to train an individual model. The code requires access to a GPU.

```
python3 -m simba.cli.main train
--model biasField
--data-root ./data/
--prefix phl
--ckpt-dir ./artifacts/bf_v1
--epochs 200
--batch-size 64
```

Swap `--model` for any of the architectures:

| Paper name | `--model` value | Where the coordinate enters |
|---|---|---|
| BiasField | `biasField` | bias added to the image features |
| GeoConv | `geoconv` | generates the conv weights |
| CoordConv | `coordConv` | two extra input channels |
| LateFusion | `r18_wc` | MLP, concatenated before the last layer |
| ViT-SatCLIP L10 / L40 | `vit_satclip_l10`, `vit_satclip_l40` | frozen SatCLIP embedding, concatenated at the head |
| ViT CoordToken | `vit_coordtoken` | SatCLIP L=40 embedding as an extra ViT token |

Set `--ckpt-dir` to whatever output directory you want for each run.

`--head-lr` (a separate learning rate for everything outside the backbone) and `--patience` (early stopping) are optional and off by default; the paper's runs use neither.

### ViT models

The ViT models use timm's ImageNet ViT-S/16 (fine-tuned) and the location encoder from [SatCLIP](https://github.com/microsoft/satclip) (frozen). The first `train` downloads both from Hugging Face; if your GPU nodes have no internet, run step 0 of a replication script on a login node first. Images are resized to 224 like the CNNs, and converted from ImageNet normalization to the normalization the ViT weights expect.

The SatCLIP location encoder (spherical harmonics + SIREN) is re-implemented in `simba/models/location_encoders.py` from SatCLIP commit `f02e1cd`, so the SatCLIP repo is not a dependency. It reproduces both of SatCLIP's spherical-harmonic conventions ("analytic", its default, and "closed-form"), and the loader reads which one each checkpoint used.

The coordinate-token model can also use fixed spherical harmonics instead of SatCLIP (`ViTCoordToken(coord_encoder="sh")` in Python; there is no CLI flag for it).

To check whether a trained model uses location at all, `validate --shuffle-coords` also predicts with each test image paired with another instance's coordinates and prints both MAEs.


## 4. Predict on the test split

```
python3 -m simba.cli.main validate --model biasField --data-root ./data/ --prefix phl --ckpt-dir ./artifacts/bf_v1
```

Uses the best checkpoint (the highest `model_epoch<N>.torch`) and unaugmented test images, and writes `test_preds_epoch<N>.csv` (`name, key, pred, label`) to the run folder.

## 5. Run SIMBA

Install dependencies with `pip install -r requirements.txt`. Then run SIMBA over the test split of a trained model:

```
python3 -m simba.cli.main explain \
  --model biasField \
  --ckpt-dir ./artifacts/bf_v1 \
  --data-root ./data/ \
  --prefix phl
```

For each test instance this computes the local variogram (paper Eq. 4) and compares it with a location-randomized null (Eqs. 6–9):

- **Perturbations:** `--m` random bearings (default 16) at each radius in `--distances` (default `0.25,1,2,5,10,15` km). Points are moved along great circles on the sphere, so each perturbed point is exactly *h* km away.
- **Null:** `--n-null` replications (R, default 100). Each one pairs the same image with a random location drawn from the coordinates of other dataset instances (`--null-pool all`, or `train` for training locations only). Locations closer than `--null-exclude-km` (default: the largest radius) are never drawn.
- **Significance:** p = (1 + #{null ≥ observed}) / (R + 1). Benjamini–Hochberg q-values are computed across instances at each distance.

Results go to `<ckpt-dir>/simba/`:

| File | Contents |
|---|---|
| `config.json` | Settings and checkpoint used. A rerun with different settings into the same folder is refused. |
| `local_results.csv` | One row per instance × distance: `image_name, lat, lon, label, distance_km, y0` (unperturbed prediction), `gamma`, `null_mean`, `null_q95`, `p_value`. Rows are appended as instances finish, so an interrupted run resumes where it stopped. |
| `local_results_bh.csv` | The same, plus `q_value`, `sig_raw` (p < α) and `sig_bh` (q < α). |
| `global_summary.csv` | Global variogram (Eq. 5) and % significant (Eq. 10), raw and BH-corrected, per distance. |

`--max-instances 20` gives a quick check. Cost per instance is about (R + 1)(1 + D·m) forward passes, roughly 9,800 with the defaults. These are batched (`--coord-batch`), except for GeoConv, whose hypernetwork can't take several coordinates in one batch.

One instance, with a plot:

```
python3 -m simba.cli.main explain-instance --model biasField --ckpt-dir ./artifacts/bf_v1 \
  --data-root ./data/ --prefix phl --input-coords 14.608,121.009
```

## 6. Build the paper tables

```
python3 -m simba.cli.main tables --out-dir tables/phl \
  --run "PHL NAT Scores|BiasField|./artifacts/bf_v1" \
  --run "PHL NAT Scores|CoordConv|./artifacts/cc_v1"
```

Writes these CSVs, numbered as in the manuscript:
- `table2_accuracy`: R², MAE and MSE from `validate`.
- `table3_global_ps`: mean γ per distance.
- `table4_pct_sig`: BH-corrected % significant; `table4_pct_sig_raw` is uncorrected.
- `table5_spearman`: ρ and p-value between γ and absolute error.
- `effect_size`: RMS prediction shift √(mean 2γ), and that shift as a % of the model's RMSE on the explained instances (both root-mean-square, so the ratio is unit-free).
- `displacement_uncertainty`: the prediction uncertainty a coordinate-displacement scheme causes. Each instance's local variogram is interpolated between the SIMBA distances (a power law in each interval) and averaged over the scheme's distance distribution, giving E[(f(c′) − f(c))²] = E[2γ(h)]. Reported as an RMS shift, as % of RMSE, and as the median and 90th-percentile instance. The default schemes are the DHS ones (Burgert et al. 2013): urban 0–2 km, and rural 0–5 km with 1% up to 10 km, with distance uniform and direction random. Add your own with `--displacement "label|max_km"` or `"label|max:weight,max:weight"` (repeatable; this replaces the defaults).
- `roughness`: the exponent α in γ(h) ∝ h^α, fitted to the mean variogram over the SIMBA distances (least squares in log-log), with a 95% bootstrap CI over instances (`--n-boot`, default 2000). α = 2 means the prediction surface is smooth at these scales; α < 2 means it is rough at fine scales. It is NaN for a model whose predictions never change.
- `roughness_pairs`: the difference in α between every two models on the same dataset, with a paired bootstrap CI and p-value over the instances both explained.
- `morans_i`: spatial autocorrelation of each instance's local semivariance, per model and distance. Moran's I of log γ with 8-nearest-neighbour weights (great-circle distance, row-standardized) and a one-sided permutation p-value (999 permutations). I > 0 means nearby instances have similar sensitivity. Instances with γ = 0 are left out, so a model that ignores location gets NaN.
- `error_adjusted_rmse`: the test RMSE a model would have if every coordinate were off by h (each SIMBA distance) or displaced by a scheme (`scheme` column): RMSE_adj = √(RMSE² + E[δ²]), with E[δ²] = mean 2γ(h) (or the scheme average used in `displacement_uncertainty`), and `pct_increase` = 100(RMSE_adj/RMSE − 1) = 100(√(1 + s²) − 1), s = RMS shift / RMSE. The cross term 2E[(y − ŷ)δ] is taken as 0 (random displacement direction); it can't be checked because `explain` saves only γ, not each perturbed prediction. RMSE here is the test RMSE from `validate`, as in `table2_accuracy`.
- `share_moved`: % of instances whose shift √(2γₓ(h)) (or √ of the scheme-averaged 2γₓ) exceeds τ·RMSE, for τ in `--tau` (default 0.05, 0.1, 0.25 of RMSE).
- `all_per_distance`: everything above in one long table.
- `baseline_agreement` and `baseline_magnitudes`: only for runs where `baselines` has been run (see below).

### Baselines: gradient, GeoShapley-style and ablation

`baselines` computes three standard location attributions on the same test instances as `explain`, so SIMBA can be compared with them:

- **Gradient**: ∂f/∂(north, east) by autograd, in prediction units per km. If the prediction surface is linear over h, a random bearing gives the semivariance γ_grad(h) = |∇f|²·h²/4.
- **GeoShapley-style**: exact Shapley values with two players, the image and the location, over a background of `--n-background` training instances (default 64): `phi_loc` (the location's Shapley value), `geo_main` (the location effect for an average image, GeoShapley's φ_GEO) and `interaction` (image × location). GeoShapley proper uses one player per tabular feature; with an image there are no such features, so this is the exact two-player case.
- **Ablation**: f(I, c) minus the mean prediction with the location replaced by the background locations. This is the same question as SIMBA at dataset-scale distances.

```
python3 -m simba.cli.main baselines --model coordConv --ckpt-dir artifacts/cc_v1 \
  --data-root /path/to/data --prefix phl --split test
```

It writes `<run>/simba/baselines.csv` (reruns resume). `tables` then adds:
- `baseline_agreement`, per distance:
  - `grad_fidelity` = mean γ / mean γ_grad, with a 95% bootstrap CI. A value of 1 at every distance means SIMBA is the squared gradient extrapolated; a value that moves with h means the surface is not locally linear at that scale, which the gradient cannot show.
  - `rho ...`: Spearman correlation between each instance's γ(h) and each baseline's magnitude. A high ρ means the baseline ranks instances the same way.
- `baseline_magnitudes`, per model: RMS φ_loc, φ_GEO, interaction and ablation as % of RMSE (the same scale as `effect_size`), and the RMS gradient per km.

## 7. Map the results

`map` draws one map panel per model. Each test instance is coloured by its displacement-induced prediction shift (as in `displacement_uncertainty`), as % of that model's RMSE, on one log colour scale shared by all panels. Instances whose prediction never changes are hollow grey circles; a run without SIMBA results gets a "Not yet run" placeholder panel. Each panel's subtitle gives the model's RMS shift and roughness α. A PNG (300 dpi) and a vector PDF are written.

```
python3 -m simba.cli.main map --out figures/phl_map.png \
  --coords-json ./data/phl_coords.json \
  --run "PHL NAT Scores|LateFusion|artifacts/phl_r18_wc" \
  --run "PHL NAT Scores|CoordConv|artifacts/phl_coordConv"
```

- `--coords-json`: all dataset locations, drawn faintly for context; it also sets the map extent.
- `--displacement`: the scheme, as in `tables` (default: DHS rural, 0–5 km with 1% to 10 km).
- The basemap is Natural Earth admin-0 countries, downloaded once from the Natural Earth GitHub repository to `~/.cache/simba`. Use `--basemap-resolution 10m` for finer coastlines (13 MB), or `--basemap file.geojson` for a local copy.
- `--ncols` (default 3) and `--title` (default none) control the layout.

## 8. Plot the global variograms

`variograms` draws one panel per dataset and one line per model: the RMS prediction shift √(mean 2γ) as % of the model's RMSE at each SIMBA distance, with a 95% bootstrap band over test instances. Both axes are logarithmic, so a variogram γ ∝ h^α is a straight line of slope α/2; dashed guides show α = 2 (smooth) and α = 1 (rough). Dotted verticals mark the DHS displacement maxima (`--guides-km`, default `2,5`). Each model keeps its colour and marker in every panel. Models with no change at any distance, or without SIMBA results yet, are named in the panel subtitle.

```
python3 -m simba.cli.main variograms --out figures/variograms.png \
  --run "PHL NAT Scores|CoordConv|artifacts/phl_coordConv" \
  --run "DHS Wealth Index|CoordConv|artifacts/dhs_coordConv"
```

## 9. Compare SIMBA with the baselines (figures)

Both figures need `explain` and `baselines` results for each run, and keep the colours and markers of the variograms figure.

`fidelity`: gradient fidelity against distance, one panel per dataset, one line per model. Fidelity is the measured mean γ(h) divided by the gradient's prediction |∇f|²h²/4 (the `baseline_agreement` table), with a 95% bootstrap band. The dashed line at 1 means the gradient predicts the displacement effect exactly; above 1 it understates it, below 1 it overstates it. The DHS displacement radii are shaded (`--shade-km`, default `2,5`).

`shapley-scatter`: per-instance |location Shapley value| against SIMBA's RMS prediction shift at one distance (`--distance-km`, default 5), one panel per model (`--ncols` per row, default 3), grouped by dataset. Both axes are % of the model's RMSE and shared by all panels; the dashed diagonal marks equal size. Each panel prints Spearman ρ over all instances (the same value as in `baseline_agreement`).

```
python3 -m simba.cli.main fidelity --out figures/fidelity.png \
  --run "PHL NAT Scores|CoordConv|artifacts/phl_coordConv" --run "DHS Wealth Index|CoordConv|artifacts/dhs_coordConv"
python3 -m simba.cli.main shapley-scatter --out figures/shapley_vs_simba.png \
  --run "PHL NAT Scores|CoordConv|artifacts/phl_coordConv" --run "DHS Wealth Index|CoordConv|artifacts/dhs_coordConv"
```

## 10. Paper Tables 3-7

`paper-tables` writes the revised paper's results tables, one row per model (`replication/6_tables.sh` runs it for both datasets):
- `paper_table3_accuracy`: R², RMSE, MAE, MAE with the test coordinates shuffled across instances, and its % increase. The shuffled column needs `validate --shuffle-coords` (NaN otherwise).
- `paper_table4_displacement`: for each displacement scheme, the RMS shift and the median and 90th-percentile instance shift, all as % of RMSE.
- `paper_table5_shape`: α with its 95% bootstrap CI, and gradient fidelity with its CI at `--fidelity-km` (default 1, 2, 5 km).
- `paper_table6_reliance`: RMS location Shapley value and ablation effect as % of RMSE, SIMBA's RMS shift at `--radius-km` (default 5) as % of RMSE, and Spearman ρ(γ, |φ_loc|) at that distance.

- `paper_table7_tradeoff`: accuracy against sensitivity, one row per model with the datasets side by side: R², RMSE, % RMSE increase (`error_adjusted_rmse`) and the % of instances moved by more than `--tau` (default 0.10) of RMSE. PHL-style datasets are evaluated at 2 km, datasets whose name starts with "DHS" under the rural scheme; change this with `--tradeoff-at "Dataset=5"` or `"Dataset=urban"`. Pass the runs of both datasets in one call.

`--which` picks tables (default `3,4,5,6,7`). Baseline columns are NaN for runs without `baselines` results.

## Replication scripts

`replication/phl.sh` and `replication/dhs.sh` run the whole pipeline (train → validate → explain → tables) for the four paper models. `replication/phl_rerun_existing.sh` reruns validate, explain and tables on the already-trained PHL checkpoints, without retraining.

Tests: `python3 -m pytest tests`.

## Adding a model

Models live in `simba/models/`, one file each, and share `CoordRegressor` in `simba/models/base.py`. A model is a network with `forward(image, coords) -> [B, 1]`, where `coords` is `[B, 2]` as `(lat, lon)` in degrees. To add one:

```python
from simba.core.registries import ModelRegistry
from simba.models.base import CoordRegressor

@ModelRegistry.register("my_model")          # the name used with --model
class MyModelRegressor(CoordRegressor):
    DEFAULTS = {"pretrained": True}           # every hyperparameter, with its default

    def build_net(self):
        return MyNet(**self.cfg)
```

Then import the module in `simba/models/__init__.py`. Saving, strict loading, the L1 loss and prediction come from the base class. `encode_coords` and `resnet_backbone` in `base.py` are shared helpers.

Checkpoints hold the weights and the model's settings. Loading is strict: if a checkpoint has missing, extra or wrongly shaped weights, `load` raises an error that lists them, rather than silently leaving those weights random.

The original null used for the submitted manuscript (Rayleigh jitter around the observed coordinate, `simba/explain/simba.py`) has been removed; it is in git history at commit 36520a5.
