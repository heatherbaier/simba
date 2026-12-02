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
--dataset json
--data-root ./data/
--prefix phl
--ckpt-dir ./artifacts/bf_v1
--epochs 200
--batch-size 64
```

Swap `--model` for any of the four architectures:

| Paper name | `--model` value |
|---|---|
| BiasField | `biasField` |
| GeoConv | `geoconv` |
| CoordConv | `coordConv` |
| LateFusion | `r18_wc` |

Set `--ckpt-dir` to whatever output directory you want for each run.


## 4. Run SIMBA local

Use the following line to create local SIMBA variograms. Average all variogram data to create the global variogram.

```
python3 explain_all_local.py 
--ckpt-dir ./artifacts/bf_v1
--prefix phl
--model biasField
```
