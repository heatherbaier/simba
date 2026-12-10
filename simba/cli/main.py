import json
import os
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
import tqdm
import typer

from ..core.registries import ModelRegistry
from ..training.trainer import Trainer, TrainConfig
from ..data.adapters import SimbaJSONDataset, JSONGeoAdapter, resolve_json_paths
from ..data.instance_index import InstanceIndex
from ..utils.utils import highest_epoch
from ..explain.variogram import (
    SimbaConfig, add_bh_correction, exact_float32, explain_instance, instance_rng,
    make_predict_fn, plot_local_variogram, summarize,
)



app = typer.Typer(help="SIMBA CLI")

@app.command()
def train(
    model: str = typer.Option(..., help="Registered model name, e.g. r18_wc, coordConv, biasField, geoconv"),
    data_root: str = typer.Option(..., help="Folder containing <prefix>_ys.json and <prefix>_coords.json"),
    prefix: str = typer.Option(..., help="Dataset prefix, e.g. 'phl' or 'western_africa'"),
    batch_size: int = 16,
    epochs: int = 2,
    lr: float = 1e-3,
    ckpt_dir: str = "artifacts/checkpoints",
    head_lr: Optional[float] = typer.Option(None, help="Learning rate for everything outside the "
                                            "backbone (default: --lr for all)"),
    patience: Optional[int] = typer.Option(None, help="Stop after this many epochs without a "
                                           "validation improvement (default: never)"),
):
    """Train a model; checkpoints and the val/test split are written to --ckpt-dir."""
    # GeoConv cannot batch coordinates: load one sample at a time and accumulate gradients.
    loader_batch = 1 if model == "geoconv" else batch_size
    ys, coords = resolve_json_paths(data_root, prefix)
    ds = JSONGeoAdapter(root_dir=data_root, ys_path=ys, coords_path=coords,
                        batch_size=loader_batch, ckpt_dir=ckpt_dir)
    mw = ModelRegistry.get(model)()
    cfg = TrainConfig(epochs=epochs, lr=lr, ckpt_dir=ckpt_dir, head_lr=head_lr, patience=patience)
    Trainer(mw, ds, cfg, model, batch_size).fit()



@app.command()
def validate(
    model: str = typer.Option(..., help="Registered model name, e.g. coordConv"),
    data_root: str = typer.Option(..., help="Folder containing the JSONs and images"),
    prefix: str = typer.Option(..., help="Dataset prefix, e.g. 'phl' or 'western_africa'"),
    ckpt_dir: str = typer.Option(..., help="Run directory with model_epoch*.torch and test_indices.txt"),
    device: str = "cuda",
    max_epoch: Optional[int] = typer.Option(None, help="Use the best checkpoint at or before this epoch"),
    shuffle_coords: bool = typer.Option(False, help="Diagnostic: also predict with the test "
                                        "coordinates randomly permuted across instances"),
):
    """Predict on the test split with the best checkpoint (no augmentation).

    Writes <ckpt-dir>/test_preds_epoch<N>.csv with columns name (image path), key
    (image key as in <prefix>_coords.json), pred and label. With --shuffle-coords it adds
    pred_shuffled (each image paired with another test instance's coordinates, seed 0) and
    prints both MAEs: if they are about equal, the model makes little use of location.
    """
    device = _resolve_device(device)
    epoch, path = highest_epoch(ckpt_dir, max_epoch=max_epoch)
    if path is None:
        raise typer.BadParameter(f"No model_epoch*.torch checkpoint in {ckpt_dir}")
    mw = ModelRegistry.get(model)()
    mw.load(str(path))
    mw.net = mw.net.to(device).eval()

    ys, coords = resolve_json_paths(data_root, prefix)
    ds = SimbaJSONDataset(root_dir=data_root, ys_path=ys, coords_path=coords,
                          ckpt_dir=ckpt_dir, validate=True, train=False, augment=False)

    perm = np.random.default_rng(0).permutation(len(ds)) if shuffle_coords else None
    rows = []
    with torch.no_grad():
        for i in tqdm.tqdm(range(len(ds)), desc=f"Predicting (epoch {epoch})"):
            item = ds[i]
            batch = {k: (v.to(device).unsqueeze(0) if hasattr(v, "to") else v) for k, v in item.items()}
            out = mw.forward(batch)
            row = {"name": item["image_name"], "key": ds.items[i],
                   "pred": float(out.reshape(-1)[0]), "label": float(item["label"])}
            if perm is not None:
                batch["coords"] = ds[int(perm[i])]["coords"].to(device).unsqueeze(0)
                row["pred_shuffled"] = float(mw.forward(batch).reshape(-1)[0])
            rows.append(row)

    df = pd.DataFrame(rows)
    out_csv = os.path.join(ckpt_dir, f"test_preds_epoch{epoch}.csv")
    df.to_csv(out_csv, index=False)
    typer.echo(f"Wrote {len(rows)} predictions to {out_csv}")
    if perm is not None:
        mae = (df["pred"] - df["label"]).abs().mean()
        mae_shuf = (df["pred_shuffled"] - df["label"]).abs().mean()
        typer.echo(f"MAE with true coordinates {mae:.4f}; with shuffled coordinates {mae_shuf:.4f}")


# ---------------------------------------------------------------------------
# SIMBA explanation (location-randomized null; see simba/explain/variogram.py)
# ---------------------------------------------------------------------------

# Models whose forward pass cannot take different coordinates in one batch.
_UNBATCHED_COORD_MODELS = {"geoconv"}


def _resolve_device(device: str) -> str:
    """Device for the evaluation commands (validate, explain, explain-instance, baselines).
    Also turns off TF32 so they run in exact float32 (see ``exact_float32``); training keeps it."""
    exact_float32()
    if device.startswith("cuda") and not torch.cuda.is_available():
        typer.echo("CUDA not available; running on CPU.")
        return "cpu"
    return device


def _load_net(model: str, ckpt_dir: str, device: str):
    epoch, path = highest_epoch(ckpt_dir)
    if path is None:
        raise typer.BadParameter(f"No model_epoch*.torch checkpoint in {ckpt_dir}")
    mw = ModelRegistry.get(model)()
    mw.load(str(path))
    return mw.net.to(device).eval(), str(path)


def _read_split(ckpt_dir: str, split: str) -> set:
    p = os.path.join(ckpt_dir, f"{split}_indices.txt")
    if not os.path.exists(p):
        raise typer.BadParameter(f"{p} not found (written by `train`).")
    with open(p) as f:
        return set(f.read().splitlines())


def _eval_dataset_and_pool(data_root: str, prefix: str, ckpt_dir: str, split: str, null_pool: str):
    """Dataset over `split` with no augmentation, plus the null-location pool as (lat, lon)."""
    if not data_root or not prefix:
        raise typer.BadParameter("Pass --data-root and --prefix.")
    ys, coords = resolve_json_paths(data_root, prefix)
    ds = SimbaJSONDataset(root_dir=data_root, ys_path=ys, coords_path=coords,
                          train=False, augment=False)
    all_items = list(ds.items)

    if null_pool == "all":
        pool_keys = all_items
    elif null_pool == "train":
        held_out = _read_split(ckpt_dir, "val") | _read_split(ckpt_dir, "test")
        pool_keys = [k for k in all_items if k not in held_out]
    else:
        raise typer.BadParameter("--null-pool must be 'all' or 'train'.")
    pool = np.array([[ds.coords[k][1], ds.coords[k][0]] for k in pool_keys], dtype=float)  # json is [lon, lat]

    if split != "all":
        ds.items = sorted(set(all_items) & _read_split(ckpt_dir, split))
    return ds, pool


def _instance_coords(ds, name: str):
    lon, lat = ds.coords[name]
    return float(lat), float(lon)


@app.command("explain")
def explain(
    model: str = typer.Option(..., help="Registered model name, e.g. coordConv"),
    ckpt_dir: str = typer.Option(..., help="Run directory with model_epoch*.torch and *_indices.txt"),
    data_root: str = typer.Option(..., help="Folder containing the JSONs and images"),
    prefix: str = typer.Option(..., help="Dataset prefix, e.g. 'phl' or 'western_africa'"),
    split: str = typer.Option("test", help="Instances to explain: test | val | all"),
    distances: str = typer.Option("0.25,1,2,5,10,15", help="Perturbation radii h in km"),
    m: int = typer.Option(16, help="Random bearings per radius"),
    n_null: int = typer.Option(100, help="Null replications R"),
    null_exclude_km: Optional[float] = typer.Option(None, help="Min. distance of null locations from the instance (default: max radius)"),
    null_pool: str = typer.Option("all", help="Null locations drawn from: all | train instance coordinates"),
    seed: int = 0,
    alpha: float = 0.05,
    max_instances: Optional[int] = typer.Option(None, help="Stop after this many instances (for quick checks)"),
    coord_batch: int = typer.Option(256, help="Coordinates per forward pass (forced to 1 for geoconv)"),
    device: str = "cuda",
    out_dir: Optional[str] = typer.Option(None, help="Output folder (default: <ckpt-dir>/simba)"),
):
    """Local + global SIMBA variograms with a location-randomized null.

    Writes to OUT_DIR:
      config.json         settings, so reruns with different settings are refused
      local_results.csv   one row per instance x distance (appended; reruns resume)
      local_results_bh.csv the same plus BH q-values and significance flags
      global_summary.csv  global variogram and % significant per distance
    """
    device = _resolve_device(device)
    cfg = SimbaConfig(distances_km=[float(x) for x in distances.split(",")], m=m, n_null=n_null,
                      null_exclude_km=null_exclude_km, seed=seed)
    net, ckpt_path = _load_net(model, ckpt_dir, device)
    ds, pool = _eval_dataset_and_pool(data_root, prefix, ckpt_dir, split, null_pool)
    max_batch = 1 if model in _UNBATCHED_COORD_MODELS else coord_batch

    out_dir = out_dir or os.path.join(ckpt_dir, "simba")
    os.makedirs(out_dir, exist_ok=True)
    run_cfg = {**cfg.to_dict(), "model": model, "checkpoint": ckpt_path, "prefix": prefix,
               "split": split, "null_pool": null_pool}
    cfg_path = os.path.join(out_dir, "config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            old = json.load(f)
        if old != run_cfg:
            raise typer.BadParameter(f"{out_dir} holds a run with different settings; pass a new --out-dir.\n"
                                     f"existing: {old}\nnew:      {run_cfg}")
    else:
        with open(cfg_path, "w") as f:
            json.dump(run_cfg, f, indent=2)

    local_csv = os.path.join(out_dir, "local_results.csv")
    done = set(pd.read_csv(local_csv, usecols=["image_name"])["image_name"]) if os.path.exists(local_csv) else set()
    typer.echo(f"{len(ds)} instances in split '{split}', {len(done)} already done; null pool {len(pool)} locations.")

    n_new = 0
    for i, name in enumerate(tqdm.tqdm(ds.items, desc="SIMBA")):
        if max_instances is not None and len(done) + n_new >= max_instances:
            break
        if name in done:
            continue
        item = ds[i]
        lat, lon = _instance_coords(ds, name)
        predict = make_predict_fn(net, item["image"], device=device, max_batch=max_batch)
        res = explain_instance(predict, lat, lon, pool, cfg, instance_rng(seed, name))
        res.insert(0, "image_name", name)
        res.insert(1, "lat", lat)
        res.insert(2, "lon", lon)
        res.insert(3, "label", float(item["label"]))
        res.to_csv(local_csv, mode="a", header=not os.path.exists(local_csv), index=False)
        n_new += 1

    results = add_bh_correction(pd.read_csv(local_csv), alpha)
    results.to_csv(os.path.join(out_dir, "local_results_bh.csv"), index=False)
    summary = summarize(results, alpha)
    summary.to_csv(os.path.join(out_dir, "global_summary.csv"), index=False)
    typer.echo(summary.to_string(index=False))


@app.command("explain-instance")
def explain_instance_cmd(
    model: str = typer.Option(..., help="Registered model name, e.g. coordConv"),
    ckpt_dir: str = typer.Option(..., help="Run directory with model_epoch*.torch"),
    data_root: str = typer.Option(..., help="Folder containing the JSONs and images"),
    prefix: str = typer.Option(..., help="Dataset prefix"),
    name: Optional[str] = typer.Option(None, help="Image key as in <prefix>_coords.json"),
    input_coords: Optional[str] = typer.Option(None, help="'lat,lon'; the nearest instance is used"),
    distances: str = "0.25,1,2,5,10,15",
    m: int = 16,
    n_null: int = 100,
    null_exclude_km: Optional[float] = None,
    null_pool: str = "all",
    seed: int = 0,
    alpha: float = 0.05,
    coord_batch: int = 256,
    device: str = "cuda",
    out_dir: Optional[str] = typer.Option(None, help="Output folder (default: <ckpt-dir>/simba/instances)"),
):
    """SIMBA local variogram for one instance: prints the table, saves CSV + plot."""
    if (name is None) == (input_coords is None):
        raise typer.BadParameter("Pass exactly one of --name or --input-coords.")
    device = _resolve_device(device)
    cfg = SimbaConfig(distances_km=[float(x) for x in distances.split(",")], m=m, n_null=n_null,
                      null_exclude_km=null_exclude_km, seed=seed)
    net, _ = _load_net(model, ckpt_dir, device)
    ds, pool = _eval_dataset_and_pool(data_root, prefix, ckpt_dir, "all", null_pool)

    if name is None:
        q_lat, q_lon = (float(x) for x in input_coords.split(","))
        ys, coords = resolve_json_paths(data_root, prefix)
        name = str(InstanceIndex(coords).nearest(q_lat, q_lon)[0][0])
    if name not in ds.coords:
        raise typer.BadParameter(f"{name} not in {prefix}_coords.json")
    i = ds.items.index(name)
    item = ds[i]
    lat, lon = _instance_coords(ds, name)
    max_batch = 1 if model in _UNBATCHED_COORD_MODELS else coord_batch
    predict = make_predict_fn(net, item["image"], device=device, max_batch=max_batch)
    res = explain_instance(predict, lat, lon, pool, cfg, instance_rng(seed, name))

    out_dir = out_dir or os.path.join(ckpt_dir, "simba", "instances")
    os.makedirs(out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(name))[0]
    res.to_csv(os.path.join(out_dir, f"{stem}.csv"), index=False)
    plot_local_variogram(res, os.path.join(out_dir, f"{stem}.png"), alpha=alpha, title=stem)
    typer.echo(f"{name} ({lat:.5f}, {lon:.5f}), y0 = {res['y0'].iloc[0]:.6g}")
    typer.echo(res.drop(columns="y0").to_string(index=False))


@app.command("baselines")
def baselines_cmd(
    model: str = typer.Option(..., help="Registered model name, e.g. coordConv"),
    ckpt_dir: str = typer.Option(..., help="Run directory with model_epoch*.torch and *_indices.txt"),
    data_root: str = typer.Option(..., help="Folder containing the JSONs and images"),
    prefix: str = typer.Option(..., help="Dataset prefix, e.g. 'phl' or 'western_africa'"),
    split: str = typer.Option("test", help="Instances to attribute: test | val | all (use the same as `explain`)"),
    n_background: int = typer.Option(64, help="Background instances (from the training split) for the Shapley and ablation expectations"),
    seed: int = 0,
    max_instances: Optional[int] = typer.Option(None, help="Stop after this many instances (for quick checks)"),
    coord_batch: int = typer.Option(256, help="Coordinates per forward pass (forced to 1 for geoconv)"),
    device: str = "cuda",
    out_dir: Optional[str] = typer.Option(None, help="Output folder (default: <ckpt-dir>/simba, next to the SIMBA results)"),
):
    """Baseline location attributions to compare with SIMBA: coordinate gradient,
    GeoShapley-style two-player Shapley value (image vs location) and location ablation.

    Writes OUT_DIR/baselines.csv (one row per instance; reruns resume) and
    OUT_DIR/baselines_config.json. `tables` picks the file up and adds the comparison tables.
    """
    from ..explain.baselines import Background, attribute_instance

    device = _resolve_device(device)
    net, ckpt_path = _load_net(model, ckpt_dir, device)
    ds, _ = _eval_dataset_and_pool(data_root, prefix, ckpt_dir, split, "all")
    max_batch = 1 if model in _UNBATCHED_COORD_MODELS else coord_batch

    out_dir = out_dir or os.path.join(ckpt_dir, "simba")
    os.makedirs(out_dir, exist_ok=True)
    run_cfg = {"model": model, "checkpoint": ckpt_path, "prefix": prefix, "split": split,
               "n_background": n_background, "seed": seed}
    cfg_path = os.path.join(out_dir, "baselines_config.json")
    if os.path.exists(cfg_path):
        with open(cfg_path) as f:
            old = json.load(f)
        if old != run_cfg:
            raise typer.BadParameter(f"{out_dir} holds baselines with different settings; pass a new --out-dir.\n"
                                     f"existing: {old}\nnew:      {run_cfg}")
    else:
        with open(cfg_path, "w") as f:
            json.dump(run_cfg, f, indent=2)

    # Background: a fixed random sample of training instances (never val or test).
    bg_ds, _ = _eval_dataset_and_pool(data_root, prefix, ckpt_dir, "all", "all")
    held_out = _read_split(ckpt_dir, "val") | _read_split(ckpt_dir, "test")
    train_keys = sorted(k for k in bg_ds.items if k not in held_out)
    if not train_keys:
        raise typer.BadParameter("No training instances for the background.")
    pick = np.random.default_rng(seed).choice(len(train_keys), size=min(n_background, len(train_keys)), replace=False)
    bg_ds.items = [train_keys[i] for i in sorted(pick)]
    bg_images = [bg_ds[i]["image"] for i in range(len(bg_ds))]
    bg_coords = np.array([_instance_coords(bg_ds, k) for k in bg_ds.items])
    bg = Background(net, bg_images, bg_coords, device=device, max_batch=max_batch)

    out_csv = os.path.join(out_dir, "baselines.csv")
    done = set(pd.read_csv(out_csv, usecols=["image_name"])["image_name"]) if os.path.exists(out_csv) else set()
    typer.echo(f"{len(ds)} instances in split '{split}', {len(done)} already done; background {len(bg_ds)} training instances.")

    n_new = 0
    for i, name in enumerate(tqdm.tqdm(ds.items, desc="Baselines")):
        if max_instances is not None and len(done) + n_new >= max_instances:
            break
        if name in done:
            continue
        item = ds[i]
        lat, lon = _instance_coords(ds, name)
        predict = make_predict_fn(net, item["image"], device=device, max_batch=max_batch)
        row = {"image_name": name, "lat": lat, "lon": lon, "label": float(item["label"]),
               **attribute_instance(net, item["image"], lat, lon, bg, predict)}
        pd.DataFrame([row]).to_csv(out_csv, mode="a", header=not os.path.exists(out_csv), index=False)
        n_new += 1
    typer.echo(f"Wrote {out_csv}")


# ---------------------------------------------------------------------------
# Paper tables
# ---------------------------------------------------------------------------

@app.command("tables")
def tables_cmd(
    run: List[str] = typer.Option(..., help="'Dataset|Model|run_dir'; repeat once per trained model, in table order"),
    out_dir: str = typer.Option("tables", help="Folder for the table CSVs"),
    displacement: Optional[List[str]] = typer.Option(
        None, help="Displacement scheme 'label|max_km' or 'label|max:w,max:w' (distance ~ Uniform(0, max)); "
                   "repeatable. Default: DHS urban (0-2 km) and rural (0-5 km, 1% to 10 km)"),
    n_boot: int = typer.Option(2000, help="Bootstrap replicates for the roughness CIs"),
    seed: int = typer.Option(0, help="Bootstrap seed"),
    tau: str = typer.Option("0.05,0.1,0.25", help="Thresholds for share_moved, as fractions of the test RMSE"),
):
    """Build Tables 2-5, effect size, displacement uncertainty and roughness from validate + explain outputs.

    Example:
      tables --run "PHL NAT Scores|Late Fusion|artifacts/phl_r18_wc" \\
             --run "PHL NAT Scores|CoordConv|artifacts/phl_coordConv"
    """
    from ..analysis.tables import Run, build_tables, write_tables

    tables = build_tables([Run.parse(r) for r in run], displacements=displacement, n_boot=n_boot, seed=seed,
                          taus=tuple(float(x) for x in tau.split(",")))
    for p in write_tables(tables, out_dir):
        typer.echo(f"Wrote {p}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for name in ("table2_accuracy", "table3_global_ps", "table4_pct_sig", "displacement_uncertainty", "roughness",
                     "morans_i", "baseline_agreement", "baseline_magnitudes"):
            if name in tables:
                typer.echo(f"\n{name}\n{tables[name].to_string(index=False)}")


@app.command("paper-tables")
def paper_tables_cmd(
    run: List[str] = typer.Option(..., help="'Dataset|Model|run_dir'; repeat once per model, in table order"),
    out_dir: str = typer.Option("tables/paper", help="Folder for the table CSVs"),
    displacement: Optional[List[str]] = typer.Option(
        None, help="Displacement scheme(s) for Table 4, as in `tables` (default: DHS urban and rural)"),
    fidelity_km: str = typer.Option("1,2,5", help="Distances for the gradient-fidelity columns of Table 5"),
    radius_km: float = typer.Option(5.0, help="SIMBA distance for Table 6 (the DHS rural radius)"),
    n_boot: int = typer.Option(2000, help="Bootstrap replicates for the CIs"),
    seed: int = typer.Option(0, help="Bootstrap seed"),
    which: str = typer.Option("3,4,5,6,7", help="Which paper tables to build"),
    tau: float = typer.Option(0.10, help="Table 7: threshold for the share of predictions moved, as a fraction of RMSE"),
    tradeoff_at: Optional[List[str]] = typer.Option(
        None, help="Table 7: 'Dataset=2' (km) or 'Dataset=rural' (a displacement scheme); repeatable. "
                   "Default: datasets starting with 'DHS' use the rural scheme, others 2 km"),
):
    """Paper Tables 3-7: accuracy (with shuffled-coordinate MAE), displacement uncertainty,
    shape and gradient agreement, reliance against displacement sensitivity, and the
    accuracy-sensitivity trade-off (Table 7, one row per model with the datasets side by side:
    pass the runs of all datasets in one call).

    Needs `validate` (with --shuffle-coords for the shuffled column), `explain` and `baselines`."""
    from ..analysis.tables import Run, paper_tables, write_tables

    tables = paper_tables([Run.parse(r) for r in run], displacements=displacement,
                          fidelity_km=tuple(float(x) for x in fidelity_km.split(",")), radius_km=radius_km,
                          n_boot=n_boot, seed=seed, which=tuple(int(x) for x in which.split(",")), tau=tau,
                          tradeoff_at=dict(t.split("=", 1) for t in (tradeoff_at or [])))
    for p in write_tables(tables, out_dir):
        typer.echo(f"Wrote {p}")
    with pd.option_context("display.width", 250, "display.max_columns", 30):
        for name, df in tables.items():
            typer.echo(f"\n{name}\n{df.round(4).to_string(index=False)}")


@app.command("map")
def map_cmd(
    run: List[str] = typer.Option(..., help="'Dataset|Model|run_dir'; one panel per run, in order. "
                                  "A run without SIMBA results is drawn as a 'not yet run' placeholder"),
    out: str = typer.Option(..., help="Output file, e.g. figures/phl_map.png (a PDF and PNG are both written)"),
    coords_json: Optional[str] = typer.Option(None, help="<prefix>_coords.json: all dataset locations, drawn "
                                              "faintly for context and used for the map extent"),
    displacement: Optional[str] = typer.Option(None, help="Scheme as in `tables` (default: DHS rural, "
                                               "0-5 km with 1% to 10 km)"),
    basemap: Optional[str] = typer.Option(None, help="Local Natural Earth admin-0 countries GeoJSON "
                                          "(default: download once to ~/.cache/simba)"),
    basemap_resolution: str = typer.Option("50m", help="10m (finer coastlines, 13 MB) or 50m (3 MB)"),
    ncols: int = typer.Option(3, help="Panels per row"),
    title: Optional[str] = typer.Option(None, help="Figure title (default: none, for a paper figure)"),
):
    """Map each test instance's displacement-induced prediction shift, one panel per model."""
    from ..analysis.maps import make_map
    from ..analysis.tables import Run

    for p in make_map([Run.parse(r) for r in run], out, scheme_spec=displacement, coords_json=coords_json,
                      basemap=basemap, basemap_resolution=basemap_resolution, ncols=ncols, title=title):
        typer.echo(f"Wrote {p}")


@app.command("variograms")
def variograms_cmd(
    run: List[str] = typer.Option(..., help="'Dataset|Model|run_dir'; one panel per dataset, one line per "
                                  "model. Runs without SIMBA results are listed as not yet run"),
    out: str = typer.Option(..., help="Output file, e.g. figures/variograms.png (a PDF and PNG are both written)"),
    n_boot: int = typer.Option(1000, help="Bootstrap replicates for the 95% bands"),
    guides_km: str = typer.Option("2,5", help="Distances for dotted vertical guides (DHS urban, rural maxima); '' for none"),
    sharey: bool = typer.Option(True, help="Same y-axis range in every panel"),
):
    """Global variograms: RMS prediction shift (% of RMSE) against distance, log-log, per dataset."""
    from ..analysis.tables import Run
    from ..analysis.variogram_plot import make_variogram_plot

    guides = tuple(float(x) for x in guides_km.split(",") if x.strip())
    for p in make_variogram_plot([Run.parse(r) for r in run], out, n_boot=n_boot, guides_km=guides, sharey=sharey):
        typer.echo(f"Wrote {p}")


@app.command("fidelity")
def fidelity_cmd(
    run: List[str] = typer.Option(..., help="'Dataset|Model|run_dir'; one panel per dataset, one line per model. "
                                  "Needs `explain` and `baselines` results"),
    out: str = typer.Option(..., help="Output file, e.g. figures/fidelity.png (a PDF and PNG are both written)"),
    n_boot: int = typer.Option(1000, help="Bootstrap replicates for the 95% bands"),
    shade_km: str = typer.Option("2,5", help="Shaded displacement radii (DHS urban, rural maxima)"),
):
    """Gradient fidelity against distance: measured gamma / gradient prediction, per model, log-log."""
    from ..analysis.baseline_plots import make_fidelity_plot
    from ..analysis.tables import Run

    a, b = (float(x) for x in shade_km.split(","))
    for p in make_fidelity_plot([Run.parse(r) for r in run], out, n_boot=n_boot, shade_km=(a, b)):
        typer.echo(f"Wrote {p}")


@app.command("shapley-scatter")
def shapley_scatter_cmd(
    run: List[str] = typer.Option(..., help="'Dataset|Model|run_dir'; one panel per run, one row per dataset. "
                                  "Needs `explain` and `baselines` results"),
    out: str = typer.Option(..., help="Output file, e.g. figures/shapley_vs_simba.png (a PDF and PNG are both written)"),
    distance_km: float = typer.Option(5.0, help="SIMBA distance for the x-axis"),
    ncols: int = typer.Option(3, help="Panels per row"),
):
    """Per-instance |location Shapley value| against SIMBA's RMS shift at one distance, one panel per model."""
    from ..analysis.baseline_plots import make_shapley_scatter
    from ..analysis.tables import Run

    for p in make_shapley_scatter([Run.parse(r) for r in run], out, distance_km=distance_km, ncols=ncols):
        typer.echo(f"Wrote {p}")


if __name__ == "__main__":
    app()
