import json
import os
from typing import List, Optional

import numpy as np
import pandas as pd
import torch
import tqdm
import typer

from ..core.registries import ModelRegistry, DatasetRegistry
from ..training.trainer import Trainer, TrainConfig
from ..data.adapters import SimbaJSONDataset, JSONGeoAdapter, resolve_json_paths
from ..data.instance_index import InstanceIndex
from ..utils.utils import highest_epoch
from ..explain.variogram import (
    SimbaConfig, add_bh_correction, explain_instance, instance_rng,
    make_predict_fn, plot_local_variogram, summarize,
)



app = typer.Typer(help="SIMBA CLI")

@app.command()
def train(
    model: str = "tang2015",
    dataset: str = "json",   # 'json' triggers generic loader
    data_root: str = typer.Option("", help="Folder containing JSONs and images"),
    prefix: str = typer.Option("", help="Dataset prefix, e.g., 'phl' or 'western_africa'"),
    with_neighbors: bool = False,
    batch_size: int = 16,
    epochs: int = 2,
    lr: float = 1e-3,
    ckpt_dir: str = "artifacts/checkpoints",
):

    saved_batch_size = batch_size
    if model == "geoconv":
        batch_size = 1

    
    print("WITH NEIGHBORS: ", with_neighbors)
    # Build dataset
    if dataset == "json":
        if not data_root or not prefix:
            raise typer.BadParameter("When dataset='json', you must pass --data-root and --prefix.")
        ys, coords, dup = resolve_json_paths(data_root, prefix, with_neighbors=with_neighbors)
        ds = JSONGeoAdapter(
            root_dir=data_root,
            ys_path=ys,
            coords_path=coords,
            dup_path=dup,
            batch_size=batch_size,
            ckpt_dir = ckpt_dir
        )
    else:
        ds = DatasetRegistry.get(dataset)()

    # Build model
    mw = ModelRegistry.get(model)()

    # Fail early if Tang model requires neighbors but user disabled it
    if model == "tang2015" and not with_neighbors:
        raise typer.BadParameter("Tang2015 model requires neighbors. Use --with-neighbors true.")

    cfg = TrainConfig(epochs=epochs, lr=lr, ckpt_dir=ckpt_dir)
    Trainer(mw, ds, cfg, model, saved_batch_size).fit()



@app.command()
def validate(
    model: str = typer.Option(..., help="Registered model name, e.g. coordConv"),
    dataset: str = typer.Option("json", help="Only 'json' is supported"),
    data_root: str = typer.Option(..., help="Folder containing the JSONs and images"),
    prefix: str = typer.Option(..., help="Dataset prefix, e.g. 'phl' or 'western_africa'"),
    ckpt_dir: str = typer.Option(..., help="Run directory with model_epoch*.torch and test_indices.txt"),
    device: str = "cuda",
    max_epoch: Optional[int] = typer.Option(None, help="Use the best checkpoint at or before this epoch"),
):
    """Predict on the test split with the best checkpoint (no augmentation).

    Writes <ckpt-dir>/test_preds_epoch<N>.csv with columns name (image path), key
    (image key as in <prefix>_coords.json), pred and label.
    """
    if dataset != "json":
        raise typer.BadParameter("Only --dataset json is supported.")
    device = _resolve_device(device)
    epoch, path = highest_epoch(ckpt_dir, max_epoch=max_epoch)
    if path is None:
        raise typer.BadParameter(f"No model_epoch*.torch checkpoint in {ckpt_dir}")
    mw = ModelRegistry.get(model)()
    mw.load(str(path))
    mw.net = mw.net.to(device).eval()

    ys, coords, _ = resolve_json_paths(data_root, prefix, with_neighbors=False)
    ds = SimbaJSONDataset(root_dir=data_root, ys_path=ys, coords_path=coords, dup_path=None,
                          ckpt_dir=ckpt_dir, validate=True, train=False, augment=False)

    rows = []
    with torch.no_grad():
        for i in tqdm.tqdm(range(len(ds)), desc=f"Predicting (epoch {epoch})"):
            item = ds[i]
            batch = {k: (v.to(device).unsqueeze(0) if hasattr(v, "to") else v) for k, v in item.items()}
            out = mw.forward(batch)
            rows.append({"name": item["image_name"], "key": ds.items[i],
                         "pred": float(out.reshape(-1)[0]), "label": float(item["label"])})

    out_csv = os.path.join(ckpt_dir, f"test_preds_epoch{epoch}.csv")
    pd.DataFrame(rows).to_csv(out_csv, index=False)
    typer.echo(f"Wrote {len(rows)} predictions to {out_csv}")


# ---------------------------------------------------------------------------
# SIMBA explanation (location-randomized null; see simba/explain/variogram.py)
# ---------------------------------------------------------------------------

# Models whose forward pass cannot take different coordinates in one batch.
_UNBATCHED_COORD_MODELS = {"geoconv"}


def _resolve_device(device: str) -> str:
    if device.startswith("cuda") and not torch.cuda.is_available():
        typer.echo("CUDA not available; running on CPU.")
        return "cpu"
    return device


def _load_net(model: str, ckpt_dir: str, device: str):
    if model == "tang2015":
        raise typer.BadParameter("SIMBA explain does not support tang2015 (needs neighbor images).")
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
    ys, coords, _ = resolve_json_paths(data_root, prefix, with_neighbors=False)
    ds = SimbaJSONDataset(root_dir=data_root, ys_path=ys, coords_path=coords, dup_path=None,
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
        ys, coords, _ = resolve_json_paths(data_root, prefix, with_neighbors=False)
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


# ---------------------------------------------------------------------------
# Paper tables
# ---------------------------------------------------------------------------

@app.command("tables")
def tables_cmd(
    run: List[str] = typer.Option(..., help="'Dataset|Model|run_dir'; repeat once per trained model, in table order"),
    out_dir: str = typer.Option("tables", help="Folder for the table CSVs"),
):
    """Build Tables 2-5 and the effect-size table from validate + explain outputs.

    Example:
      tables --run "PHL NAT Scores|Late Fusion|artifacts/phl_r18_wc" \\
             --run "PHL NAT Scores|CoordConv|artifacts/phl_coordConv"
    """
    from ..analysis.tables import Run, build_tables, write_tables

    tables = build_tables([Run.parse(r) for r in run])
    for p in write_tables(tables, out_dir):
        typer.echo(f"Wrote {p}")
    with pd.option_context("display.width", 200, "display.max_columns", 20):
        for name in ("table2_accuracy", "table3_global_ps", "table4_pct_sig"):
            typer.echo(f"\n{name}\n{tables[name].to_string(index=False)}")


if __name__ == "__main__":
    app()
