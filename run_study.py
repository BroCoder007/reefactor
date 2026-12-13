"""Run a matched, retrospective seven-day GBR bleaching study on a READY cube."""
import argparse
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import polars as pl
import torch
import xarray as xr
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.reef.cohort import ledger, observations, partition
from src.reef.experiments import MATRIX, design, neural
from src.reef.features import derive_features
from src.reef.pipeline import open_cube
from src.reef.reporting import provenance, save, support, tables
from src.reef.scoring import calibrate, evaluate, paired
from src.reef.windows import inputs, statistics, tabular

BASE = ["M0", "M1", "M2", "M3", "spatial_dhw"]


def arguments(argv):
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("root", "chart", "output"):
        p.add_argument("--"+name, required=True)
    for name in ("severity", "percent", "archive"):
        p.add_argument("--"+name, help="Optional local file")
    p.add_argument("--audit", action="store_true", help="Export coverage and splits without fitting")
    p.add_argument("--mode", choices=["temporal", "spatial", "spatiotemporal"], default="spatiotemporal")
    p.add_argument("--rotations", nargs="+", type=int, choices=range(5), default=list(range(5)))
    p.add_argument("--balanced", action="store_true")
    p.add_argument("--models", nargs="+", choices=BASE+list(MATRIX), default=BASE+["M4"])
    p.add_argument("--forcing", choices=["persistence", "oracle", "archive", "auxiliary"], default="persistence")
    p.add_argument("--explain", action="store_true")
    p.add_argument("--seeds", type=int, nargs="+", default=[42])
    p.add_argument("--weights", type=float, nargs="+", default=[.1])
    for k, v in dict(lookback=14, lead=7, patch=8, epochs=5, hidden=16, pretrain=0).items():
        p.add_argument("--"+k, type=int, default=v)
    for k, v in dict(lr=.001, exchange=.0001, buffer_km=50., diffusivity=500., dropout=0.).items():
        p.add_argument("--"+k.replace("_", "-"), type=float, default=v)
    cfg = p.parse_args(argv)
    if cfg.mode == "temporal":
        cfg.rotations = [0]
    if (min(cfg.lookback, cfg.lead, cfg.patch, cfg.epochs, cfg.hidden) < 1 or cfg.pretrain < 0
            or not 0 <= cfg.dropout < 1 or min(cfg.seeds) < 0 or max(cfg.seeds) >= 2**32
            or not 10 <= cfg.diffusivity <= 5000 or min(cfg.lr, cfg.exchange, *cfg.weights) <= 0
            or cfg.buffer_km < 0 or not np.isfinite([cfg.lr, cfg.exchange, cfg.buffer_km, *cfg.weights]).all()):
        p.error("Invalid experiment parameters")
    if any(len(v) != len(set(v)) for v in (cfg.seeds, cfg.models, cfg.weights, cfg.rotations)):
        p.error("Duplicate experiment settings")
    if (cfg.forcing == "archive") != bool(cfg.archive):
        p.error("Archive forcing requires --archive, used only with --forcing archive")
    return cfg


def baseline(code, seed, x, rows):
    y = np.array([r["target"] for r in rows["train"]])
    if code == "M0":
        return [np.full(len(rows[s]), y.mean()) for s in ("validation", "test")]
    if len(np.unique(y)) < 2:
        raise ValueError("Both outcome classes required to fit classification baselines")
    if code == "spatial_dhw":
        # Fixed-scale radial basis functions centred only at training cells.
        xy = {k: np.array([[r["cell_lat"], r["cell_lon"]] for r in v]) for k, v in rows.items()}
        centers = np.unique(xy["train"], axis=0)

        def features(split):
            delta = (xy[split][:, None, :] - centers) * [111., 106.]
            return np.column_stack([x[split][:, 0], np.exp(-np.sum(delta**2, axis=-1)/(2*100**2))])

        model = LogisticRegression(random_state=seed).fit(features("train"), y)
        return [model.predict_proba(features(s))[:, 1] for s in ("validation", "test")]
    if code == "M1":
        estimator = LogisticRegression(random_state=seed)
        cols = slice(0, 1)
    elif code == "M2":
        estimator = RandomForestClassifier(n_estimators=100, min_samples_leaf=2, random_state=seed, n_jobs=1)
        cols = slice(1, None)
    else:
        estimator = GradientBoostingClassifier(n_estimators=100, max_depth=2, random_state=seed)
        cols = slice(1, None)
    estimator.fit(x["train"][:, cols], y)
    return [estimator.predict_proba(x[s][:, cols])[:, 1] for s in ("validation", "test")]


def run_fold(ds, folds, masks, names, cfg, path, archive):
    rows = {k: [r for r in v if r["endpoint"] == "chart"] for k, v in folds.items()}
    if not all(rows.values()):
        raise ValueError(f"Insufficient CoralWatch support in {path.name}. Inspect support.json")
    end = max(r["start"] for r in folds["train"]) + cfg.lookback + cfg.lead + 2
    stats = statistics(ds, names, masks["train"], end)
    save(path/"training_statistics.json", stats)
    x = {}
    if set(cfg.models).intersection(BASE[1:]):
        x = {k: tabular(ds, names, v, cfg.lookback) for k, v in rows.items()}
    predictions = {}
    raw_scores = {}
    for code in cfg.models:
        weights = cfg.weights if code in MATRIX and MATRIX[code][1] != "none" else [0.]
        for weight in weights:
            label = f"{code}_w{weight}" if weight else code
            validation, test = [], []
            for seed in cfg.seeds:
                if code in BASE:
                    v, t = baseline(code, seed, x, rows)
                else:
                    directory = path/f"{label}_seed{seed}"
                    val, pred, metrics, explanations = neural(
                        ds, folds, masks, names, stats, cfg, code, weight, seed, directory, archive)
                    save(directory/"test.json", metrics)
                    save(directory/"occlusion.json", explanations)
                    v = [val[r["uid"]] for r in rows["validation"]]
                    t = [pred[r["uid"]] for r in rows["test"]]
                validation.append(v)
                test.append(t)
            raw = np.mean(test, axis=0)
            if code == "M0":
                calibrated, method = raw, {"method": "training_prevalence"}
            else:
                calibrated, method = calibrate([r["target"] for r in rows["validation"]],
                                                np.mean(validation, axis=0), raw)
            save(path/f"{label}_calibration.json", method)
            predictions[label] = calibrated
            raw_scores[label] = evaluate(rows["test"], raw)
            pl.DataFrame({"uid": [r["uid"] for r in rows["test"]], "raw": raw,
                          "seed_sd": np.std(test, axis=0), "probability": calibrated,
                          **{f"seed_{s}": v for s, v in zip(cfg.seeds, test)}}).write_parquet(
                              path/f"{label}_predictions.parquet")
    save(path/"uncalibrated_metrics.json", raw_scores)
    tables(path, {k: evaluate(rows["test"], p) for k, p in predictions.items()})
    return rows["test"], predictions


def run(cfg, ds, output, archive=None):
    names = inputs(ds)
    records = observations(cfg.chart, cfg.percent, cfg.severity)
    rows = ledger(ds, records, cfg.lookback, cfg.lead)
    if not rows:
        raise ValueError("No observations in the supplied tables")
    if archive is not None:
        times = archive.publication.values
        if (not archive.attrs.get("version") or not np.issubdtype(times.dtype, np.datetime64)
                or len(np.unique(times)) != len(times) or np.isnat(times).any()):
            raise ValueError("Forecast archive needs a version and unique UTC publication dates")
        for row in rows:
            if not row["reason"]:
                available = times[times <= np.datetime64(row["issue_utc"][:-1])]
                if not len(available):
                    row["reason"] = "no_forecast_vintage"
                else:
                    row.update(forcing_version=archive.attrs["version"],
                               forcing_published_utc=str(available.max())+"Z")
    if not cfg.audit:
        for code in cfg.models:
            if code in MATRIX:
                design(code, names, ds)
    prepared, empty_tests = [], []
    for rotation in cfg.rotations:
        path = output/f"rotation_{rotation}"
        path.mkdir()
        assigned, folds, masks = partition(ds, rows, cfg.mode, rotation, cfg.buffer_km, cfg.balanced)
        support(path, assigned, folds, masks, ds)
        if not any(r["endpoint"] == "chart" for r in folds["test"]):
            empty_tests.append(rotation)
            continue
        prepared.append((path, folds, masks))
    save(output/"rotations.json", {"requested": cfg.rotations, "no_test_surveys": empty_tests})
    if cfg.audit:
        return
    if not prepared:
        raise ValueError("No held-out CoralWatch surveys. Inspect support.json")
    for path, folds, masks in prepared:
        if not all(any(r["endpoint"] == "chart" for r in rows) for rows in folds.values()):
            raise ValueError(f"Insufficient CoralWatch support in {path.name}. Inspect support.json")
    combined, predictions = [], defaultdict(list)
    for path, folds, masks in prepared:
        test, predicted = run_fold(ds, folds, masks, names, cfg, path, archive)
        combined.extend(test)
        for label, p in predicted.items():
            predictions[label].extend(p)
    if len({r["uid"] for r in combined}) != len(combined):
        raise ValueError("Repeated held-out survey across rotations")
    tables(output, {k: evaluate(combined, p) for k, p in predictions.items()})
    contrasts = {}
    for a, p in predictions.items():
        for b, q in predictions.items():
            if a != b and (b == "M1" or (a.split("_")[0], b.split("_")[0]) in [
                    ("M5", "M4"), ("M6", "M5"), ("M7", "M6"), ("M8", "M7"), ("M9", "M8"),
                    ("M10", "M7"), ("M10", "M9"), ("M11", "M10"), ("B", "A"), ("C", "A"),
                    ("D", "B"), ("D", "C")]):
                contrasts[a+" minus "+b] = paired(combined, p, q, cfg.seeds[0])
    save(output/"paired_brier.json", contrasts)


def main(argv=None):
    cfg = arguments(argv)
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(1)
    with ExitStack() as stack:
        cube = stack.enter_context(open_cube(cfg.root))
        archive = stack.enter_context(xr.open_dataset(cfg.archive)) if cfg.archive else None
        output = Path(cfg.output)
        output.mkdir(parents=True, exist_ok=False)
        provenance(cfg, cube, output)
        if not cfg.audit and cube.nbytes <= 32*1024**2:
            # Small pilots only. Large studies remain lazy and spatially cropped.
            cube.load()
        run(cfg, derive_features(cube), output, archive)
        save(output/"completed.json", {"status": "audit" if cfg.audit else "evaluated"})


if __name__ == "__main__":
    main()
