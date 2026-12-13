"""Offline test observations exercise protocols, not evidence of forecasting skill."""
from datetime import date
import json

import numpy as np
import polars as pl
import pytest
import torch
import xarray as xr

import run_study
from src.reef.catalog import SOURCES, ERA5_SHORT
from src.reef.cohort import ledger, partition, balanced_blocks
from src.reef.experiments import biological_loss, design, WarningModel
from src.reef.features import derive_features
from src.reef.harmonize import harmonize
from src.reef.physics import ForcedSurfaceBudget
from src.reef.planning import Job, load_config, iter_jobs
from src.reef.scoring import calibrate, evaluate, paired
from src.reef.windows import SST, DHW, TRANSPORT, inputs, statistics, window, archive_forcing


def ocean():
    times = np.arange("2021-11-01", "2025-03-01", dtype="datetime64[D]")
    coords = dict(time=times, lat=np.arange(-18., -17., .25), lon=np.arange(146., 147., .25))
    ds = xr.Dataset(coords=coords)
    rng = np.random.default_rng(2)
    for key in ("noaa", "physics", "waves", "era5"):
        for field in SOURCES[key]["features"]:
            val = rng.uniform(.1, .5, (len(times), 4, 4)).astype("f4")
            if field.name in (SST, "ocean_temperature"):
                val += 28
            if field.name == "mixed_layer_depth":
                val += 10
            ds[field.name] = (("time", "lat", "lon"), val,
                              dict(source=key, role=field.role, units=field.units))
    ds["model_domain"] = (("lat", "lon"), np.ones((4, 4), bool))
    return ds


def records():
    for year in (2021, 2022, 2025):
        for n in range(10):
            yield dict(day=date(year, 12 if year == 2021 else 2, 1+n), target=float(n % 2),
                       lat=-17.75, lon=146.25, reason=None, uid=f"{year}_{n}", endpoint="chart")


def fixture_files(path):
    chart, severity, percent = [], [], []
    for n, r in enumerate(records()):
        common = dict(lat=r["lat"], lon=r["lon"])
        for i in range(15):
            value = 1 if r["target"] and i < 5 else 4
            chart.append(dict(**common, survey_id=r["uid"], local_survey_date=r["day"],
                              coral_type="Plate corals", coral_number=str(i), valid_chart_range=True,
                              lightest=f"B{value}", darkest=f"B{value}", chart_mean=float(value)))
        obs = dict(**common, survey_date=r["day"], source_row=n)
        severity.append(dict(**obs, severity_eligible=True, Bleaching=1+n%4, Site="S1"))
        percent.append(dict(**obs, target_valid=True, bleaching_percent=30., Site_ID="S1"))
    args = []
    for key, data in (("chart", chart), ("severity", severity), ("percent", percent)):
        file = path/f"{key}.parquet"
        pl.DataFrame(data).write_parquet(file)
        args.extend(["--"+key, str(file)])
    return args


@pytest.fixture
def cfg():
    return run_study.arguments(["--root", "a", "--chart", "b", "--output", "c", "--patch", "4"])


def test_issue_cutoff_and_masking(cfg):
    ds = ocean()
    names = inputs(ds)
    assert DHW not in names
    rows = ledger(ds, records(), 14, 7)
    r = rows[0]
    assert r["last_input"] == date(2021, 11, 22)
    assert r["issue_utc"] == "2021-11-23T14:00:00Z"
    mask = ds.model_domain.values.copy()
    mask[0] = False
    stats = statistics(ds, names, mask, 20)
    before = window(ds, [r], mask, names, stats, cfg, TRANSPORT)
    ds[SST].values[:, 0] = 100
    ds[SST].values[22:] += 10
    ds.water_u.values[22:] += 2
    assert stats == statistics(ds, names, mask, 20)
    after = window(ds, [r], mask, names, stats, cfg, TRANSPORT)
    assert torch.equal(before["x"], after["x"])
    assert not before["x"][..., 0, :].any()
    assert not torch.equal(before["target"], after["target"])
    assert torch.equal(before["forcing"]["water_u"], after["forcing"]["water_u"])
    cfg.forcing = "oracle"
    assert not torch.equal(before["forcing"]["water_u"],
                           window(ds, [r], mask, names, stats, cfg, TRANSPORT)["forcing"]["water_u"])
    cfg.forcing = "auxiliary"
    assert not torch.equal(before["forcing"]["water_u"],
                           window(ds, [r], mask, names, stats, cfg, TRANSPORT)["forcing"]["water_u"])


def test_forecast_vintages_and_units():
    ds = ocean()
    row = ledger(ds, records(), 14, 7)[0]
    arc = ds[TRANSPORT].isel(time=slice(22, 31)).expand_dims(
        publication=np.array(["2021-11-23T12", "2021-11-23T15"], dtype="datetime64[h]"))
    arc.attrs["version"] = "synthetic-v1"
    args = (row, TRANSPORT, arc.time.values, arc.lat.values, arc.lon.values)
    assert archive_forcing(arc, *args).publication.values == arc.publication.values[0]
    with pytest.raises(ValueError, match="published"):
        archive_forcing(arc.isel(publication=[1]), *args)
    arc.water_u.attrs["units"] = "invalid"
    with pytest.raises(ValueError, match="units"):
        archive_forcing(arc, *args)


def test_blocks_never_cross_splits():
    ds = ocean().assign_coords(lat=np.arange(-20., -16.), lon=np.arange(146., 150.))
    items = [dict(r, uid=f"{r['uid']}-{i}-{j}", lat=y, lon=x)
             for i, y in enumerate(ds.lat.values) for j, x in enumerate(ds.lon.values) for r in records()]
    items.append(dict(items[0], uid="duplicate_exposure"))
    rows = ledger(ds, items, 14, 7)
    assert balanced_blocks(rows) == balanced_blocks([dict(r, target=1-r["target"]) for r in rows])
    for mode in ("spatial", "spatiotemporal"):
        seen = []
        for rotation in range(5):
            assigned, folds, masks = partition(ds, rows, mode, rotation)
            assert np.max(sum(masks.values())) == 1
            assert len(set(r["split"] for r in (assigned[0], assigned[-1]))) == 1
            seen.extend(r["uid"] for r in folds["test"])
            assert not ({r["block"] for r in folds["train"]} & {r["block"] for r in folds["test"]})
        assert len(seen) == len(set(seen)) == (160 if mode == "spatiotemporal" else len(rows))
    rows[0].update(day=date(2022, 1, 4), begin=date(2021, 12, 13))
    assert partition(ds, rows, "temporal", 0)[0][0]["reason"] == "overlapping_history"


def test_physics_and_sparse_losses():
    ds = ocean()
    public = ds.drop_vars([f.name for f in SOURCES["era5"]["features"]])
    assert design("M9", inputs(public), public)[2] == TRANSPORT
    with pytest.raises(ValueError, match="net_heat_flux"):
        design("M10", inputs(public), public)
    model = WarningModel(1, 2, 7, 0.)
    out = model(torch.ones(1, 3, 2, 4, 4), (1, 1))
    assert biological_loss(out, [], True) == {}
    parts = biological_loss(out, [dict(endpoint="chart", target=1.)], True)
    parts["chart"].backward()
    assert model.chart.weight.grad is not None and model.ordinal.weight.grad is None
    budget = ForcedSurfaceBudget()
    t = torch.full((1, 2, 4, 4), 28.)
    zero = torch.zeros_like(t[:, :1])
    forcing = dict(water_u=zero, water_v=zero)
    axes = (ds.lat.values, ds.lon.values)
    assert budget(t, forcing, *axes, kind="transport") == 0
    forcing.update(net_heat_flux=zero, mixed_layer_depth=zero+10, significant_wave_height=zero+1,
                   wave_energy_period=zero+5, ocean_temperature=zero+27)
    residual, mask = budget.residual(t, forcing, *axes, wave_exchange=.0001)
    assert mask.all() and torch.allclose(residual, zero[:, :, :2, :2]+2e-6)


def test_calibration_and_cluster_scores():
    rows = list(records())
    assert calibrate([1], [.1], [.7])[1]["method"].startswith("identity")
    for i, row in enumerate(rows):
        row["block"] = "a" if i < 29 else "b"
    assert evaluate(rows[:1], [.1])["survey"]["pr_auc"] is None
    y = np.array([r["target"] for r in rows])
    p = y.copy()
    p[-1] = 0
    result = evaluate(rows, p)
    assert result["survey"]["brier"] == pytest.approx(1/30)
    assert result["block_brier"] == .5
    delta = paired(rows, p, y, 1, 20)
    assert delta["block_delta"] == .5 and delta["drop_block"]["b"] == 0
    assert paired(rows[:1], p[:1], y[:1], 1)["block_interval"] is None


def test_era5_all_fields_and_ending_hour():
    job = Job("t", "2021-01-31", "2021-01-31", (-18., -17.), (146., 147.), .25)
    coords = dict(valid_time=np.arange("2021-01-31T00", "2021-02-01T01", dtype="datetime64[h]"),
                  latitude=np.arange(-18.25, -16.5, .25), longitude=np.arange(145.75, 147.5, .25))
    ds = xr.Dataset(coords=coords)
    for f in SOURCES["era5"]["features"]:
        data = np.broadcast_to(np.arange(25.)[:, None, None], (25, 7, 7))
        ds[ERA5_SHORT[f.native]] = (tuple(coords), data, {"units": f.units})
    got = harmonize(ds, "era5", job)
    assert len(got.data_vars) == 16
    assert np.allclose(got.mean_sea_level_pressure, 11.5)
    assert np.allclose(derive_features(got).net_heat_flux, 50.)
    incomplete = harmonize(ds.isel(valid_time=slice(0, -1)), "era5", job)
    assert np.isnan(incomplete.latent_heat_flux.values).all()
    with pytest.raises(ValueError, match="hourly"):
        harmonize(ds.assign_coords(valid_time=ds.valid_time+np.timedelta64(5, "m")), "era5", job)
    assert load_config("configs/southern_probe.yaml")["zarr_layout_index"] == {"bgc": 1, "waves": 1}


def test_cds_adapter_month_boundary(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import cdsapi
    from src.reef import sources
    from src.reef.catalog import is_mean_rate

    requests = []
    fields = {f.native: f for f in SOURCES["era5"]["features"]}

    def retrieve(dataset, request):
        requests.append(request)
        assert len({is_mean_rate(fields[k]) for k in request["variable"]}) == 1
        return SimpleNamespace(location=request)

    def download(request, path, limits):
        start = f"2021-{request['month'][0]}-{int(request['day'][0]):02}"
        times = np.datetime64(start)+np.arange(24)*np.timedelta64(1, "h")
        coords = dict(valid_time=times, latitude=np.arange(-18.25, -16.5, .25),
                      longitude=np.arange(145.75, 147.5, .25))
        ds = xr.Dataset(coords=coords)
        for key in request["variable"]:
            ds[ERA5_SHORT[key]] = (tuple(coords), np.ones((24, 7, 7)), {"units": fields[key].units})
        ds.to_netcdf(path)
        return {"download_bytes": path.stat().st_size}

    monkeypatch.setattr(cdsapi, "Client", lambda **kwargs: SimpleNamespace(retrieve=retrieve))
    monkeypatch.setenv("CDSAPI_KEY", "offline-fixture")
    monkeypatch.setattr(sources, "download", download)
    job = Job("x", "2021-01-31", "2021-01-31", (-18., -17.), (146., 147.), .25)
    ds, provenance = sources.fetch_source("era5", job, load_config("configs/research.yaml"), tmp_path)
    assert len(requests) == 4 and requests[-1]["month"] == ["02"]
    assert len(ds.data_vars) == 16 and provenance["download_bytes"] > 0
    assert np.allclose(derive_features(ds).net_heat_flux, 4)
    assert not list(tmp_path.glob("*.nc"))


def test_excluded_dates_split_downloads_and_purge_entire_windows():
    config = load_config("configs/chart_pilot.yaml")
    requested = np.concatenate([np.arange(np.datetime64(j.start), np.datetime64(j.end)+1)
                                for j in iter_jobs(config)])
    days = np.arange("2021-01-01", "2025-07-01", dtype="datetime64[D]")
    excluded = np.asarray(config["time"]["exclude_days"], dtype="datetime64[D]")
    np.testing.assert_array_equal(requested, np.setdiff1d(days, excluded))
    ds = ocean()
    ds = ds.sel(time=ds.time != np.datetime64("2021-11-22"))
    rows = ledger(ds, records(), 14, 7)
    assert rows[0]["reason"] == "missing_environmental_day"
    assert rows[-1]["reason"] is None
    assert ds.time.values[rows[-1]["start"]] == np.datetime64(rows[-1]["begin"])


def test_end_to_end_matrix(tmp_path, monkeypatch):
    monkeypatch.setattr(run_study, "open_cube", lambda root: ocean())
    (tmp_path/"manifest.json").write_text(json.dumps({"fingerprint": "fixture", "partitions": [],
                                                       "plan": {"source_versions": {}}}))
    output = tmp_path/"experiment"
    args = ["--root", str(tmp_path), "--output", str(output), *fixture_files(tmp_path),
            "--mode", "temporal", "--lookback", "3", "--lead", "7", "--hidden", "2", "--patch", "4",
            "--epochs", "1", "--explain", "--models", *run_study.BASE, *run_study.MATRIX]
    run_study.main(args)
    metrics = json.loads((output/"metrics.json").read_text())
    assert len(metrics) == 17 and all(v["survey"]["n"] == 10 for v in metrics.values())
    assert (output/"M1_reliability.svg").is_file()
    run = output/"rotation_0"/"M11_w0.1_seed42"
    assert (run/"best_bleaching.pt").exists() and (run/"best_sst.pt").exists()
    assert json.loads((run/"occlusion.json").read_text())
    result = json.loads((run/"test.json").read_text())
    assert result["residual_count"] > 0
    assert "ranked_probability_score/S1" in result["secondary"]
    with pytest.raises(FileExistsError):
        run_study.main(args)


def test_buffer_excludes_neighbour_and_training_statistics(cfg):
    from src.reef.cohort import buffered
    ds = ocean()
    mask = buffered(ds.model_domain.values, ds.lat.values, ds.lon.values, [{"i": 0, "j": 0}], 50)
    assert not mask[0, 0] and not mask[0, 1] and mask[3, 3]
    base = statistics(ds, [SST], mask, 20)
    ds[SST].values[:, 0, 1] = 1000
    assert statistics(ds, [SST], mask, 20) == base


def test_training_sweep_and_protocol_support(tmp_path, cfg):
    from src.reef.experiments import neural
    ds = derive_features(ocean())
    cfg.epochs, cfg.hidden, cfg.pretrain = 1, 2, 1
    cfg.forcing = "auxiliary"
    rows = ledger(ds, records(), 14, 7)
    _, folds, masks = partition(ds, rows, "temporal", 0)
    names = inputs(ds)
    stats = statistics(ds, names, masks["train"], 40)
    with pytest.raises(ValueError, match="additional protocol"):
        neural(ds, folds, masks, names, stats, cfg, "M11", .1, 42, tmp_path/"missing")
    folds["train"].append(dict(folds["train"][0], endpoint="percent", target=50.))
    folds["test"].append(dict(folds["test"][0], endpoint="severity", target=4., site="unseen"))
    _, pred, report, _ = neural(ds, folds, masks, names, stats, cfg, "M11", .2, 42, tmp_path/"trained")
    assert len(pred) == 10 and not report["secondary"]
    assert report["trained_endpoints"] == ["chart", "percent"]
    assert report["common_budget"]["count"] > 0


def test_all_rotations_pooled_once_and_empty_test_recorded(tmp_path, cfg, monkeypatch):
    from src.reef.study import spatial_group
    ds = ocean().assign_coords(lat=np.arange(-20., -16.), lon=np.arange(146., 150.))
    items = []
    for i, y in enumerate(ds.lat.values):
        for j, x in enumerate(ds.lon.values):
            for r in records():
                if r["day"].year == 2025 and spatial_group(y, x)[0] == 4:
                    continue
                items.append(dict(r, uid=f"{i}/{j}/{r['uid']}", lat=y, lon=x))
    monkeypatch.setattr(run_study, "observations", lambda *a: items)
    cfg.models = ["M0"]
    run_study.run(cfg, ds, tmp_path)
    rotations = json.loads((tmp_path/"rotations.json").read_text())
    assert 4 in rotations["no_test_surveys"]
    assert (tmp_path/"rotation_4"/"ledger.parquet").exists()
    result = json.loads((tmp_path/"metrics.json").read_text())
    assert result["M0"]["survey"]["n"] == sum(r["day"].year == 2025 for r in items)


def test_gap_aware_config_and_sensitivity(tmp_path, cfg, monkeypatch):
    cfg_file = load_config("configs/gbr_warning.yaml", common_window=True)
    assert len(cfg_file["time"]["exclude_days"]) == 6
    assert len(list(iter_jobs(cfg_file))) == 3264
    ds = ocean()
    monkeypatch.setattr(run_study, "observations", lambda *a: list(records()))
    cfg.models, cfg.weights, cfg.seeds = ["M9"], [.01, .1], [17, 42]
    cfg.rotations, cfg.mode, cfg.epochs, cfg.hidden = [0], "temporal", 1, 2
    run_study.run(cfg, ds, tmp_path)
    assert set(json.loads((tmp_path/"metrics.json").read_text())) == {"M9_w0.01", "M9_w0.1"}
    frame = pl.read_parquet(tmp_path/"rotation_0"/"M9_w0.01_predictions.parquet")
    assert {"seed_17", "seed_42", "seed_sd"} <= set(frame.columns)
