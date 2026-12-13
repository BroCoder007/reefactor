"""Issue-aligned examples. One forward pass per exposure, many sparse outcomes."""
from collections import defaultdict

import numpy as np
import torch

from .catalog import SOURCES

SST = "sea_surface_temperature"
DHW = "degree_heating_weeks"
WAVES = {f.name for f in SOURCES["waves"]["features"]}
AIR = {f.name for f in SOURCES["era5"]["features"]}
TRANSPORT = ["water_u", "water_v"]
HEAT = TRANSPORT + ["mixed_layer_depth", "net_heat_flux"]
EXCHANGE = ["significant_wave_height", "wave_energy_period", "ocean_temperature"]


def inputs(ds):
    names = sorted(k for k, v in ds.data_vars.items() if v.attrs.get("role") == "input"
                   and v.dims == ("time", "lat", "lon") and k != DHW)
    if SST not in names or DHW not in ds:
        raise ValueError("Expected admitted SST and reference DHW")
    return [SST] + [k for k in names if k != SST]


def exposures(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["exposure"]].append(row)
    return [groups[k] for k in sorted(groups)]


def statistics(ds, names, mask, end):
    """Compute stats without using validation dates or excluded geography."""
    if not mask.any() or end <= 0:
        raise ValueError("Empty training domain")
    frame = ds[names].isel(time=slice(0, end)).where(mask)
    mean, std = frame.mean().compute(), frame.std().compute()
    stats = {k: (float(mean[k]), max(float(std[k]), 1e-6)) for k in names}
    if not np.isfinite(list(stats.values())).all():
        raise ValueError("Non-finite training statistics")
    return stats


def tabular(ds, names, rows, history):
    """Last observed DHW and historical mean, spread and last value at the site."""
    output = []
    columns = [DHW] + list(names)
    cache = {}
    for r in rows:
        if r["exposure"] not in cache:
            start = r["start"]
            data = ds[columns].isel(time=slice(start, start+history), lat=r["i"], lon=r["j"])
            a = data.to_array().values.astype(float)
            if not np.isfinite(a).all():
                raise ValueError("Missing baseline input on fixed domain")
            cache[r["exposure"]] = np.r_[a[0, -1], a[1:, -1], a[1:].mean(1), a[1:].std(1)]
        output.append(cache[r["exposure"]])
    return np.array(output)


def archive_forcing(archive, row, names, target, lat, lon):
    """A forecast archive is indexed by actual publication and valid UTC day."""
    issue = np.datetime64(row["issue_utc"][:-1])
    if not archive.attrs.get("version") or not set(names) <= set(archive):
        raise ValueError("Missing forecast version or fields")
    times = archive.publication.values
    eligible = times[times <= issue]
    if not len(eligible):
        raise ValueError("No forecast published by issuance")
    fc = archive.sel(publication=eligible.max(), time=target, lat=lat, lon=lon)
    for name in names:
        expected = "W m-2" if name == "net_heat_flux" else next(
            f.units for s in SOURCES.values() for f in s["features"] if f.name == name)
        if fc[name].attrs.get("units") != expected:
            raise ValueError(f"Forecast units differ for {name}")
    return fc.transpose("time", "lat", "lon")


def autoregression(history, horizon):
    """Fit a stable AR(1) to each observed cell history, with mean reversion."""
    if len(history) < 3:
        raise ValueError("Auxiliary forcing requires at least three historical days")
    mean = history.mean(0)
    x = history[:-1]-mean
    beta = np.clip((x*(history[1:]-mean)).sum(0) / ((x*x).sum(0)+1e-9), 0, .999)
    return np.stack([mean + beta**i*(history[-1]-mean) for i in range(1, horizon+1)])


def window(ds, group, mask, names, stats, cfg, forcing_names=(), archive=None):
    r = group[0]
    h, horizon, width = cfg.lookback, cfg.lead+2, cfg.patch
    if width > min(mask.shape):
        raise ValueError("Patch exceeds grid")
    i, j = r["i"], r["j"]
    a, b = [min(max(0, index-width//2), size-width) for index, size in zip((i, j), mask.shape)]
    start = r["start"]
    crop = ds.isel(time=slice(start, start+h+horizon), lat=slice(a, a+width), lon=slice(b, b+width))
    allowed = mask[a:a+width, b:b+width]
    if not allowed[i-a, j-b]:
        raise ValueError("Exposure outside split geography")
    history = crop[list(dict.fromkeys([*names, *forcing_names]))].isel(time=slice(h)).load()
    x = []
    for k in names:
        m, s = stats[k]
        v = history[k].values
        if not np.isfinite(v[:, allowed]).all():
            raise ValueError(f"Missing historical {k} on common domain")
        x.extend([np.where(allowed, (v-m)/s, 0), np.broadcast_to(allowed, v.shape)])
    truth = crop[SST].isel(time=slice(h, None)).values
    last = history[SST].values[-1]
    m, s = stats[SST]
    if not np.isfinite(truth[:, allowed]).all():
        raise ValueError("Missing SST truth on common domain")
    batch = dict(x=torch.tensor(np.stack(x, 1)[None], dtype=torch.float32),
                 target=torch.tensor(np.where(allowed, (truth-m)/s, 0)[None], dtype=torch.float32),
                 target_valid=torch.tensor(np.broadcast_to(allowed, truth.shape)[None]),
                 last_sst=torch.tensor(np.where(allowed, last, np.nan)[None], dtype=torch.float32),
                 lat=crop.lat.values, lon=crop.lon.values, site=(i-a, j-b), rows=group)
    forcing = {}
    if forcing_names and cfg.forcing == "archive":
        fc = archive_forcing(archive, r, forcing_names, crop.time.values[h:], crop.lat.values, crop.lon.values)
        batch["publication"] = str(fc.publication.values)
    for k in forcing_names:
        if cfg.forcing == "oracle":
            data = crop[k].values[h:]
        elif cfg.forcing == "archive":
            data = fc[k].values
        elif cfg.forcing == "auxiliary":
            data = autoregression(history[k].values, horizon)
        else:
            data = np.broadcast_to(history[k].values[-1], truth.shape)
        if not np.isfinite(data[:, allowed]).all():
            raise ValueError(f"Missing forcing {k}")
        forcing[k] = torch.tensor(np.where(allowed, data, 0)[None], dtype=torch.float32)
    forcing["valid"] = batch["target_valid"]
    batch["forcing"] = forcing
    return batch
