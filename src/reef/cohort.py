"""A survey ledger and outcome-blind spatial and temporal partitions."""
from collections import Counter
from datetime import date, timedelta

import numpy as np
import polars as pl
from scipy.spatial import cKDTree

from .study import chart_surveys, spatial_group

START_VAL = date(2022, 1, 1)
START_TEST = date(2025, 1, 1)
END = date(2026, 8, 31)


def observations(chart, percent=None, severity=None):
    # Preserve surveys with no hard corals as explicit exclusions too.
    ids = pl.scan_parquet(chart).select("survey_id").unique().collect()
    frame = ids.join(chart_surveys(chart), on="survey_id", how="left", nulls_equal=True)
    for rec in frame.sort("survey_id").iter_rows(named=True):
        reason = None
        if not rec["survey_id"] or not rec["qc"]:
            reason = "invalid_chart_or_id"
        elif rec["hard_corals"] < 15:
            reason = "insufficient_hard_corals"
        yield dict(endpoint="chart", uid=f"chart/{rec['survey_id']}", day=rec["local_survey_date"],
                   lat=rec["lat"], lon=rec["lon"], target=float(bool(rec["chart_flag"])) if not reason else None,
                   denominator=rec["hard_corals"], pale=rec["pale_corals"], reason=reason)
    for path, endpoint, flag, field, site in (
        (percent, "percent", "target_valid", "bleaching_percent", "Site_ID"),
        (severity, "severity", "severity_eligible", "Bleaching", "Site"),
    ):
        if not path:
            continue
        for rec in pl.read_parquet(path).sort("source_row").iter_rows(named=True):
            y = rec[field]
            valid = rec[flag] and y is not None and (
                y in (1, 2, 3, 4) if endpoint == "severity" else 0 <= y <= 100)
            yield dict(endpoint=endpoint, uid=f"{endpoint}/{rec['source_row']}", site=str(rec[site]),
                       day=rec["survey_date"], lat=rec["lat"], lon=rec["lon"],
                       target=float(y) if valid else None, reason=None if valid else "ineligible_outcome")


def ledger(ds, records, lookback, lead):
    if min(lookback, lead) < 1 or "available_not_before" in ds.coords:
        raise ValueError("Positive daily lookback and lead required")
    dates = ds.time.values.astype("datetime64[ns]")
    if (np.any(np.diff(dates) <= np.timedelta64(0, "D")) or
            not np.array_equal(dates, dates.astype("datetime64[D]"))):
        raise ValueError("Expected increasing UTC days")
    first, last = [date.fromisoformat(str(d.astype("datetime64[D]"))) for d in dates[[0, -1]]]
    domain = ds.model_domain.values
    axes = [ds.lat.values, ds.lon.values]
    for a in axes:
        if len(a) < 2 or a[1] <= a[0] or not np.allclose(np.diff(a), a[1]-a[0]):
            raise ValueError("Expected increasing regular grid")
    rows, seen = [], set()
    for rec in records:
        row = dict(rec)
        rows.append(row)
        if row["uid"] in seen:
            raise ValueError("Duplicate observation identifier")
        seen.add(row["uid"])
        if row["reason"]:
            continue
        d = row["day"]
        if d is None or any(row[k] is None or not np.isfinite(row[k]) for k in ("lat", "lon")):
            row["reason"] = "missing_date_or_location"
            continue
        # Midnight AEST minus lead is 14 UTC on the previous calendar day.
        issue = d - timedelta(days=lead+1)
        begin = issue - timedelta(days=lookback)
        start = int(np.searchsorted(dates, np.datetime64(begin)))
        row.update(issue_utc=f"{issue}T14:00:00Z", last_input=issue-timedelta(days=1),
                   begin=begin, start=start, lead=lead)
        if begin < first or d > min(last, END):
            row["reason"] = "calendar"
            continue
        stop = start+lookback+lead+1
        if stop >= len(dates) or dates[stop] != np.datetime64(d):
            row["reason"] = "missing_environmental_day"
            continue
        i, j = [int(np.floor((x-a[0])/(a[1]-a[0]) + .5))
                for a, x in zip(axes, (row["lat"], row["lon"]))]
        if not (0 <= i < len(axes[0]) and 0 <= j < len(axes[1])):
            row["reason"] = "outside_grid"
            continue
        y, x = float(axes[0][i]), float(axes[1][j])
        bucket, block = spatial_group(y, x)
        row.update(i=i, j=j, cell_lat=y, cell_lon=x, block=block, bucket=bucket,
                   exposure=f"{d}/{i}/{j}")
        if not domain[i, j]:
            row["reason"] = "outside_common_domain"
    return rows


def balanced_blocks(rows):
    """Greedy whole-block packing using survey counts only, never outcomes."""
    counts = Counter(r["block"] for r in rows if not r["reason"] and r["endpoint"] == "chart")
    loads, mapping = [0]*5, {}
    for block in sorted(counts, key=lambda b: (-counts[b], b)):
        k = int(np.argmin(loads))
        mapping[block] = k
        loads[k] += counts[block]
    return mapping


def buffered(domain, lat, lon, reserved, km):
    if not reserved:
        return domain.copy()
    y, x = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    xyz = np.stack([np.cos(y)*np.cos(x), np.cos(y)*np.sin(x), np.sin(y)], axis=-1)
    points = np.array([xyz[r["i"], r["j"]] for r in reserved])
    distance = cKDTree(points).query(xyz)[0]
    return domain & (distance >= 2*np.sin(km/12742))


def partition(ds, rows, mode, rotation, buffer_km=50, balanced=False):
    if mode not in ("temporal", "spatial", "spatiotemporal") or rotation not in range(5) or buffer_km < 0:
        raise ValueError("Invalid study split")
    mapping = balanced_blocks(rows) if balanced else {}
    labels = ["train", "validation", "test"]
    y, x = ds.lat.values, ds.lon.values
    domain = ds.model_domain.values
    groups = np.zeros(domain.shape, dtype=int)
    if mode != "temporal":
        for i, j in np.argwhere(domain):
            bucket, block = spatial_group(y[i], x[j])
            k = mapping.get(block, bucket)
            groups[i, j] = 2 if k == rotation else int(k == (rotation+1) % 5)
    folds = {k: [] for k in labels}
    assigned = [dict(r, split=None) for r in rows]
    for r in assigned:
        if r["reason"]:
            continue
        r["bucket"] = mapping.get(r["block"], r["bucket"])
        group = groups[r["i"], r["j"]]
        era = int(r["day"] >= START_VAL) + int(r["day"] >= START_TEST)
        if mode != "spatial" and era and r["begin"] < (START_TEST if era == 2 else START_VAL):
            r["reason"] = "overlapping_history"
        elif mode == "spatiotemporal" and group != era:
            r["reason"] = "other_rotation"
        else:
            r["split"] = labels[era if mode == "temporal" else group]
            folds[r["split"]].append(r)
    masks, reserved = {}, []
    for k in (2, 1, 0):
        name = labels[k]
        mask = domain if mode == "temporal" else buffered(domain & (groups == k), y, x, reserved, buffer_km)
        masks[name] = mask
        for r in folds[name]:
            if not mask[r["i"], r["j"]]:
                r.update(split=None, reason="geographic_buffer")
            else:
                reserved.append(r)
        folds[name] = [r for r in folds[name] if r["split"]]
    return assigned, folds, masks
