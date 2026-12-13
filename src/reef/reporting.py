"""Small reproducibility outputs. No browser, plotting service or GUI needed."""
from collections import Counter
import json
from pathlib import Path
import subprocess
from xml.sax.saxutils import escape

import numpy as np
import polars as pl

from .pipeline import file_hash, verify_partition


def save(path, value):
    path.write_text(json.dumps(value, indent=2, default=str, allow_nan=False), encoding="utf-8")


def provenance(cfg, ds, path):
    root = Path(cfg.root)
    manifest = json.loads((root/"manifest.json").read_text())
    code = Path(__file__).resolve().parents[2]
    try:
        revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=code,
                                           stderr=subprocess.DEVNULL, text=True).strip()
    except (OSError, subprocess.CalledProcessError):
        revision = None
    files = [*code.glob("src/reef/*.py"), code/"src/models.py", code/"run_study.py",
             code/"requirements-research.lock"]
    args = vars(cfg)
    markers = {}
    for part in manifest["partitions"]:
        verify_partition(root/part, manifest["fingerprint"])
        markers[part] = file_hash(root/part/"_SUCCESS.json")
    save(path/"protocol.json", dict(arguments=args, git=revision,
         partition_marker_sha256=markers,
         excluded_utc_days=manifest["plan"].get("excluded_utc_days", []),
         fixed_domain_cells=int(ds.model_domain.values.sum()),
         code_sha256={p.relative_to(code).as_posix(): file_hash(p) for p in sorted(files)},
         inputs_sha256={k: file_hash(Path(args[k])) for k in ["chart", "severity", "percent", "archive"] if args[k]},
         manifest_sha256=file_hash(root/"manifest.json"), fingerprint=manifest["fingerprint"],
         source_versions=manifest["plan"]["source_versions"],
         classification="retrospective_upper_bound" if cfg.forcing == "oracle" else "retrospective",
         observation_dates=[str(d)[:10] for d in ds.time.values],
         features={k: dict(source=v.attrs.get("source"), units=v.attrs.get("units"),
                           publication_utc=None) for k, v in ds.data_vars.items() if "role" in v.attrs},
         publication_note="Reanalysis publication times unknown. No operational claim."))
    np.savez_compressed(path/"domain.npz", domain=ds.model_domain.values, lat=ds.lat.values, lon=ds.lon.values)


def support(path, assigned, folds, masks, ds):
    # A union of schemas keeps secondary protocols and exclusions in the ledger.
    pl.from_dicts(assigned, infer_schema_length=None).write_parquet(path/"ledger.parquet")
    np.savez_compressed(path/"geography.npz", **masks)
    flow = {"excluded": dict(Counter(r["reason"] for r in assigned if r["reason"]))}
    for split, rows in folds.items():
        chart = [r for r in rows if r["endpoint"] == "chart"]
        flow[split] = dict(endpoints=dict(Counter(r["endpoint"] for r in rows)),
                           endpoint_exposures={k: len({r["exposure"] for r in rows if r["endpoint"] == k})
                                               for k in ("chart", "percent", "severity")},
                           chart_cells=len({(r["i"], r["j"]) for r in chart}),
                           blocks=len({r["block"] for r in chart}),
                           exposures=len({r["exposure"] for r in chart}),
                           years=dict(Counter(r["day"].year for r in chart)),
                           domain_cells=int(masks[split].sum()))
    save(path/"support.json", flow)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 568" font-family="Arial,sans-serif" fill="#123443">',
           '<title>CoralWatch survey support on the fixed grid</title>',
           '<rect width="1140" height="568" fill="#fff"/>',
           '<text x="30" y="40" font-size="25" font-weight="bold">Great Barrier Reef · CoralWatch survey coverage</text>',
           '<text x="30" y="68" font-size="15">Grey cells have common environmental coverage. Coloured circles mark surveyed cells.</text>']
    lat, lon = ds.lat.values, ds.lon.values
    dy = min(300/len(lat), 275/len(lon))
    dx = dy*np.cos(np.deg2rad(lat.mean()))
    for k, (name, color) in enumerate(zip(folds, ("#007665", "#a95405", "#653da8"))):
        left = 380*k+82
        top = 168
        summary = flow[name]
        counts_label = " · ".join(f"{n} {unit}" + ("" if n == 1 else "s") for n, unit in (
            (summary["endpoints"].get("chart", 0), "survey"),
            (summary["exposures"], "cell-day"), (summary["blocks"], "block")))
        svg.extend([f'<text x="{left}" y="117" font-size="20" font-weight="bold" fill="{color}">{name.title()}</text>',
                    f'<text x="{left}" y="142" font-size="14">{counts_label}</text>'])
        for i, j in np.argwhere(ds.model_domain.values):
            svg.append(f'<rect x="{left+j*dx:.2f}" y="{top+(len(lat)-1-i)*dy:.2f}" width="{dx:.2f}" '
                       f'height="{dy:.2f}" fill="#dfe9ed" stroke="#fff" stroke-width=".7"/>')
        counts = Counter((r["i"], r["j"]) for r in folds[name] if r["endpoint"] == "chart")
        for (i, j), n in counts.items():
            x, y = left+(j+.5)*dx, top+(len(lat)-i-.5)*dy
            radius = min(22, .41*dx)
            svg.append(f'<circle cx="{x}" cy="{y}" r="{radius}" fill="{color}"><title>{name} · {lat[i]}°, {lon[j]}° · {n} surveys</title></circle>')
            if radius >= 18:
                svg.append(f'<text x="{x}" y="{y+5}" text-anchor="middle" font-size="14" fill="white">{n}</text>')
        for i in (0, len(lat)-1):
            y = top+(len(lat)-i-.5)*dy
            svg.append(f'<text x="{left-8}" y="{y+4}" font-size="12" text-anchor="end">{abs(lat[i]):.3f}°S</text>')
        for j in (0, len(lon)-1):
            x = left+(j+.5)*dx
            svg.append(f'<text x="{x}" y="{top+dy*len(lat)+22}" font-size="12" text-anchor="middle">{lon[j]:.3f}°E</text>')
    svg.append('<text x="30" y="542" font-size="14">Coordinates refer to cell centres. Each cell-day can contain multiple surveys.</text>')
    (path/"support.svg").write_text("".join(svg)+"</svg>", encoding="utf-8")


def tables(path, reports):
    lines = ["# Retrospective CoralWatch comparison", "",
             "Lower Brier scores indicate smaller probability errors. PR-AUC uses trapezoids. "
             "Average precision (AP) avoids interpolation across ties. Both are undefined with one class.",
             "", "| Model | Surveys | Flags | Survey Brier | Block Brier | PR-AUC | AP | Precision | Recall |",
             "|---|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for key, item in reports.items():
        s = item["survey"]
        cells = [key, s["n"], s["positives"], s["brier"], item["block_brier"], s["pr_auc"],
                 s["average_precision"], s["precision"], s["recall"]]
        lines.append("| " + " | ".join(f"{c:.4f}" if isinstance(c, float) else str(c) if c is not None else "—" for c in cells)+" |")
        svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 360 360" font-family="sans-serif">',
               '<rect width="360" height="360" fill="white"/>',
               f'<text x="46" y="24">{escape(key)} · reliability</text>',
               '<path d="M46 40 V300 H306" fill="none" stroke="black"/>',
               '<path d="M46 300 L306 40" stroke="#999" stroke-dasharray="5 4"/>',
               '<text x="40" y="318">0</text><text x="300" y="318">1</text><text x="28" y="48">1</text>',
               '<text x="98" y="340">Predicted probability</text>',
               '<text transform="translate(20 250) rotate(-90)">Observed frequency</text>']
        for point in item["calibration"]:
            x, y = 46+260*point["predicted"], 300-260*point["observed"]
            svg.append(f'<circle cx="{x}" cy="{y}" r="5" fill="#006e78"><title>n={point["n"]}</title></circle>')
        (path/f"{key}_reliability.svg").write_text("".join(svg)+"</svg>", encoding="utf-8")
    (path/"comparison.md").write_text("\n".join(lines)+"\n", encoding="utf-8")
    save(path/"metrics.json", reports)
