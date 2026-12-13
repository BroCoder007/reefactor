"""Controlled neural comparisons for the CoralWatch study."""
from collections import defaultdict
import json

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .evaluation import ForecastErrors
from .learning import MultivariateSSTForecaster, parameter_count
from .physics import ForcedSurfaceBudget
from .scoring import macro
from .windows import AIR, WAVES, SST, HEAT, TRANSPORT, EXCHANGE, exposures, window

# Keep architecture and input tensor width fixed. Ablations zero data and availability.
MATRIX = {
    "M4": ("sst", "none"), "M5": ("ocean", "none"), "M6": ("waves", "none"),
    "M7": ("all", "none"), "M8": ("all", "smooth"), "M9": ("all", "transport"),
    "M10": ("all", "heat"), "M11": ("all", "heat"),
    "A": ("no_waves", "heat"), "B": ("all", "heat"),
    "C": ("no_waves", "exchange"), "D": ("all", "exchange"),
}


def design(code, names, ds):
    family, penalty = MATRIX[code]
    active = [k for k in names if (
        family == "all" or (family == "sst" and k == SST)
        or (family == "ocean" and k not in AIR | WAVES)
        or (family == "waves" and k not in AIR)
        or (family == "no_waves" and k not in WAVES))]
    required = {"none": [], "smooth": [], "transport": TRANSPORT,
                "heat": HEAT, "exchange": HEAT + EXCHANGE}[penalty]
    missing = set(required) - set(ds)
    if missing:
        raise ValueError(f"{code} requires {sorted(missing)}")
    if code in ("M6", "A", "B", "C", "D") and not WAVES.intersection(names):
        raise ValueError("Wave ablation requires wave data")
    if code in ("M5", "M6") and not set(TRANSPORT) <= set(names):
        raise ValueError("Ocean ablation requires currents")
    return active, penalty, required


class WarningModel(nn.Module):
    def __init__(self, features, hidden, horizon, dropout):
        super().__init__()
        self.backbone = MultivariateSSTForecaster(features, hidden, horizon, sst_channel=0)
        self.dropout = nn.Dropout2d(dropout)
        self.chart = nn.Conv2d(hidden, 1, 1)
        self.percent = nn.Conv2d(hidden, 1, 1)
        self.ordinal = nn.Conv2d(hidden, 4, 1)

    def forward(self, x, site):
        sst, state = self.backbone(x, return_state=True)
        state = self.dropout(state)
        i, j = site
        return dict(sst=sst, chart=self.chart(state)[0, 0, i, j],
                    percent=self.percent(state)[0, 0, i, j].sigmoid()*100,
                    severity=self.ordinal(state)[0, :, i, j].softmax(0))


def biological_loss(out, rows, multitask):
    losses = {}
    for key in (("chart", "percent", "severity") if multitask else ("chart",)):
        values = [r["target"] for r in rows if r["endpoint"] == key]
        if not values:
            continue
        y = out[key].new_tensor(values)
        if key == "chart":
            losses[key] = F.binary_cross_entropy_with_logits(out[key].expand_as(y), y)
        elif key == "percent":
            losses[key] = ((out[key]-y)/100).square().mean()
        else:
            truth = (y[:, None] <= y.new_tensor([1, 2, 3])).float()
            losses[key] = (out[key].cumsum(0)[:3]-truth).square().mean()
    return losses


def constraints(out, batch, stats, budget, kind, exchange):
    """Return dimensionless squared loss, physical sum of squares and support."""
    m, s = stats[SST]
    state = torch.cat([batch["last_sst"][:, None], out["sst"]*s+m], dim=1)
    if kind == "smooth":
        residual = torch.diff(state, dim=1)/86400
        mask = batch["target_valid"]
    else:
        residual, mask = budget.residual(state, batch["forcing"], batch["lat"], batch["lon"],
            kind="heat" if kind == "exchange" else kind,
            wave_exchange=exchange if kind == "exchange" else 0.)
    values = residual[mask]
    if not values.numel():
        return out["sst"].new_zeros(()), 0., 0
    return (values/1e-5).square().mean(), float(values.detach().square().sum()), values.numel()


def feature_groups(names):
    return {"sst": [SST], "waves": sorted(WAVES.intersection(names)),
            "air": sorted(AIR.intersection(names)),
            "other_ocean": sorted(set(names)-AIR-WAVES-{SST})}


def ablate(x, names, remove):
    result = x.clone()
    for index, name in enumerate(names):
        if name in remove:
            result[:, :, 2*index:2*index+2] = 0
    return result


def explain(model, batch, names, active):
    """Change in probability after removing groups or recent history."""
    x, site = batch["x"], batch["site"]
    base = model(x, site)["chart"].sigmoid()
    shifts = {}
    for key, group in feature_groups(active).items():
        if group:
            p = model(ablate(x, names, group), site)["chart"].sigmoid()
            shifts[key] = float(base-p)
    recent = x.clone()
    recent[:, -min(3, x.shape[1]):] = 0
    shifts["last_three_days"] = float(base-model(recent, site)["chart"].sigmoid())
    return shifts


def neural(ds, folds, masks, names, stats, cfg, code, weight, seed, path, archive=None):
    active, penalty, required = design(code, names, ds)
    multi = code == "M11"
    torch.manual_seed(seed)
    model = WarningModel(len(names), cfg.hidden, cfg.lead+2, cfg.dropout)
    budget = ForcedSurfaceBudget(diffusivity=cfg.diffusivity)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr)
    rng = np.random.default_rng(seed)
    # All variants see identical SST examples, even when the additional
    # biological protocols have no chart flag at that exposure.
    groups = {split: exposures(rows) for split, rows in folds.items()}
    trained = {r["endpoint"] for r in folds["train"]} if multi else {"chart"}
    if multi and trained == {"chart"}:
        raise ValueError("M11 needs training observations from an additional protocol")
    best, history = {}, []
    path.mkdir()
    settings = dict(code=code, seed=seed, weight=weight, penalty=penalty, active=active,
                    features=names, stats=stats, parameters=parameter_count(model),
                    hidden=cfg.hidden, horizon=cfg.lead+2, dropout=cfg.dropout,
                    trained_endpoints=sorted(trained))

    def epoch(split, pretrain=False, interpret=False):
        training = split == "train"
        model.train(training)
        metrics = ForecastErrors(cfg.lead+2)
        preds, explanations, secondary = {}, {}, defaultdict(list)
        total, squares, n = 0., 0., 0
        audit_kind = "heat" if set(HEAT) <= set(ds) else "transport" if set(TRANSPORT) <= set(ds) else None
        audit_ss, audit_count = 0., 0
        needed = list(required)
        if not training and audit_kind:
            needed = list(dict.fromkeys(needed + (HEAT if audit_kind == "heat" else TRANSPORT)))
        batches = groups[split]
        if pretrain:
            # Non-overlapping environmental windows within the train period
            # and permitted geography. Never use a held-out survey as an anchor.
            width = cfg.lookback + cfg.lead + 2
            end = max(r["start"] for r in folds["train"]) + width
            cells = np.argwhere(masks["train"])
            batches = []
            for start in range(0, end-width+1, width):
                if ds.time.values[start+width-1]-ds.time.values[start] != np.timedelta64(width-1, "D"):
                    continue
                i, j = cells[rng.integers(len(cells))]
                batches.append([dict(start=start, i=int(i), j=int(j))])
            if not batches:
                raise ValueError("No contiguous environmental pretraining windows")
        order = rng.permutation(len(batches)) if training else range(len(batches))
        for idx in order:
            group = batches[idx]
            batch = window(ds, group, masks[split], names, stats, cfg,
                           [] if pretrain else needed, archive)
            batch["x"] = ablate(batch["x"], names, set(names)-set(active))
            out = model(batch["x"], batch["site"])
            valid = batch["target_valid"]
            loss = (out["sst"][valid]-batch["target"][valid]).square().mean()
            if not pretrain:
                parts = biological_loss(out, group, multi)
                loss = loss + sum(parts.values())
            if not pretrain and penalty != "none":
                physics, ss, count = constraints(out, batch, stats, budget, penalty, cfg.exchange)
                loss = loss + weight*physics
                squares, n = squares+ss, n+count
            if not torch.isfinite(loss):
                raise ValueError("Non-finite training or evaluation loss")
            total += float(loss.detach())
            if training:
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
                optimizer.step()
                continue
            metrics.update(out["sst"], batch, *stats[SST])
            if audit_kind and cfg.patch >= 3:
                _, ss, count = constraints(out, batch, stats, budget, audit_kind, 0.)
                audit_ss += ss
                audit_count += count
            p = float(out["chart"].sigmoid())
            for r in group:
                if r["endpoint"] == "chart":
                    preds[r["uid"]] = p
                elif r["endpoint"] not in trained:
                    continue
                elif r["endpoint"] == "percent":
                    secondary["mae_percentage_points"].append(abs(float(out["percent"])-r["target"]))
                else:
                    secondary["ranked_probability_score/"+r["site"]].append(
                        float(biological_loss(out, [r], True)["severity"]))
            if interpret:
                explanations[group[0]["exposure"]] = explain(model, batch, names, active)
        if training and not pretrain and penalty != "none" and not n:
            raise ValueError("No eligible training stencils for the selected physics")
        report = {"loss": total/len(batches), "residual_count": n,
                  "residual_rms_K_s": (squares/n)**.5 if n else None}
        if not training:
            report.update({k.removeprefix("val_"): v for k, v in metrics.summary().items()})
            report["trained_endpoints"] = sorted(trained)
            report["common_budget"] = dict(kind=audit_kind, count=audit_count,
                                           rms_K_s=(audit_ss/audit_count)**.5 if audit_count else None)
            report["secondary"] = {k: float(np.mean(v)) for k, v in secondary.items()}
            report["sst_exposures"] = len(batches)
        return report, preds, explanations

    for _ in range(cfg.pretrain):
        epoch("train", pretrain=True)
    for index in range(cfg.epochs):
        training, _, _ = epoch("train")
        with torch.no_grad():
            val, pred, _ = epoch("validation")
        charts = [r for r in folds["validation"] if r["endpoint"] == "chart"]
        brier = macro([(pred[r["uid"]]-r["target"])**2 for r in charts], [r["block"] for r in charts])
        history.append(dict(epoch=index+1, train=training, validation=val, block_brier=brier))
        checkpoint = dict(**settings, epoch=index+1, model=model.state_dict(), optimizer=optimizer.state_dict())
        torch.save(checkpoint, path/"latest.pt")
        for key, score in (("sst", val["rmse_celsius"]), ("bleaching", brier)):
            if score < best.get(key, np.inf):
                torch.save(checkpoint, path/f"best_{key}.pt")
                best[key] = score
    (path/"history.json").write_text(json.dumps(history, indent=2, allow_nan=False))
    model.load_state_dict(torch.load(path/"best_bleaching.pt", weights_only=True)["model"])
    with torch.no_grad():
        _, validation, _ = epoch("validation")
        test, predictions, attribution = epoch("test", interpret=cfg.explain)
    return validation, predictions, test, attribution
