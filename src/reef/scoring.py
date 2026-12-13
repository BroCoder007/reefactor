"""Metrics on matched survey IDs. Years are explicit proxies for events."""
import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_curve, auc
from sklearn.linear_model import LogisticRegression


def calibrate(validation_y, validation_p, test_p):
    """Validation-only sigmoid calibration, with an explicit small-sample fallback."""
    y = np.asarray(validation_y)
    if min(sum(y == 0), sum(y == 1)) < 5:
        return np.asarray(test_p), {"method": "identity_insufficient_validation_support"}

    def logits(p):
        p = np.clip(p, 1e-6, 1-1e-6)
        return np.log(p/(1-p)).reshape(-1, 1)

    model = LogisticRegression().fit(logits(validation_p), y)
    return model.predict_proba(logits(test_p))[:, 1], {
        "method": "validation_platt", "slope": float(model.coef_[0, 0]),
        "intercept": float(model.intercept_[0])}


def scores(y, p):
    y, p = np.asarray(y), np.asarray(p)
    if not len(y) or not np.isin(y, [0, 1]).all() or not ((p >= 0) & (p <= 1)).all():
        raise ValueError("Expected binary outcomes and finite probabilities")
    positives, alerts = y.sum(), (p >= .5).sum()
    tp = y[p >= .5].sum()
    pr = ap = None
    if 0 < positives < len(y):
        precision, recall, _ = precision_recall_curve(y, p)
        pr = float(auc(recall, precision))
        ap = float(average_precision_score(y, p))
    return dict(n=len(y), positives=int(positives), prevalence=float(y.mean()),
                brier=float(np.mean((p-y)**2)), pr_auc=pr, average_precision=ap,
                precision=float(tp/alerts) if alerts else None,
                recall=float(tp/positives) if positives else None)


def macro(values, blocks):
    blocks = np.asarray(blocks)
    return float(np.mean([np.mean(np.asarray(values)[blocks == b]) for b in np.unique(blocks)]))


def evaluate(rows, probabilities):
    y = np.array([r["target"] for r in rows])
    p = np.asarray(probabilities)
    block = np.array([r["block"] for r in rows])
    year = np.array([r["day"].year for r in rows])
    bins = np.minimum((p*10).astype(int), 9)
    result = {"survey": scores(y, p), "block_brier": macro((p-y)**2, block),
              "n_blocks": len(set(block)), "n_years": len(set(year)),
              "calibration": [dict(bin=int(i), n=int(sum(bins == i)),
                                  predicted=float(p[bins == i].mean()), observed=float(y[bins == i].mean()))
                              for i in np.unique(bins)]}
    for label, group in (("blocks", block), ("years", year)):
        result[label] = {str(k): scores(y[group == k], p[group == k]) for k in np.unique(group)}
    result["worst_errors"] = [{"uid": rows[i]["uid"], "block": rows[i]["block"],
                               "year": int(year[i]), "observed": int(y[i]), "p": float(p[i])}
                              for i in np.argsort(-np.abs(y-p))[:10]]
    return result


def paired(rows, candidate, reference, seed, draws=1000):
    """Resample intact clusters, preserving paired differences and equal block weights."""
    y = np.array([r["target"] for r in rows])
    b = np.array([r["block"] for r in rows])
    year = np.array([r["day"].year for r in rows])
    delta = (np.asarray(candidate)-y)**2 - (np.asarray(reference)-y)**2
    rng = np.random.default_rng(seed)
    result = dict(block_delta=macro(delta, b), survey_delta=float(delta.mean()))
    for name, group in (("block", b), ("event_year", year)):
        ids = np.unique(group)
        result[name+"_interval"] = None
        if len(ids) > 1:
            if name == "block":
                means = [delta[group == k].mean() for k in ids]
                samples = rng.choice(means, (draws, len(ids))).mean(axis=1)
            else:
                samples = []
                for sample in rng.choice(ids, (draws, len(ids))):
                    indices = np.concatenate([np.flatnonzero(year == k) for k in sample])
                    samples.append(macro(delta[indices], b[indices]))
            result[name+"_interval"] = np.quantile(samples, [.025, .975]).tolist()
    result["drop_block"] = {k: macro(delta[b != k], b[b != k]) for k in np.unique(b) if (b != k).any()}
    return result
