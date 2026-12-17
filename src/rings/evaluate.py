"""Time-based split, per-account baseline vs graph-feature model, queue metrics, ring recall, leakage test."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score

from .features import ACCOUNT_FEATURES, GRAPH_FEATURES, graph_features
from .synth import generate

SPLIT = (40.0, 50.0)  # created < 40: train, 40-50: validation, >= 50: test
QUEUE_PER_DAY = 40
SURFACED = 0.7
PARAMS = dict(n_estimators=300, learning_rate=0.05, num_leaves=15, min_child_samples=30, subsample=0.8,
              subsample_freq=1, colsample_bytree=0.8, random_state=0, verbose=-1)


def queue_metrics(A, score, mask, rings):
    """Each day, analysts review the QUEUE_PER_DAY highest-scored new accounts (scored 1 day after sign-up)."""
    d = A.loc[mask, ["account", "created", "ring"]].assign(s=score[mask], day=lambda x: np.floor(x["created"] + 1).astype(int))
    q = d.sort_values("s", ascending=False).groupby("day").head(QUEUE_PER_DAY)
    prec = float((q["ring"] >= 0).mean())
    in_q = set(q["account"])
    rr = []
    for r, g in d[d["ring"] >= 0].groupby("ring"):
        frac = float(np.mean([a in in_q for a in g["account"]]))
        meta = rings.loc[rings["ring"] == r].iloc[0]
        rr.append({"ring": int(r), "members": int(len(g)), "surfaced": frac, "size": int(meta["size"]),
                   "density": float(meta["density"]), "noise": float(meta["noise"])})
    rr = pd.DataFrame(rr)
    rec = float((rr["surfaced"] >= SURFACED).mean()) if len(rr) else None
    by = {}
    for col, bins in (("size", [0, 10, 20, 41]), ("density", [0, 0.5, 0.7, 1.0]), ("noise", [0, 0.15, 0.3, 0.41])):
        cut = pd.cut(rr[col], bins)
        by[col] = {str(k): {"rings": int(len(g)), "ring_recall": float((g["surfaced"] >= SURFACED).mean())} for k, g in rr.groupby(cut, observed=True)}
    return {"precision_at_queue": prec, "queue_size": int(len(q)), "ring_recall@70": rec, "rings": int(len(rr)), "ring_recall_by": by}, q


def run(results: Path, log=print):
    from lightgbm import LGBMClassifier

    t0 = time.time()
    A, E, rings = generate()
    y = (A["ring"] >= 0).to_numpy().astype(int)
    c = A["created"].to_numpy()
    tr, va, te = c < SPLIT[0], (c >= SPLIT[0]) & (c < SPLIT[1]), c >= SPLIT[1]
    G = graph_features(A, E)
    G_leak = graph_features(A, E, ignore_time=True)
    log(f"features built in {time.time() - t0:.0f}s")
    Xa = A[ACCOUNT_FEATURES].to_numpy(np.float32)
    Xg = np.hstack([Xa, G.to_numpy()])
    Xl = np.hstack([Xa, G_leak.to_numpy()])
    res = {"data": {"accounts": int(len(A)), "edges": int(len(E)), "ring_accounts": int(y.sum()), "rings": int(len(rings)),
                    "split_days": SPLIT, "per_split": {k: {"accounts": int(m.sum()), "ring_accounts": int(y[m].sum())}
                                                        for k, m in (("train", tr), ("val", va), ("test", te))}},
           "models": {}}
    scores = {}
    for name, X in (("per_account_baseline", Xa), ("graph_features", Xg)):
        m = LGBMClassifier(**PARAMS).fit(X[tr], y[tr])
        p = m.predict_proba(X)[:, 1]
        scores[name] = p
        qm, q = queue_metrics(A, p, te, rings)
        res["models"][name] = {"val_pr_auc": float(average_precision_score(y[va], p[va])),
                               "test_pr_auc": float(average_precision_score(y[te], p[te])), **qm}
        if name == "graph_features":
            res["models"][name]["importance"] = dict(zip(ACCOUNT_FEATURES + GRAPH_FEATURES, map(int, m.feature_importances_)))
            model, queue = m, q
        log(f"{name}: {res['models'][name]['test_pr_auc']:.4f} PR-AUC, precision@queue {qm['precision_at_queue']:.3f}, ring recall {qm['ring_recall@70']:.3f}")
    # leakage test: train and test with future edges, then score the honest test features with that model
    ml = LGBMClassifier(**PARAMS).fit(Xl[tr], y[tr])
    res["leakage_test"] = {"leaky_features_test_pr_auc": float(average_precision_score(y[te], ml.predict_proba(Xl[te])[:, 1])),
                           "time_aware_test_pr_auc": res["models"]["graph_features"]["test_pr_auc"],
                           "leaky_model_on_time_aware_features": float(average_precision_score(y[te], ml.predict_proba(Xg[te])[:, 1]))}
    res["leakage_test"]["inflation_points"] = res["leakage_test"]["leaky_features_test_pr_auc"] - res["leakage_test"]["time_aware_test_pr_auc"]
    # review queue for one sample day
    day = int(queue["day"].median())
    sample = queue[queue["day"] == day].head(15)
    gi = pd.DataFrame(Xg, columns=ACCOUNT_FEATURES + GRAPH_FEATURES)
    res["sample_queue"] = {"day": day, "rows": [{"account": int(r.account), "score": float(r.s), "ring_member": bool(r.ring >= 0),
                                                  "shared_device": int(gi.loc[r.account, "shared_device"]), "shared_card": int(gi.loc[r.account, "shared_card"]),
                                                  "neighbors": int(gi.loc[r.account, "neighbors"]), "burst_neighbors": int(gi.loc[r.account, "burst_neighbors"])}
                                                 for r in sample.itertuples()]}
    res["runtime_sec"] = round(time.time() - t0, 1)
    results.mkdir(parents=True, exist_ok=True)
    (results / "results.json").write_text(json.dumps(res, indent=1, default=float))
    log(json.dumps(res["leakage_test"], indent=1))
    return res, model, Xg[te]
