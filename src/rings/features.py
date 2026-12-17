"""Per-account and time-aware graph features. Each account is scored at its prediction time
(sign-up + 1 day); only edges with time <= prediction time enter its graph features."""
from __future__ import annotations

import numpy as np
import pandas as pd

ACCOUNT_FEATURES = ["email_age_days", "profile_fields", "first_order_value", "signup_hour"]
GRAPH_FEATURES = ["n_attr", "shared_device", "shared_card", "shared_ip", "neighbors", "neighbors_young",
                  "max_attr_degree", "neighbor_mean_email_age", "neighbor_mean_profile", "two_hop", "burst_neighbors"]
HOLD = 1.0


def graph_features(A: pd.DataFrame, E: pd.DataFrame, pred_time: np.ndarray | None = None, ignore_time: bool = False):
    """ignore_time=True builds the leaky version (all edges, including the future) for the leakage test."""
    if pred_time is None:
        pred_time = A["created"].to_numpy() + HOLD
    created = A["created"].to_numpy()
    email = A["email_age_days"].to_numpy()
    prof = A["profile_fields"].to_numpy()
    E = E.sort_values("time")
    by_value = {v: (g["account"].to_numpy(), g["time"].to_numpy(), g["kind"].iloc[0]) for v, g in E.groupby("value")}
    by_acc = {a: g for a, g in E.groupby("account")}
    out = np.zeros((len(A), len(GRAPH_FEATURES)), dtype=np.float32)
    for a in range(len(A)):
        T = np.inf if ignore_time else pred_time[a]
        ga = by_acc[a]
        vals = ga.loc[ga["time"] <= T, "value"].unique()
        neigh = set()
        shared = {"device": 0, "card": 0, "ip": 0}
        max_deg = 0
        for v in vals:
            accs, times, kind = by_value[v]
            others = accs[(times <= T) & (accs != a)]
            # a neighbour must itself exist by T
            others = others[created[others] <= T]
            if len(others):
                shared[kind] += 1
                neigh.update(others.tolist())
            max_deg = max(max_deg, len(np.unique(others)))
        nb = np.array(sorted(neigh), dtype=np.int64)
        two = set()
        for n in nb[:50]:
            gn = by_acc[n]
            for v in gn.loc[gn["time"] <= T, "value"].unique():
                accs, times, _ = by_value[v]
                two.update(accs[(times <= T) & (created[accs] <= T)].tolist())
        two -= set(nb.tolist()) | {a}
        out[a] = [len(vals), shared["device"], shared["card"], shared["ip"], len(nb),
                  float((email[nb] < 200).sum()) if len(nb) else 0.0, max_deg,
                  float(email[nb].mean()) if len(nb) else -1.0, float(prof[nb].mean()) if len(nb) else -1.0,
                  len(two), float((np.abs(created[nb] - created[a]) < 2).sum()) if len(nb) else 0.0]
    return pd.DataFrame(out, columns=GRAPH_FEATURES)
