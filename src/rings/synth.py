"""Synthetic account sign-ups with planted fraud rings and timestamped shared-attribute edges.

Normal users: mostly their own device and card; IPs are shared in small households and a few busy public
networks. Rings: groups of 4-40 accounts created in bursts that reuse a small pool of devices, cards and IPs.
Three generator knobs vary per ring: size, density (how much of the pool each member reuses) and noise
(share of members that use fresh, unshared attributes). Per-account signals are only weakly different for ring
members, so a per-account model has little to go on.
Each account links to attributes at its sign-up time and sometimes later (logins), so edges have timestamps.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

DAYS = 60


def generate(n_normal: int = 20000, n_rings: int = 160, seed: int = 3):
    rnd = np.random.default_rng(seed)
    acc, edges = [], []
    nxt = {"device": 0, "card": 0, "ip": 0}

    def new(kind):
        nxt[kind] += 1
        return f"{kind[0]}{nxt[kind]}"

    households = [new("ip") for _ in range(n_normal // 3)]
    public = [new("ip") for _ in range(40)]
    aid = 0
    home_of = {}  # household ip -> list of (device, card) used there, so family members can share them
    for _ in range(n_normal):
        t = rnd.uniform(0, DAYS)
        acc.append({"account": aid, "created": t, "ring": -1, "email_age_days": rnd.gamma(2, 400),
                    "profile_fields": rnd.integers(3, 9), "first_order_value": rnd.lognormal(3.5, 0.8),
                    "signup_hour": (rnd.normal(14, 4)) % 24})
        home = households[rnd.integers(len(households))]
        fam = home_of.setdefault(home, [])
        # family members sometimes share a device (8%) or a card (4%) already used in the household
        dev = fam[rnd.integers(len(fam))][0] if fam and rnd.random() < 0.08 else new("device")
        card = fam[rnd.integers(len(fam))][1] if fam and rnd.random() < 0.04 else new("card")
        fam.append((dev, card))
        edges.append((aid, "device", dev, t))
        edges.append((aid, "card", card, t))
        ip = public[rnd.integers(len(public))] if rnd.random() < 0.1 else home
        edges.append((aid, "ip", ip, t))
        if rnd.random() < 0.02:  # second-hand device that a stranger used before
            edges.append((aid, "device", f"d{rnd.integers(1, max(2, nxt['device']))}", t + rnd.uniform(1, 20)))
        if rnd.random() < 0.3:  # a later login from another network
            edges.append((aid, "ip", households[rnd.integers(len(households))], t + rnd.uniform(0.5, 10)))
        aid += 1
    rings = []
    for r in range(n_rings):
        size = int(rnd.integers(4, 41))
        density = rnd.uniform(0.3, 0.9)
        noise = rnd.uniform(0.0, 0.4)
        start = rnd.uniform(0, DAYS - 3)
        pool = {k: [new(k) for _ in range(max(1, int(size * rnd.uniform(0.1, 0.4))))] for k in ("device", "card", "ip")}
        rings.append({"ring": r, "size": size, "density": density, "noise": noise, "start": start})
        for _ in range(size):
            t = start + rnd.exponential(0.6)
            acc.append({"account": aid, "created": t, "ring": r, "email_age_days": rnd.gamma(2, 250),
                        "profile_fields": rnd.integers(2, 8), "first_order_value": rnd.lognormal(3.8, 0.8),
                        "signup_hour": (rnd.normal(16, 5)) % 24})
            fresh = rnd.random() < noise
            for k in ("device", "card", "ip"):
                if not fresh and rnd.random() < density:
                    edges.append((aid, k, pool[k][rnd.integers(len(pool[k]))], t))
                else:
                    edges.append((aid, k, new(k), t))
                if rnd.random() < 0.3:  # later reuse of a pool attribute
                    edges.append((aid, k, pool[k][rnd.integers(len(pool[k]))], t + rnd.uniform(0.2, 5)))
            aid += 1
    A = pd.DataFrame(acc)
    E = pd.DataFrame(edges, columns=["account", "kind", "value", "time"])
    return A, E, pd.DataFrame(rings)
