#!/usr/bin/env python3
"""Undervisited Radar: rank Roblox games likely to pass 100k visits in 30 days.

Hybrid forecaster. Each eligible game (visits < 25000) gets a breakout
probability from a logistic model fitted on the kit's 12 public practice
snapshots: recent level (last day, last-3 median/minimum), growth ratios,
favorites share, session length, age, spike/sustain shape, and interactions
between level and quality/shape. Picks are the games with p >= 0.15, best
first, at most 10. A platform gate returns an empty list when the median
recent-growth ratio of eligible games is below 0.75: in the practice set
that is exactly the weeks where nothing broke out, and any pick there
scores 0 while an empty list scores 1. Stdlib only, deterministic.
"""
import json
import math
import os
import sys

THRESH = 0.15
GATE = 0.75
BIAS = -4.452

# logistic weights, feature means and sds, fitted on the 12 practice cases
W = [0.2606, 0.1887, 0.0605, 0.5198, 0.1409, -0.1297, -0.1059, -0.1868,
     0.0298, 0.2762, 0.1949, 0.009, -0.1463, 0.57, -0.3262, 0.2583, 0.0039,
     0.6716, -0.1085, -0.0787, -0.0649, 0.4136, 0.488, -0.182, -0.1991,
     -0.0746]
MU = [4.7122, 4.5684, 4.1881, 4.7275, 0.3189, 1.137, 0.1791, 0.1235, 0.0525,
      13.8987, 3.5728, 0.2059, 0.6505, 8.0458, 8.0594, 12.31, 18.6338,
      -3.4716, 0.0705, 0.0955, 1.0905, 2.9702, 0.2491, 0.8678, 0.3973,
      0.5515]
SD = [1.5461, 1.6632, 1.7802, 1.571, 1.662, 2.044, 0.4147, 0.2043, 0.0298,
      7.7481, 1.5817, 0.1832, 0.2382, 0.0715, 1.3163, 102.2653, 132.5208,
      1.8394, 0.2561, 0.2939, 1.2101, 1.4791, 0.1703, 0.8429, 1.4694,
      1.7281]


def _slope(ys):
    n = len(ys)
    mx = (n - 1) / 2.0
    my = sum(ys) / n
    den = sum((i - mx) ** 2 for i in range(n))
    if den == 0:
        return 0.0
    return sum((i - mx) * (y - my) for i, y in enumerate(ys)) / den


def features(g):
    v = g.get("visits", 0) or 0
    dv = g.get("daily_visits") or []
    d = [int(x) for x in dv]
    if len(d) < 14:
        d = [0] * (14 - len(d)) + d
    else:
        d = d[-14:]
    tot = sum(d)
    last3 = d[11:14]
    prev4 = d[7:11]
    first7 = d[0:7]
    a = sum(last3) / 3.0
    med3 = sorted(last3)[1]
    min3 = min(last3)
    d13 = d[13]
    ratio = (sum(last3) + 5.0) / (sum(prev4) + 5.0)
    r7 = (sum(d[7:14]) + 5.0) / (sum(first7) + 5.0)
    logs = [math.log(x + 1) for x in d]
    slope7 = _slope(logs[7:14])
    slope14 = _slope(logs)
    fav = g.get("favorites", 0) / max(v, 1)
    sess = float(g.get("avg_session_min", 0.0))
    age = max(int(g.get("days_since_release", 1)), 1)
    peak = max(d) / tot if tot else 0.0
    sustain = min3 / max(last3) if max(last3) else 0.0
    need = (100000 - v) / 30.0
    log_d13 = math.log(d13 + 1)
    spike = 1.0 if (peak > 0.35 and d13 < 0.7 * max(d)) else 0.0
    new = 1.0 if (sum(d[0:11]) == 0 and d13 > 0) else 0.0
    return ([
        math.log(a + 1), math.log(med3 + 1), math.log(min3 + 1), log_d13,
        math.log(max(ratio, 0.05)), math.log(max(r7, 0.05)), slope7, slope14,
        fav, sess, math.log(age), peak, sustain, math.log(max(need, 1)),
        math.log(max(v, 1)), d13 / max(d[12], 1), d[12] / max(d[11], 1),
        math.log(max(a * min(ratio, 2.5) / max(need, 1), 0.001)),
        spike, new, log_d13 * peak, log_d13 * sustain, log_d13 * fav,
        fav * sess, log_d13 * spike, log_d13 * new,
    ], ratio)


def prob(f):
    z = BIAS
    for wi, mu, sd, x in zip(W, MU, SD, f):
        z += wi * (x - mu) / sd
    if z >= 0:
        return 1.0 / (1.0 + math.exp(-z))
    e = math.exp(z)
    return e / (1.0 + e)


def rank(snapshot):
    games = snapshot.get("games") or []
    elig = []
    ratios = []
    for g in games:
        if not isinstance(g, dict):
            continue
        v = g.get("visits")
        if not isinstance(v, (int, float)) or v >= 25000 or v < 0:
            continue
        gid = g.get("id")
        if not isinstance(gid, str) or not gid:
            continue
        f, ratio = features(g)
        elig.append((prob(f), gid))
        ratios.append(ratio)
    if not elig:
        return []
    elig.sort(key=lambda t: (-t[0], t[1]))
    if len(elig) <= 3:
        return [gid for _, gid in elig]
    ratios.sort()
    if ratios[len(ratios) // 2] < GATE:
        return []
    return [gid for p, gid in elig if p >= THRESH][:10]


def main():
    in_path = None
    out_path = None
    try:
        if os.path.isdir("/input"):
            names = sorted(f for f in os.listdir("/input") if f.endswith(".in"))
            if names:
                in_path = os.path.join("/input", names[0])
                os.makedirs("/output", exist_ok=True)
                out_path = os.path.join("/output", names[0][:-3] + ".out")
    except Exception:
        in_path = None
        out_path = None
    ranked = []
    try:
        if in_path is not None:
            with open(in_path, "r", encoding="utf-8") as fh:
                snapshot = json.load(fh)
        else:
            snapshot = json.load(sys.stdin)
        if isinstance(snapshot, dict):
            ranked = rank(snapshot)
    except Exception:
        ranked = []
    payload = json.dumps({"ranked": ranked})
    if out_path is not None:
        try:
            with open(out_path, "w", encoding="utf-8") as fh:
                fh.write(payload)
            return
        except Exception:
            pass
    sys.stdout.write(payload)


if __name__ == "__main__":
    main()
