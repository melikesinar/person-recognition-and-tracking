"""
Make a SYNTHETIC office session for the question box (Faz 6).

The recorded sessions we have (EPFL, WILDTRACK) use cameras that look at the same
area, so they have no routes between cameras. Until a real office recording
exists, this script simulates one: 5 non-overlapping cameras (Giriş, Koridor,
Mutfak, Toplantı, Çalışma Alanı), two zones in the kitchen and a counting line at
the door. People arrive between 09:00 and 11:00 and follow one of a few routes.
Nothing here comes from a camera; the folder name says "sentetik".

The true route of every person is saved to truth.json, so answers can be checked
against what really "happened".

    python tools/make_demo_session.py            -> output/sessions/20261120_090000_demo_ofis_sentetik
"""
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
SP = 0.5                                     # sample period (s), as the real recorder
W, H = 1280, 720

CAMERAS = [
    {"id": 0, "name": "Giriş", "frame_size": [W, H], "lines": {"kapi": [[300, 500], [980, 500]]}},
    {"id": 1, "name": "Koridor", "frame_size": [W, H]},
    {"id": 2, "name": "Mutfak", "frame_size": [W, H], "zones": {
        "kahve_makinesi": [[60, 380], [420, 380], [420, 700], [60, 700]],
        "masa": [[620, 360], [1220, 360], [1220, 700], [620, 700]]}},
    {"id": 3, "name": "Toplantı", "frame_size": [W, H]},
    {"id": 4, "name": "Çalışma Alanı", "frame_size": [W, H]},
]
G, K, M, T, C = 0, 1, 2, 3, 4
# (route, weight). The last Giriş is leaving through the door.
ROUTES = [
    ([G, K, C, K, M, K, G], 0.26),   # desk, then coffee, then home
    ([G, K, M, K, C], 0.20),         # coffee first, then desk (still there at the end)
    ([G, K, T, K, G], 0.14),         # meeting guest
    ([G, K, C, K, T, K, C], 0.14),   # desk, meeting, back to desk
    ([G, K, M, K, G], 0.12),         # short kitchen visit
    ([G, K, G], 0.08),               # comes in, turns back
    ([G, K, C], 0.06),               # straight to the desk
]
DWELL = {G: (4, 10), K: (6, 20), M: (60, 420), T: (600, 1800), C: (300, 1500)}   # seconds, uniform


def stay(rng, cam, t0, dur, entering_door=None):
    """Foot positions (t, x, y) for one stay in a camera."""
    ts = np.arange(t0, t0 + dur, SP)
    n = len(ts)
    if cam == G:            # walk across the door line: in = top -> bottom, out = bottom -> top
        y0, y1 = (250, 680) if entering_door else (680, 250)
        x = rng.uniform(520, 760) + rng.normal(0, 4, n)
        y = np.linspace(y0, y1, n) + rng.normal(0, 3, n)
        return ts, x, y
    if cam == M:            # walk in, stand at the coffee machine and / or the table
        spots = [(rng.uniform(120, 360), rng.uniform(450, 650)), (rng.uniform(700, 1150), rng.uniform(420, 660))]
        order = rng.permutation(2) if rng.random() < 0.6 else [rng.integers(2)]
        targets = [spots[i] for i in order]
    else:
        targets = [(rng.uniform(200, 1080), rng.uniform(300, 680)) for _ in range(rng.integers(1, 3))]
    start = (rng.choice([60, 1220]), rng.uniform(300, 600))
    pts = [start] + targets + [start]
    # time split: 3 s walking between points, the rest standing at the targets
    walk = 3.0
    stand = max(0.0, dur - walk * (len(pts) - 1)) / len(targets)
    xs, ys, tcur, out_t = [], [], t0, []
    for i in range(len(pts) - 1):
        a, b = np.array(pts[i]), np.array(pts[i + 1])
        seg = np.arange(0, walk, SP)
        for s in seg:
            p = a + (b - a) * s / walk
            out_t.append(tcur + s); xs.append(p[0]); ys.append(p[1])
        tcur += walk
        if i < len(targets):
            seg = np.arange(0, stand, SP)
            out_t += list(tcur + seg)
            xs += list(b[0] + rng.normal(0, 6, len(seg)))
            ys += list(b[1] + rng.normal(0, 4, len(seg)))
            tcur += stand
    out_t, xs, ys = np.array(out_t), np.array(xs), np.array(ys)
    keep = out_t < t0 + dur
    return out_t[keep], np.clip(xs[keep], 0, W - 1), np.clip(ys[keep], 0, H - 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--people", type=int, default=60)
    ap.add_argument("--seed", type=int, default=6)
    ap.add_argument("--out", default=str(ROOT / "output" / "sessions" / "20261120_090000_demo_ofis_sentetik"))
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    origin = datetime(2026, 11, 20, 9, 0, 0).timestamp()

    rows, truth = [], {}
    weights = np.array([w for _, w in ROUTES]); weights /= weights.sum()
    for pid in range(1, args.people + 1):
        # arrivals: a morning wave around 09:20 and a second one around 10:30
        mu = 20 * 60 if rng.random() < 0.6 else 90 * 60
        t = origin + float(np.clip(rng.normal(mu, 12 * 60), 0, 2 * 3600))
        route = ROUTES[rng.choice(len(ROUTES), p=weights)][0]
        stays = []
        for i, cam in enumerate(route):
            dur = float(rng.uniform(*DWELL[cam]))
            door = (i == 0) if cam == G else None
            ts, xs, ys = stay(rng, cam, t, dur, entering_door=door)
            rows.append(pd.DataFrame({"t": np.round(ts, 2), "cam": cam, "pid": pid,
                                      "x": np.round(xs, 1), "y": np.round(ys, 1)}))
            stays.append({"cam": cam, "start": t, "dwell": dur})
            t += dur + float(rng.uniform(5.5, 12))       # walking between cameras, unseen (> visit gap)
        truth[pid] = {"route": [CAMERAS[c]["name"] for c in route], "stays": stays,
                      "left": route[-1] == G and len(route) > 1}

    pos = pd.concat(rows, ignore_index=True).sort_values("t")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    meta = {"created": datetime.now().isoformat(timespec="seconds"), "clock": "wall", "origin": None,
            "sample_period": SP, "visit_gap": 5.0, "label": "demo_ofis_sentetik", "synthetic": True,
            "privacy": {"heads_pixelated": True, "retention_days": 30},
            "topology": {"overlapping": []}, "cameras": CAMERAS}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    pos.to_csv(out / "positions.csv", index=False)
    pd.DataFrame(columns=["t", "keep", "drop"]).to_csv(out / "merges.csv", index=False)
    (out / "truth.json").write_text(json.dumps(truth, ensure_ascii=False), encoding="utf-8")
    print(f"{len(pos)} positions, {args.people} people -> {out}")


if __name__ == "__main__":
    sys.exit(main())
