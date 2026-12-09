"""
Is body height a useful extra cue for telling people apart? (Faz 5 experiment)

Uses WILDTRACK, whose cameras are fully calibrated, so real heights (cm) can be
computed from boxes (src/utils/height.py). Steps:

  1. Run the system's detector (YOLOv8n) on every frame and pair each detected
     box with a labelled person. A pair must overlap (IoU >= 0.3) AND the box's
     feet must be close to the person's labelled floor position, so the
     identity labels are clean.
  2. Keep only boxes where height can be measured: whole body visible (not cut
     by the frame border) and not overlapped by another person's box.
  3. Height per box; for every (person, camera) "tracklet" the median height,
     plus the system's appearance description (OSNet + clothing colours).
  4. Compare same-person pairs (the same person seen by two different cameras)
     with different-people pairs:
       - AUC of height alone, appearance alone, and appearance + height rule,
       - what a rule "height difference > D cm -> not the same person" would
         block: correct matches lost vs wrong matches prevented,
       - how many of the wrong matches that appearance alone would accept
         (look-alikes) the height rule catches.

Usage (from the project root):
    python tools/eval_height.py --data D:/datasets/Wildtrack --cams 1,2,6 --frames 200
    python tools/eval_height.py ... --cache out.pkl      # reuse step 1-3 on later runs
"""
import sys
import json
import time
import pickle
import argparse
from pathlib import Path
from collections import defaultdict

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from utils.config import Config  # noqa: E402
from utils.height import box_height  # noqa: E402
from eval_wildtrack import camera_projection  # noqa: E402
from id_metrics import iou_matrix  # noqa: E402

GRID_W, GRID_STEP, GRID_X0, GRID_Y0 = 480, 2.5, -300.0, -900.0  # WILDTRACK floor grid (cm)
EDGE = 3            # px: box this close to the border is cut off
OCCLUSION = 0.10    # box hidden if another box covers more than this fraction of it
MIN_BOX_H = 60      # px: smaller boxes are too coarse to measure
FOOT_TOL = 0.25     # detected feet must be within this fraction of box height of the labelled position
MAX_SAMPLES = 12    # appearance samples per tracklet (evenly spaced)


# --------------------------------------------------------------------------- data

def calibration(root: Path, v: int) -> np.ndarray:
    return camera_projection(root, v)


def floor_of(position_id: int):
    return (GRID_X0 + GRID_STEP * (position_id % GRID_W), GRID_Y0 + GRID_STEP * (position_id // GRID_W))


def load_people(root: Path, views, max_frames):
    """{(view, frame_index): [(person_id, gt_box, floor_xy)]}, frame stems."""
    files = sorted((root / "annotations_positions").glob("*.json"))[:max_frames or None]
    out = {}
    for k, f in enumerate(files):
        for p in json.loads(f.read_text(encoding="utf-8")):
            for v in p.get("views", []):
                if v["viewNum"] in views and v["xmin"] >= 0:
                    box = (v["xmin"], v["ymin"], v["xmax"], v["ymax"])
                    out.setdefault((v["viewNum"], k), []).append(
                        (int(p["personID"]), box, floor_of(int(p["positionID"]))))
    return out, [f.stem for f in files]


def project(P, X, Y, Z=0.0):
    p = P @ np.array([X, Y, Z, 1.0])
    return p[:2] / p[2]


# --------------------------------------------------------------------------- step 1-3

def collect(root: Path, views, max_frames, imgsz):
    from ultralytics import YOLO
    from core.reid_extractor import ReidExtractor
    from core.appearance_cues import extract_part_cues
    import torch

    people, stems = load_people(root, set(views), max_frames)
    Ps = {v: calibration(root, v) for v in views}
    det = YOLO(Config.YOLO_MODEL_PATH)
    samples = []   # dicts: view, frame, pid, box, h, h_gtfoot, crop (kept only for appearance)
    stats = defaultdict(int)
    t0 = time.perf_counter()
    for k, stem in enumerate(stems):
        for v in views:
            img = cv2.imread(str(root / "Image_subsets" / f"C{v + 1}" / f"{stem}.png"))
            if img is None:
                continue
            H, W = img.shape[:2]
            r = det.predict(img, imgsz=imgsz, conf=Config.DETECTION_SCORE_THRESHOLD, classes=[0], verbose=False)[0]
            boxes = r.boxes.xyxy.cpu().numpy() if len(r.boxes) else np.zeros((0, 4))
            gt = people.get((v, k), [])
            stats["detections"] += len(boxes)
            if not len(boxes) or not gt:
                continue
            from scipy.optimize import linear_sum_assignment
            ious = iou_matrix(np.array([g[1] for g in gt], float), boxes)
            rows, cols = linear_sum_assignment(-ious)
            for gi, di in zip(rows, cols):
                if ious[gi, di] < 0.3:
                    continue
                pid, _, (X, Y) = gt[gi]
                x1, y1, x2, y2 = boxes[di]
                bh = y2 - y1
                fu, fv = project(Ps[v], X, Y)
                if np.hypot(fu - 0.5 * (x1 + x2), fv - y2) > FOOT_TOL * bh:
                    stats["rejected: feet far from label"] += 1
                    continue
                stats["paired"] += 1
                if x1 <= EDGE or y1 <= EDGE or x2 >= W - EDGE or y2 >= H - EDGE:
                    stats["rejected: cut by border"] += 1
                    continue
                if bh < MIN_BOX_H:
                    stats["rejected: too small"] += 1
                    continue
                area = (x2 - x1) * bh
                covered = 0.0
                for dj, b in enumerate(boxes):
                    if dj == di:
                        continue
                    iw = min(x2, b[2]) - max(x1, b[0])
                    ih = min(y2, b[3]) - max(y1, b[1])
                    if iw > 0 and ih > 0:
                        covered = max(covered, iw * ih / area)
                if covered > OCCLUSION:
                    stats["rejected: overlapped"] += 1
                    continue
                stats["measurable"] += 1
                xi1, yi1, xi2, yi2 = (int(round(c)) for c in (x1, y1, x2, y2))
                samples.append({
                    "view": v, "frame": k, "pid": pid, "box": (x1, y1, x2, y2), "box_h_px": bh,
                    "h": box_height(Ps[v], (x1, y1, x2, y2)),
                    "h_gtfoot": box_height(Ps[v], (x1, y1, x2, y2), foot_xy=(X, Y)),
                    "crop": img[yi1:yi2, xi1:xi2].copy(),
                })
        if (k + 1) % 25 == 0:
            print(f"  frame {k + 1}/{len(stems)}  measurable boxes {stats['measurable']}  "
                  f"({time.perf_counter() - t0:.0f}s)", flush=True)

    # Appearance for up to MAX_SAMPLES evenly spaced boxes per tracklet
    tracklets = defaultdict(list)
    for i, s in enumerate(samples):
        tracklets[(s["pid"], s["view"])].append(i)
    chosen = []
    for idx in tracklets.values():
        pick = np.linspace(0, len(idx) - 1, min(MAX_SAMPLES, len(idx))).round().astype(int)
        chosen.extend(idx[j] for j in sorted(set(pick)))
    print(f"appearance: {len(chosen)} boxes ...", flush=True)
    reid = ReidExtractor(torch.device("cpu"))
    for a in range(0, len(chosen), 32):
        batch = chosen[a:a + 32]
        emb = reid.extract_embeddings_from_crops([samples[i]["crop"] for i in batch])
        for i, e in zip(batch, emb):
            samples[i]["emb"] = e.astype(np.float32)
            samples[i]["cues"] = extract_part_cues(samples[i]["crop"], samples[i]["box"]).parts
    for s in samples:
        del s["crop"]
    print(f"collected in {time.perf_counter() - t0:.0f}s")
    return {"samples": samples, "stats": dict(stats), "views": views, "frames": len(stems)}


# --------------------------------------------------------------------------- analysis

def auc(pos, neg) -> float:
    """P(score of a random same-person pair > score of a random different pair); ties count half."""
    pos, neg = np.asarray(pos, float), np.asarray(neg, float)
    allv = np.concatenate([pos, neg])
    order = allv.argsort(kind="mergesort")
    ranks = np.empty(len(allv))
    ranks[order] = np.arange(1, len(allv) + 1)
    for val in np.unique(allv):       # average ranks of ties
        m = allv == val
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    r = ranks[:len(pos)].sum()
    return float((r - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


def gallery_sim(x, y):
    s = x @ y.T
    return 0.5 * (float(s.max(axis=1).mean()) + float(s.max(axis=0).mean()))


def build_tracklets(samples, min_samples, rng=None, k=None):
    """{(pid, view): {'h': median height, 'n', 'reid': (n,512), parts...}}; k = use only k random samples."""
    from core.appearance_cues import PART_NAMES
    groups = defaultdict(list)
    for s in samples:
        groups[(s["pid"], s["view"])].append(s)
    out = {}
    for key, ss in groups.items():
        if len(ss) < min_samples:
            continue
        if k is not None:   # a short early look: k random boxes that have an appearance description
            pool = [s for s in ss if "emb" in s]
            if len(pool) < k:
                continue
            ss = [pool[i] for i in sorted(rng.choice(len(pool), size=k, replace=False))]
        app = [s for s in ss if "emb" in s]
        if not app:
            continue
        t = {"h": float(np.median([s["h"] for s in ss])), "n": len(ss),
             "reid": np.stack([s["emb"] for s in app])}
        for name in PART_NAMES:
            parts = [s["cues"][name] for s in app if s["cues"].get(name) is not None]
            t[name] = np.stack(parts).astype(np.float32) if parts else None
        out[key] = t
    return out


def pair_table(tr):
    """Same-person pairs (different cameras) and different-people pairs: height gap, appearance score."""
    from core.appearance_cues import fuse_scores, PART_NAMES
    keys = sorted(tr)
    same, diff = [], []
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            (pa, va), (pb, vb) = keys[i], keys[j]
            if pa == pb and va == vb:
                continue
            a, b = tr[keys[i]], tr[keys[j]]
            parts = {n: gallery_sim(a[n], b[n]) for n in PART_NAMES if a[n] is not None and b[n] is not None}
            fused, vetoed = fuse_scores(gallery_sim(a["reid"], b["reid"]), parts)
            row = (abs(a["h"] - b["h"]), -1.0 if vetoed else fused)
            if pa == pb:
                same.append(row)
            else:
                diff.append(row)
    return np.array(same), np.array(diff)


def report(data, min_samples):
    samples = data["samples"]
    print("\n=== Data ===")
    print(f"frames {data['frames']}, cameras {[f'C{v + 1}' for v in data['views']]}")
    for k, v in data["stats"].items():
        print(f"  {k}: {v}")
    h = np.array([s["h"] for s in samples])
    print(f"measured boxes {len(samples)}, people {len({s['pid'] for s in samples})}")

    print("\n=== Are the heights realistic? (box height incl. hair, cm) ===")
    for v in data["views"]:
        hv = np.array([s["h"] for s in samples if s["view"] == v])
        print(f"  C{v + 1}: median {np.median(hv):.0f}, middle 80% {np.percentile(hv, 10):.0f}-{np.percentile(hv, 90):.0f} (n={len(hv)})")

    # noise: deviation of each box from its tracklet's median
    by_tr = defaultdict(list)
    by_tr_gt = defaultdict(list)
    for s in samples:
        by_tr[(s["pid"], s["view"])].append(s["h"])
        by_tr_gt[(s["pid"], s["view"])].append(s["h_gtfoot"])
    dev = np.concatenate([np.abs(np.array(x) - np.median(x)) for x in by_tr.values() if len(x) >= min_samples])
    dev_gt = np.concatenate([np.abs(np.array(x) - np.median(x)) for x in by_tr_gt.values() if len(x) >= min_samples])
    print("\n=== Measurement noise (one box vs the same person's median in that camera) ===")
    print(f"  typical error (median abs): {np.median(dev):.1f} cm, 90% of boxes within {np.percentile(dev, 90):.1f} cm")
    print(f"  with the labelled foot position instead of the box bottom: {np.median(dev_gt):.1f} cm / {np.percentile(dev_gt, 90):.1f} cm")
    per_person = defaultdict(list)
    for (pid, v), x in by_tr.items():
        if len(x) >= min_samples:
            per_person[pid].append(np.median(x))
    meds = np.array([np.median(x) for x in per_person.values()])
    print(f"  spread of heights between people (std of person medians): {meds.std():.1f} cm over {len(meds)} people")
    cross = [abs(a - b) for x in per_person.values() for i, a in enumerate(x) for b in x[i + 1:]]
    print(f"  same person, two cameras (tracklet medians): median gap {np.median(cross):.1f} cm, "
          f"90% within {np.percentile(cross, 90):.1f} cm (n={len(cross)})")

    rng = np.random.default_rng(0)
    for label, k in (("whole tracklet (later decisions, e.g. consolidation)", None),
                     ("3 boxes per tracklet (~1.5 s: first decision)", 3)):
        tr = build_tracklets(samples, min_samples, rng, k)
        same, diff = pair_table(tr)
        print(f"\n=== Pairs, {label} ===")
        print(f"  {len(tr)} tracklets, {len(same)} same-person pairs (different cameras), {len(diff)} different-people pairs")
        print(f"  AUC height alone      : {auc(-same[:, 0], -diff[:, 0]):.3f}")
        print(f"  AUC appearance (system): {auc(same[:, 1], diff[:, 1]):.3f}")
        print("  rule 'height gap > D -> not the same person':")
        print("     D   | correct matches lost | wrong pairs blocked | AUC appearance+rule")
        for D in (10, 15, 20, 25, 30, 40):
            s2 = np.where(same[:, 0] > D, -1.0, same[:, 1])
            d2 = np.where(diff[:, 0] > D, -1.0, diff[:, 1])
            print(f"   {D:3d} cm |        {np.mean(same[:, 0] > D):6.1%}        |      {np.mean(diff[:, 0] > D):6.1%}       |   {auc(s2, d2):.3f}")
        th = np.quantile(diff[:, 1], 0.99)
        hard = diff[diff[:, 1] >= th]
        print(f"  look-alikes: the {len(hard)} different-people pairs with the most similar appearance "
              f"(top 1%, score >= {th:.3f}):")
        for D in (15, 20, 25):
            print(f"     rule D={D} cm catches {np.mean(hard[:, 0] > D):.0%} of them")
        for th_sys in (Config.REENTRY_SIMILARITY_THRESHOLD, Config.CONSOLIDATE_MIN_SCORE):
            acc_d = diff[diff[:, 1] >= th_sys]
            acc_s = same[same[:, 1] >= th_sys]
            if len(acc_d):
                print(f"  at the system threshold {th_sys:.2f}: appearance accepts {len(acc_s)} correct and "
                      f"{len(acc_d)} wrong pairs; D=20 cm removes {np.sum(acc_d[:, 0] > 20)} wrong "
                      f"and {np.sum(acc_s[:, 0] > 20)} correct")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True, help="WILDTRACK root folder")
    ap.add_argument("--cams", default="1,2,6")
    ap.add_argument("--frames", type=int, default=0)
    ap.add_argument("--imgsz", type=int, default=960)
    ap.add_argument("--min-samples", type=int, default=3, help="Tracklets with fewer measurable boxes are ignored")
    ap.add_argument("--cache", help="Pickle file: written after collecting, read instead of collecting if it exists")
    args = ap.parse_args()

    if args.cache and Path(args.cache).exists():
        data = pickle.loads(Path(args.cache).read_bytes())
    else:
        views = [int(c) - 1 for c in args.cams.split(",")]
        data = collect(Path(args.data), views, args.frames, args.imgsz)
        if args.cache:
            Path(args.cache).write_bytes(pickle.dumps(data))
    report(data, args.min_samples)


if __name__ == "__main__":
    main()
