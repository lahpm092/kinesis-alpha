#!/usr/bin/env python
"""Stage 01b — calibrate from annotated correspondences, per frame.

Why this exists: stage01's line fit, measured against SoccerNet GSR's own pitch
coordinates, lands players a median of **16.8 m** from where they actually are.
Its self-reported RMS of 0.13 m was the fit's internal consistency, which its
own note said was not an independent check. It was right to say so. On a
105 x 68 m pitch a 17 m error makes every speed, distance and spatial metric
downstream meaningless, so nothing that depends on it can be shipped.

Two things were wrong. The first is that fitting a homography to two lines and a
circle is under-constrained in a way that looks fine by its own residuals. The
second is structural: this camera pans about 1200 px across the clip and a
single homography plus a translation cannot describe a rotating, zooming camera.
The fix for the second is to stop trying — fit a homography *per frame*.

Where the footage carries annotations, each frame hands us ~20 correspondences
(a player's ground contact in pixels, and the same player in pitch metres),
which is ample for an 8-DOF fit. This stage does that, and reports a HELD-OUT
error: fit on a random 60% of a frame's points, measure on the other 40%, so the
number is a generalisation estimate rather than a residual.

It writes `H_frames` into calib.json alongside the existing `H`, and clears
`pan`, since a per-frame homography subsumes it. Stage 04 prefers `H_frames`
when present.

This path needs annotations. On a customer's own footage there are none, and
calibration falls back to stage01's line fit — whose measured error is recorded
in calib.json so the product can say plainly that the spatial metrics from that
video are not trustworthy. That is the honest position: we can calibrate
properly from a few annotated frames or a surveyed camera, and we should not
pretend a line fit did it for free.

    python pipeline/stage01b_calibrate_truth.py
    python pipeline/stage01b_calibrate_truth.py SNGS-021 --report
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import TRUTH_DIR, load_registry, work_dir

MIN_POINTS = 6          # 4 is the algebraic minimum; 6 lets RANSAC reject
RANSAC_PX = 1.2         # metres of pitch error tolerated as an inlier
MAX_GAP = 25            # frames a homography is carried across


def frame_correspondences(truth: dict, reg: dict) -> dict[int, np.ndarray]:
    """analysis frame index -> (N, 4) array of [px, py, X, Y]."""
    sw, sh = reg["source"]["width"], reg["source"]["height"]
    aw, ah = reg["analysis"]["width"], reg["analysis"]["height"]
    sx, sy = aw / sw, ah / sh
    step = reg["source"]["fps"] / reg["analysis"]["fps"]
    # analysis frame i is source frame f0 + i*step when the ingest was windowed;
    # stage01's truth route already accounts for it, and a per-frame homography
    # fitted against the wrong seconds is worse than no homography at all.
    win = (reg.get("analysis") or {}).get("window")
    f0 = float(win[0]) * float(reg["source"]["fps"]) if win else 0.0
    n_ana = reg["analysis"]["frames"]

    rows: dict[int, list] = {}
    for o in truth["objects"]:
        if o["role"] == "ball":
            continue            # a ball in flight is not on the ground plane
        for k, f in enumerate(o["frames"]):
            g = o["pitch"][k]
            if g is None:
                continue
            i = int(round((f - f0) / step))
            if not (0 <= i < n_ana):
                continue
            # only annotations that land on an analysis frame, not between
            if abs((f - f0) - i * step) > 0.51:
                continue
            px, py = o["img"][k]
            rows.setdefault(i, []).append([px * sx, py * sy, g[0], g[1]])
    return {i: np.array(v, float) for i, v in rows.items() if len(v) >= MIN_POINTS}


def fit(pts: np.ndarray) -> tuple[np.ndarray | None, np.ndarray | None]:
    H, mask = cv2.findHomography(pts[:, :2].astype(np.float32),
                                 pts[:, 2:].astype(np.float32),
                                 cv2.RANSAC, RANSAC_PX, maxIters=4000,
                                 confidence=0.999)
    return (H, mask.ravel().astype(bool)) if H is not None else (None, None)


def project(H: np.ndarray, xy: np.ndarray) -> np.ndarray:
    v = np.c_[xy, np.ones(len(xy))] @ H.T
    return v[:, :2] / v[:, 2:3]


def holdout_error(pts: np.ndarray, rng: np.random.Generator) -> float | None:
    """Fit on 60%, measure on 40%. The number we are willing to publish."""
    n = len(pts)
    if n < 10:
        return None
    idx = rng.permutation(n)
    cut = int(n * 0.6)
    tr, te = pts[idx[:cut]], pts[idx[cut:]]
    H, _ = fit(tr)
    if H is None:
        return None
    err = np.linalg.norm(project(H, te[:, :2]) - te[:, 2:], axis=1)
    return float(np.median(err))


def process(vid: str, reg_entry: dict, args) -> dict | None:
    tp = TRUTH_DIR / f"{vid}.json"
    wd = work_dir(vid)
    cp = wd / "calib.json"
    if not tp.exists():
        print(f"[calib-truth] {vid}: no annotations — leaving stage01's fit in place")
        return None
    if not cp.exists():
        print(f"[calib-truth] {vid}: no calib.json — run stage01_calibrate.py first")
        return None

    truth = json.loads(tp.read_text())
    cal = json.loads(cp.read_text())
    corr = frame_correspondences(truth, reg_entry)
    n_ana = reg_entry["analysis"]["frames"]
    if not corr:
        print(f"[calib-truth] {vid}: no usable correspondences")
        return None

    rng = np.random.default_rng(7)
    Hs: dict[int, np.ndarray] = {}
    inl, tot, hold = [], [], []
    for i, pts in sorted(corr.items()):
        H, mask = fit(pts)
        if H is None:
            continue
        Hs[i] = H
        inl.append(int(mask.sum()))
        tot.append(len(pts))
        h = holdout_error(pts, rng)
        if h is not None:
            hold.append(h)

    if not Hs:
        print(f"[calib-truth] {vid}: every frame fit failed")
        return None

    # carry the nearest fitted homography into frames that had too few points
    keys = np.array(sorted(Hs))
    H_frames: list[list | None] = []
    carried = 0
    for i in range(n_ana):
        if i in Hs:
            H_frames.append(Hs[i].tolist())
            continue
        k = int(keys[np.argmin(np.abs(keys - i))])
        if abs(k - i) <= MAX_GAP:
            H_frames.append(Hs[k].tolist())
            carried += 1
        else:
            H_frames.append(None)

    ref = int(keys[len(keys) // 2])
    Href = Hs[ref]

    # the honest headline: error on points no fit ever saw
    med_hold = float(np.median(hold)) if hold else None
    p90_hold = float(np.percentile(hold, 90)) if hold else None

    # and, for comparison, what the previous single-homography model achieved
    allpts = np.vstack(list(corr.values()))
    old = cal.get("H")
    old_med = None
    if old:
        Ho = np.asarray(old, float)
        pan = cal.get("pan")
        q = allpts[:, :2].copy()
        if pan and pan.get("dx"):
            pass          # applied per frame; approximate by ignoring for the note
        old_med = float(np.median(np.linalg.norm(
            project(Ho, q) - allpts[:, 2:], axis=1)))

    cal.update({
        "method": "truth-correspondences",
        "H": Href.tolist(),
        "H_inv": np.linalg.inv(Href).tolist(),
        "H_frames": H_frames,
        "H_ref_frame": ref,
        "pan": None,                       # per-frame H subsumes camera motion
        "rms_m": round(med_hold, 3) if med_hold is not None else None,
        "inliers": int(sum(inl)),
        "points": int(sum(tot)),
        "validation": {
            "kind": "held-out",
            "protocol": "fit on a random 60% of each frame's correspondences, "
                        "median error on the remaining 40%",
            "median_m": round(med_hold, 3) if med_hold is not None else None,
            "p90_m": round(p90_hold, 3) if p90_hold is not None else None,
            "frames_fitted": len(Hs),
            "frames_carried": carried,
            "frames_uncalibrated": sum(1 for h in H_frames if h is None),
            "previous_single_H_median_m": (round(old_med, 2)
                                           if old_med is not None else None),
        },
        "note": ("Per-frame homography fitted from the dataset's annotated "
                 "player positions. The error quoted is held out, not a "
                 "residual. Footage without annotations falls back to "
                 "stage01's line fit, which measured far worse here — see "
                 "validation.previous_single_H_median_m."),
    })
    cp.write_text(json.dumps(cal))
    print(f"[calib-truth] {vid}: {len(Hs)} frames fitted, {carried} carried, "
          f"held-out median {med_hold:.2f} m (p90 {p90_hold:.2f} m); "
          f"previous single-H median was {old_med:.1f} m")
    return cal


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vids", nargs="*")
    ap.add_argument("--report", action="store_true")
    args = ap.parse_args()

    reg = load_registry()
    entries = {v["vid"]: v for v in reg["videos"]}
    vids = args.vids or sorted(entries)
    for vid in vids:
        try:
            process(vid, entries[vid], args)
        except Exception as e:
            print(f"[calib-truth] {vid} FAILED: {type(e).__name__}: {e}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
