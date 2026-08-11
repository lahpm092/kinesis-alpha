#!/usr/bin/env python
"""Stage 01 — pitch calibration: analysis-frame pixels to pitch meters.

Everything downstream that speaks in meters per second stands on this file. It
writes `data/work/<vid>/calib.json` (see docs/ARTIFACTS.md) by one of two routes,
and always says which one it took.

    truth-correspondences   `data/truth/<vid>.json` is present. Every annotated
                            object contributes a (bbox bottom-centre px, pitch
                            metre) pair in every frame it appears in — thousands
                            of correspondences spread over the whole image.
                            RANSAC through those is the best calibration we can
                            get, and the residual is a real number in meters.

    lines                   No truth. Segment the grass, pull the white lines
                            out of it, name what can be named, and solve. This
                            is genuinely hard and it fails often; when it fails
                            it writes "H": null and says why, because a wrong
                            homography is far more expensive than a missing one.

A single homography assumes a single camera pose. Broadcast cameras pan, so the
stage also estimates a per-frame image translation by phase correlation on the
static upper band of the frame and stores it in `pan`:

    p_reference = p_frame_i - (pan.dx[i], pan.dy[i])

H is expressed in *reference-frame* pixels (analysis frame 0), so a consumer
maps a point seen in frame i as  H · (p - pan[i]).  Pan absorbs translation
only. A camera that also rotates far or zooms will not be absorbed, and the
stage measures how badly: it reports the reprojection RMS over *all* points,
flags anything above --rms-warn, and records the frame span over which the fit
actually holds. Read `note` before you trust `H`.

`rms_m`, `points` and `inliers` mean what the route can honestly claim:

    truth   meters of reprojection error against annotated pitch positions,
            over every correspondence — an independent measurement. `points`
            counts correspondences, `inliers` those inside --thresh.
            `diag.stable_frames` is the frame range the fit actually covers.

    lines   meters between the detected line pixels and the pitch model they
            were fitted to — self-consistency, not accuracy. `points` counts
            line pixels, `inliers` those the model explains. There is no ground
            truth here by definition, so treat the number as a lower bound.

    python pipeline/stage01_calibrate.py                  # every registered video
    python pipeline/stage01_calibrate.py SNGS-021 --redo
    python pipeline/stage01_calibrate.py --method lines   # ignore the truth
    python pipeline/stage01_calibrate.py --no-pan --debug
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

sys.path.insert(0, str(Path(__file__).parent))
from config import (CENTRE_CIRCLE_R, GOAL_AREA_LEN, GOAL_AREA_WID,
                    PENALTY_AREA_LEN, PENALTY_AREA_WID, PENALTY_SPOT,
                    PITCH_LENGTH, PITCH_WIDTH, TRUTH_DIR, load_registry,
                    work_dir)

TAG = "[calib]"

# A fit worse than this is not a calibration, it is a rumour.
RMS_WARN_M = 2.0
# RANSAC inlier band for the truth route. GSR pitch coordinates are themselves
# an annotator's homography, so sub-metre is as tight as this can honestly go.
TRUTH_INLIER_M = 0.5

# Phase-correlation band, as fractions of the frame: the stands and the far
# third of the pitch, which hold texture and no independently moving players
# (the KINESIS study used the same band). It is a compromise — under a real pan
# the ground plane and the distant stands move at different rates, so no single
# band is right for every clip; --pan-band exists for the ones it is wrong for.
PAN_BAND = (0.04, 0.38, 0.08, 0.92)

# candidate pitch coordinates a detected straight line can be named with
X_LINES = [0.0, GOAL_AREA_LEN, PENALTY_AREA_LEN, PITCH_LENGTH / 2,
           PITCH_LENGTH - PENALTY_AREA_LEN, PITCH_LENGTH - GOAL_AREA_LEN,
           PITCH_LENGTH]
Y_LINES = [0.0, PITCH_WIDTH / 2 - PENALTY_AREA_WID / 2,
           PITCH_WIDTH / 2 - GOAL_AREA_WID / 2,
           PITCH_WIDTH / 2 + GOAL_AREA_WID / 2,
           PITCH_WIDTH / 2 + PENALTY_AREA_WID / 2, PITCH_WIDTH]


# ---------------------------------------------------------------------------
# pitch model


def pitch_polylines(step: float = 0.20) -> np.ndarray:
    """The painted lines of a 105x68 pitch as a dense point cloud, in meters."""
    L, W = PITCH_LENGTH, PITCH_WIDTH
    cy = W / 2
    segs = [((0, 0), (L, 0)), ((0, W), (L, W)),          # touchlines
            ((0, 0), (0, W)), ((L, 0), (L, W)),          # goal lines
            ((L / 2, 0), (L / 2, W))]                    # halfway
    for gx, s in ((0.0, 1.0), (L, -1.0)):
        for d, hw in ((PENALTY_AREA_LEN, PENALTY_AREA_WID / 2),
                      (GOAL_AREA_LEN, GOAL_AREA_WID / 2)):
            x = gx + s * d
            segs += [((gx, cy - hw), (x, cy - hw)),
                     ((gx, cy + hw), (x, cy + hw)),
                     ((x, cy - hw), (x, cy + hw))]
    pts = []
    for (a, b) in segs:
        a, b = np.array(a, float), np.array(b, float)
        n = max(2, int(np.linalg.norm(b - a) / step))
        pts.append(a + (b - a) * np.linspace(0, 1, n)[:, None])
    th = np.linspace(0, 2 * np.pi, max(8, int(2 * np.pi * CENTRE_CIRCLE_R / step)),
                     endpoint=False)
    pts.append(np.stack([L / 2 + CENTRE_CIRCLE_R * np.cos(th),
                         cy + CENTRE_CIRCLE_R * np.sin(th)], 1))
    for sx, s in ((PENALTY_SPOT, 1.0), (L - PENALTY_SPOT, -1.0)):
        arc = np.stack([sx + CENTRE_CIRCLE_R * np.cos(th),
                        cy + CENTRE_CIRCLE_R * np.sin(th)], 1)
        keep = s * (arc[:, 0] - (PENALTY_AREA_LEN if s > 0 else L - PENALTY_AREA_LEN)) > 0
        pts.append(arc[keep])
    return np.concatenate(pts).astype(np.float64)


MODEL = pitch_polylines()
MODEL_TREE = cKDTree(MODEL)


# ---------------------------------------------------------------------------
# small geometry helpers


def hom(p: np.ndarray) -> np.ndarray:
    return p[:2] / p[2]


def apply_H(H: np.ndarray, pts: np.ndarray) -> np.ndarray:
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(pts, H).reshape(-1, 2)


def sane_H(H, probe: np.ndarray) -> bool:
    """Reject homographies that fold the plane or send the pitch to the moon.

    Judged on `probe` — pixels that actually show grass — never on the frame
    corners: the top corners of a broadcast frame are stands above the horizon
    and legitimately map to nonsense.
    """
    if H is None or not np.isfinite(H).all() or abs(H[2, 2]) < 1e-12 or len(probe) < 8:
        return False
    # The lower half of the grass is unambiguously ground: the horizon may not
    # cut through it. Higher up, a green frame can legitimately run past the
    # horizon (a pitch seen from low down, or a stand-free ground), so those
    # points only have to be finite.
    w = probe @ H[2, :2] + H[2, 2]
    low = probe[:, 1] >= np.median(probe[:, 1])
    s = np.sign(np.median(w[low]))
    if s == 0 or (np.sign(w[low]) == s).mean() < 0.98:
        return False
    ok = np.sign(w) == s
    if ok.mean() < 0.5:
        return False
    p = apply_H(H, probe[ok])
    if not np.isfinite(p).all():
        return False
    # Deciles, not extremes: grass runs past the paint, the region mask happily
    # includes it, and the last few rows before the horizon map to infinity.
    x0, x1 = np.percentile(p[:, 0], [10, 90])
    y0, y1 = np.percentile(p[:, 1], [10, 90])
    if x0 < -20 or x1 > PITCH_LENGTH + 20 or y0 < -20 or y1 > PITCH_WIDTH + 20:
        return False
    return 100.0 < (x1 - x0) * (y1 - y0) < 2.0 * PITCH_LENGTH * PITCH_WIDTH


def probe_points(reg: np.ndarray, n: int = 120) -> np.ndarray:
    """A thin, even sample of the visible grass."""
    ys, xs = np.nonzero(reg)
    if len(xs) == 0:
        return np.zeros((0, 2), np.float64)
    step = max(1, len(xs) // n)
    return np.stack([xs[::step], ys[::step]], 1).astype(np.float64)


# ---------------------------------------------------------------------------
# pan


def estimate_pan(frames: list[Path], band: tuple[float, float, float, float],
                 verbose: bool = True) -> dict:
    """Cumulative image translation of each frame against frame 0.

    Consecutive-frame phase correlation, integrated. Each step is small and
    confident; the integral drifts, which is why the response of every step is
    kept and reported.
    """
    img = cv2.imread(str(frames[0]), cv2.IMREAD_GRAYSCALE)
    h, w = img.shape
    sl = (slice(int(band[0] * h), int(band[1] * h)),
          slice(int(band[2] * w), int(band[3] * w)))
    prev = img[sl].astype(np.float32)
    win = cv2.createHanningWindow(prev.shape[::-1], cv2.CV_32F)
    cap = 0.25 * prev.shape[1]          # a step larger than this is a lost lock
    dx, dy, resp = [0.0], [0.0], [1.0]
    cx = cy = 0.0
    for p in frames[1:]:
        g = cv2.imread(str(p), cv2.IMREAD_GRAYSCALE)[sl].astype(np.float32)
        (sx, sy), r = cv2.phaseCorrelate(prev, g, win)
        if abs(sx) > cap or abs(sy) > cap:
            sx = sy = 0.0               # hold rather than teleport
            r = 0.0
        cx += sx
        cy += sy
        dx.append(round(cx, 2))
        dy.append(round(cy, 2))
        resp.append(round(float(r), 3))
        prev = g
    if verbose:
        print(f"{TAG}   pan: |max| {max(map(abs, dx)):.0f},{max(map(abs, dy)):.0f} px "
              f"mean response {np.mean(resp):.2f}")
    return {"dx": dx, "dy": dy, "resp": resp}


def pan_at(pan: dict | None, i: int) -> np.ndarray:
    if pan is None:
        return np.zeros(2)
    i = min(max(i, 0), len(pan["dx"]) - 1)
    return np.array([pan["dx"][i], pan["dy"][i]])


# ---------------------------------------------------------------------------
# route 1 — ground-truth correspondences


def truth_frame_to_analysis(f_src: int, fps_src: float, fps_an: float,
                            window, n_an: int) -> int:
    t = f_src / fps_src - (window[0] if window else 0.0)
    k = int(round(t * fps_an))
    return k if 0 <= k < n_an else -1


def fit_from_truth(truth: dict, entry: dict, pan: dict | None,
                   inlier_m: float) -> dict:
    an = entry["analysis"]
    src = entry["source"]
    sw, sh = truth.get("size") or [src["width"], src["height"]]
    sx = an["width"] / float(sw)
    sy = an["height"] / float(sh)
    fps_src = float(truth.get("fps") or src["fps"])
    n_an = an["frames"]

    img_pts, pitch_pts, aidx = [], [], []
    for o in truth.get("objects", []):
        if o.get("role") == "ball":
            continue                     # a ball in the air is not on the plane
        for f, ip, pp in zip(o["frames"], o["img"], o["pitch"]):
            if pp is None or ip is None:
                continue
            # a box clipped by the frame edge has no visible feet: its
            # bottom-centre is not where the player stands.
            if not (2.0 < ip[0] < sw - 2.0 and 2.0 < ip[1] < sh - 2.0):
                continue
            k = truth_frame_to_analysis(int(f), fps_src, an["fps"],
                                        an.get("window"), n_an)
            if k < 0:
                continue
            img_pts.append((ip[0] * sx, ip[1] * sy))
            pitch_pts.append(pp)
            aidx.append(k)
    if len(img_pts) < 8:
        return {"ok": False, "note": f"ground truth holds only {len(img_pts)} "
                                     "usable pitch correspondences"}

    P = np.array(img_pts, np.float64)
    Q = np.array(pitch_pts, np.float64)
    A = np.array(aidx, np.int32)
    if pan is not None:
        P = P - np.stack([np.array(pan["dx"])[A], np.array(pan["dy"])[A]], 1)

    H, mask = cv2.findHomography(P, Q, cv2.RANSAC, inlier_m, maxIters=8000,
                                 confidence=0.999)
    if H is None:
        return {"ok": False, "note": "findHomography failed on the truth "
                                     "correspondences"}
    H = H / H[2, 2]
    err = np.linalg.norm(apply_H(H, P) - Q, axis=1)
    inl = mask.ravel().astype(bool)

    # per-frame median error: one bad annotation cannot condemn a frame, and a
    # camera that has moved on cannot hide behind a good global average.
    per = np.full(n_an, np.nan)
    for k in range(n_an):
        s = A == k
        if s.sum() >= 3:
            per[k] = np.median(err[s])
    seen = ~np.isnan(per)
    good = seen & (per <= RMS_WARN_M)
    # longest run of consecutive well-fitted frames — the span H really covers
    best = (0, 0, 0)
    run = 0
    for k in range(n_an):
        if good[k] or not seen[k]:
            run += 1
            if run > best[0]:
                best = (run, k - run + 1, k)
        else:
            run = 0
    return {
        "ok": True,
        "H": H,
        "rms_m": float(np.sqrt((err ** 2).mean())),
        "rms_inlier_m": float(np.sqrt((err[inl] ** 2).mean())) if inl.any() else None,
        "median_err_m": float(np.median(err)),
        "p95_err_m": float(np.percentile(err, 95)),
        "inliers": int(inl.sum()),
        "points": int(len(P)),
        "frames_seen": int(seen.sum()),
        "frames_good": int(good[seen].sum()),
        "stable_frames": [int(best[1]), int(best[2])],
        "scale_src_to_analysis": [round(sx, 6), round(sy, 6)],
    }


# ---------------------------------------------------------------------------
# route 2 — pitch lines
#
# The pipeline is: grass -> playable region -> white line pixels -> straight
# lines -> vanishing directions -> named intersections -> homography. Every
# stage of it can fail on real footage, so each returns something falsy rather
# than raising, and the caller reports what was and was not found.


def pitch_region(img: np.ndarray):
    """Largest connected patch of the dominant grass hue, holes filled."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hue, sat, val = hsv[..., 0].astype(np.int16), hsv[..., 1], hsv[..., 2]
    sel = (sat > 60) & (val > 40) & (hue >= 30) & (hue <= 95)
    if sel.mean() < 0.05:
        return None, None
    hist = np.bincount(hue[sel].ravel(), minlength=180).astype(np.float32)
    hist = cv2.GaussianBlur(hist.reshape(-1, 1), (1, 7), 0).ravel()
    peak = int(np.argmax(hist))
    grass = ((np.abs(hue - peak) <= 9) & (sat > 45) & (val > 35)).astype(np.uint8)
    m = cv2.morphologyEx(grass, cv2.MORPH_CLOSE, np.ones((11, 11), np.uint8))
    n, lab, st, _ = cv2.connectedComponentsWithStats(m, 8)
    if n < 2:
        return None, None
    k = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
    reg = (lab == k).astype(np.uint8)
    # players are holes in the grass. Flood from outside a one-pixel border, not
    # from (0, 0): a frame that is grass to the corner would otherwise flood the
    # whole image and the region would swallow the stands.
    h, w = reg.shape
    pad = np.zeros((h + 2, w + 2), np.uint8)
    pad[1:-1, 1:-1] = reg
    cv2.floodFill(pad, np.zeros((h + 4, w + 4), np.uint8), (0, 0), 1)
    reg |= (1 - pad[1:-1, 1:-1])
    reg = cv2.morphologyEx(reg, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    if reg.mean() < 0.10:
        return None, None       # a sliver of grass is not a playable region
    return reg, grass


def line_pixels(img: np.ndarray, reg: np.ndarray) -> np.ndarray:
    """White paint: brighter than the grass a few px to either side, at any of
    the widths a pitch line takes on across the depth of the frame."""
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.int16)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat, val = hsv[..., 1], hsv[..., 2]
    m = np.zeros(g.shape, bool)
    for d in (3, 5, 9, 15):
        for ax in (0, 1):
            m |= ((g - np.roll(g, d, axis=ax) > 18) &
                  (g - np.roll(g, -d, axis=ax) > 18))
    m &= (sat < 110) & (val > 100) & (reg > 0)
    m = cv2.morphologyEx(m.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    # a white shirt is a thick blob; paint is thin at every scale
    thick = cv2.erode(m, np.ones((9, 9), np.uint8))
    m &= 1 - cv2.dilate(thick, np.ones((21, 21), np.uint8))
    return m


def longest_run(t: np.ndarray, bin_w: float, max_gap: int = 2):
    """Longest stretch of a line's support that is actually continuous.

    Refitting extends a line to infinity, so its support picks up whatever
    paint happens to lie on the extension. Only the continuous stretch is
    evidence — and a chord of the centre circle, whose support sits in two
    clumps at the ends, has none.
    """
    nb = max(4, int(np.ceil((t[-1] - t[0]) / max(bin_w, 1e-6))))
    occ = np.histogram(t, bins=nb, range=(t[0], t[-1]))[0] > 0
    edges = np.linspace(t[0], t[-1], nb + 1)
    best = (0, 0, 0)
    i = 0
    while i < nb:
        if not occ[i]:
            i += 1
            continue
        last, gap, k = i, 0, i
        while k < nb:
            if occ[k]:
                last, gap = k, 0
            else:
                gap += 1
                if gap > max_gap:
                    break
            k += 1
        if last - i + 1 > best[0]:
            best = (last - i + 1, i, last)
        i = last + 1
    lo, hi = best[1], best[2]
    return float(edges[lo]), float(edges[hi + 1]), float(occ[lo:hi + 1].mean())


def find_lines(m: np.ndarray, wid: int, tol: float = 2.5) -> tuple[list, np.ndarray, np.ndarray]:
    segs = cv2.HoughLinesP(m * 255, 1, np.pi / 360, threshold=70,
                           minLineLength=max(60, wid // 16), maxLineGap=18)
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    out: list[dict] = []
    used = np.zeros(len(pts), bool)
    if segs is None or len(pts) < 100:
        return out, pts, used
    segs = segs.reshape(-1, 4).astype(np.float64)
    order = np.argsort(-np.hypot(segs[:, 2] - segs[:, 0], segs[:, 3] - segs[:, 1]))
    for i in order:
        x1, y1, x2, y2 = segs[i]
        d = np.array([x2 - x1, y2 - y1])
        d /= np.linalg.norm(d)
        c = np.array([(x1 + x2) / 2, (y1 + y2) / 2])
        near = None
        for _ in range(4):                       # grow the support, refit, repeat
            n = np.array([-d[1], d[0]])
            near = np.abs(pts @ n - c @ n) < tol
            if near.sum() < 60:
                break
            sup = pts[near]
            c = sup.mean(0)
            d = np.linalg.svd(sup - c)[2][0]
        if near is None or near.sum() < 60:
            continue
        sup = pts[near]
        t = (sup - c) @ d
        idx = np.nonzero(near)[0]
        o = np.argsort(t)
        t, sup, idx = t[o], sup[o], idx[o]
        lo, hi, fill = longest_run(t, max(8.0, (t[-1] - t[0]) / 60.0))
        keep = (t >= lo) & (t <= hi)
        if keep.sum() < 60 or fill < 0.8:
            continue
        t, sup, idx = t[keep], sup[keep], idx[keep]
        span = float(t[-1] - t[0])
        if span < wid * 0.12:
            continue
        # a long shallow arc passes every test above; it bulges, and a line
        # does not.
        k = max(3, len(sup) // 8)
        a0, a1 = sup[:k].mean(0), sup[-k:].mean(0)
        mid = sup[len(sup) // 2 - k // 2: len(sup) // 2 + k // 2 + 1].mean(0)
        ch = a1 - a0
        nn = np.array([-ch[1], ch[0]]) / (np.linalg.norm(ch) + 1e-9)
        sag = float(abs((mid - a0) @ nn))
        if sag > 1.5:
            continue
        n = np.array([-d[1], d[0]])
        ell = np.array([n[0], n[1], -c @ n])
        ell /= np.linalg.norm(ell[:2])
        dup = False
        for q in out:
            if abs(ell[:2] @ q["l"][:2]) > np.cos(np.radians(3.0)):
                mp = (q["p0"] + q["p1"]) / 2
                dup = abs(ell @ [mp[0], mp[1], 1.0]) < 14
                if dup:
                    break
        if dup:
            continue
        used[idx] = True
        out.append({"l": ell, "p0": c + d * t[0], "p1": c + d * t[-1],
                    "n": int(len(idx)), "span": span, "src": "hough"})
    return out, pts, used


def boundary_line(reg: np.ndarray, m: np.ndarray, wid: int, hgt: int,
                  top: bool) -> dict | None:
    """The touchline where the grass ends.

    In broadcast framing the far touchline is usually the last thing before the
    hoardings and is often too faint for Hough. The grass boundary is not the
    touchline — there is a metre or two of run-off — so this only uses the
    boundary to *seek* white paint within 45 px, and falls back to the boundary
    itself, flagged, when there is none.
    """
    cols = []
    for x in range(0, wid, 4):
        col = np.nonzero(reg[:, x])[0]
        if len(col) < 30:
            continue
        y = col.min() if top else col.max()
        if y <= 1 or y >= hgt - 2:
            continue                     # boundary is the frame edge, not grass
        cols.append((x, y))
    if len(cols) < max(8, wid // 60):
        return None
    P = np.array(cols, float)
    rng = np.random.default_rng(0)
    best = None
    for _ in range(200):
        i, j = rng.choice(len(P), 2, replace=False)
        if abs(P[i, 0] - P[j, 0]) < wid * 0.2:
            continue
        d = P[j] - P[i]
        n = np.array([-d[1], d[0]]) / np.linalg.norm(d)
        inl = np.abs((P - P[i]) @ n) < 5
        if best is None or inl.sum() > best[0]:
            best = (int(inl.sum()), inl.copy())
    if best is None or best[0] < 0.35 * len(P):
        return None
    sup = P[best[1]]
    c = sup.mean(0)
    d = np.linalg.svd(sup - c)[2][0]
    n = np.array([-d[1], d[0]])
    ell = np.array([n[0], n[1], -c @ n])
    ell /= np.linalg.norm(ell[:2])

    snapped = False
    ys, xs = np.nonzero(m)
    pts = np.stack([xs, ys], 1).astype(np.float64)
    if len(pts) > 200:
        off = pts @ ell[:2] + ell[2]
        band = np.abs(off) < 45
        if band.sum() > 200:
            cand, o = pts[band], off[band]
            hist, edges = np.histogram(o, bins=45, range=(-45, 45))
            k = int(np.argmax(hist))
            if hist[k] > 150:
                sel = (o >= edges[k] - 3) & (o <= edges[k + 1] + 3)
                sup2 = cand[sel]
                if len(sup2) > 150:
                    c2 = sup2.mean(0)
                    d2 = np.linalg.svd(sup2 - c2)[2][0]
                    if abs(d2 @ d) > 0.99:      # same direction, just offset
                        n2 = np.array([-d2[1], d2[0]])
                        ell = np.array([n2[0], n2[1], -c2 @ n2])
                        ell /= np.linalg.norm(ell[:2])
                        sup, d, snapped = sup2, d2, True
    t = (sup - sup.mean(0)) @ d
    return {"l": ell, "p0": sup.mean(0) + d * t.min(), "p1": sup.mean(0) + d * t.max(),
            "n": int(len(sup)), "span": float(t.max() - t.min()),
            "src": ("paint" if snapped else "grass-edge"),
            "y_hint": 0.0 if top else PITCH_WIDTH}


def conic_from_ellipse(e) -> np.ndarray:
    (cx, cy), (ax1, ax2), ang = e
    a, b = ax1 / 2, ax2 / 2
    th = np.radians(ang)
    ct, st = np.cos(th), np.sin(th)
    R = np.array([[ct, st], [-st, ct]])
    A = R.T @ np.diag([1 / a ** 2, 1 / b ** 2]) @ R
    c = np.array([cx, cy])
    C = np.zeros((3, 3))
    C[:2, :2] = A
    C[:2, 2] = C[2, :2] = -A @ c
    C[2, 2] = c @ A @ c - 1
    return C


def line_conic_pts(C: np.ndarray, ell: np.ndarray):
    """The (at most two) intersections of a line with a conic."""
    a, b, _ = ell
    d = np.array([-b, a, 0.0])
    p0 = (np.array([-ell[2] / a, 0.0, 1.0]) if abs(a) > abs(b)
          else np.array([0.0, -ell[2] / b, 1.0]))
    A = d @ C @ d
    B = 2 * (p0 @ C @ d)
    Cc = p0 @ C @ p0
    disc = B * B - 4 * A * Cc
    if disc < 0 or abs(A) < 1e-12:
        return None
    r = np.sqrt(disc)
    return [p0 + d * ((-B - r) / (2 * A)), p0 + d * ((-B + r) / (2 * A))]


def find_ellipse(m: np.ndarray, resid: np.ndarray, wid: int, hgt: int):
    """The centre circle, from the line pixels no straight line claimed.

    Seeded from connected components rather than random sampling: the arcs
    between the players standing on the circle are the only fragments large
    enough to fit, and each of them already points at the right conic.
    """
    ln, lab, st, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(resid, np.ones((3, 3), np.uint8)), 8)
    allp = np.stack(np.nonzero(resid)[::-1], 1).astype(np.float32)
    if len(allp) < 200 or ln < 2:
        return None
    P = np.concatenate([allp, np.ones((len(allp), 1), np.float32)], 1)
    dil = cv2.dilate(m, np.ones((9, 9), np.uint8))
    best = None
    for k in range(1, ln):
        if st[k, cv2.CC_STAT_AREA] < 80:
            continue
        cc = np.stack(np.nonzero(lab == k)[::-1], 1).astype(np.float32)
        if len(cc) < 30:
            continue
        try:
            e = cv2.fitEllipse(cc)
        except cv2.error:
            continue
        inl = None
        for _ in range(2):
            (cx, cy), (ax1, ax2), ang = e
            major, minor = max(ax1, ax2), min(ax1, ax2)
            if (not np.isfinite([cx, cy, ax1, ax2, ang]).all()
                    or major < 0.15 * wid or minor < 0.01 * wid
                    or major / max(minor, 1e-6) > 15):
                e = None
                break
            C = conic_from_ellipse(e)
            v = np.einsum("ij,jk,ik->i", P, C, P)
            gr = P @ C.T
            dist = np.abs(v) / (2 * np.linalg.norm(gr[:, :2], axis=1) + 1e-9)
            inl = dist < 3.5
            if inl.sum() < 200:
                e = None
                break
            e = cv2.fitEllipse(allp[inl])
        if e is None:
            continue
        (cx, cy), (ax1, ax2), ang = e
        th = np.linspace(0, 2 * np.pi, 240)
        R = np.array([[np.cos(np.radians(ang)), -np.sin(np.radians(ang))],
                      [np.sin(np.radians(ang)), np.cos(np.radians(ang))]])
        ring = np.stack([ax1 / 2 * np.cos(th), ax2 / 2 * np.sin(th)], 1) @ R.T + [cx, cy]
        ring = ring.astype(int)
        ok = ring[(ring[:, 0] >= 0) & (ring[:, 0] < wid)
                  & (ring[:, 1] >= 0) & (ring[:, 1] < hgt)]
        if len(ok) < 60:
            continue
        support = float((dil[ok[:, 1], ok[:, 0]] > 0).mean()) * len(ok) / len(ring)
        if support < 0.45:
            continue                     # an arc of something else, or a shadow
        if best is None or int(inl.sum()) > best["n"]:
            best = {"e": e, "C": conic_from_ellipse(e), "n": int(inl.sum()),
                    "support": support}
    return best


def _through(v: np.ndarray, line: dict, tol_deg: float = 2.0) -> bool:
    """Does this segment point at the vanishing point v?

    Angular, not metric: a vanishing point may be thousands of pixels away or
    at infinity, where a distance test says nothing.
    """
    m = (line["p0"] + line["p1"]) / 2
    d = line["p1"] - line["p0"]
    d = d / (np.linalg.norm(d) + 1e-12)
    if abs(v[2]) > 1e-12:
        u = v[:2] / v[2] - m
        nu = np.linalg.norm(u)
        if nu < 1e-6:
            return True
        u = u / nu
    else:
        u = v[:2] / (np.linalg.norm(v[:2]) + 1e-12)
    return abs(u[0] * d[1] - u[1] * d[0]) < np.sin(np.radians(tol_deg))


def vanishing_families(lines: list[dict]):
    """Greedily split the lines into pencils through a common vanishing point.

    Two pencils is what a pitch offers: lines of constant pitch-y (touchlines,
    the long edges of the boxes) and lines of constant pitch-x (goal lines,
    halfway, the short edges).
    """
    fams = []
    rest = list(range(len(lines)))
    for _ in range(2):
        if len(rest) < 2:
            break
        best = None
        for i, j in itertools.combinations(rest, 2):
            v = np.cross(lines[i]["l"], lines[j]["l"])
            nv = np.linalg.norm(v)
            if nv < 1e-9:
                continue
            v = v / nv
            mem = [k for k in rest if _through(v, lines[k])]
            if best is None or len(mem) > len(best[1]):
                best = (v, mem)
        if best is None or len(best[1]) < 2:
            break
        mem = sorted(best[1], key=lambda k: -lines[k]["span"])
        A = np.stack([lines[k]["l"] for k in mem])
        v = np.linalg.svd(A)[2][-1]              # least-squares vanishing point
        fams.append({"members": mem, "vp": v})
        rest = [k for k in rest if k not in mem]
    return fams


def score_H(H, ctx: dict, quick: bool = False) -> float:
    """How much of the pitch model lands on paint, and how much paint the model
    explains. Precision alone rewards a homography that shrinks the pitch into a
    corner; recall alone rewards one that paints lines everywhere. F1 of the two.

    `quick` drops the recall half and coarsens the model, for the first pass
    over thousands of naming hypotheses.
    """
    if not sane_H(H, ctx["probe"]):
        return -1.0
    wid, hgt, reg = ctx["wid"], ctx["hgt"], ctx["reg"]
    model = MODEL[::8] if quick else MODEL
    try:
        proj = apply_H(np.linalg.inv(H), model)
    except np.linalg.LinAlgError:
        return -1.0
    inside = (np.isfinite(proj).all(1) & (proj[:, 0] >= 0) & (proj[:, 0] < wid)
              & (proj[:, 1] >= 0) & (proj[:, 1] < hgt))
    p = proj[inside].astype(int)
    if len(p) < (10 if quick else 80):
        return -1.0
    vis = reg[p[:, 1], p[:, 0]] > 0
    if vis.sum() < (8 if quick else 60):
        return -1.0
    prec = float((ctx["mask_dil"][p[vis, 1], p[vis, 0]] > 0).mean())
    if quick or len(ctx["line_pts"]) < 50:
        return prec
    q = apply_H(H, ctx["line_pts"])
    d, _ = MODEL_TREE.query(q, distance_upper_bound=2.0)
    rec = float(np.isfinite(d).mean())
    return 2 * prec * rec / (prec + rec + 1e-9)


def refine_H(H, line_pts: np.ndarray, tol0: float = 2.0):
    """ICP of the detected line pixels onto the pitch model, in meters."""
    best, rms, used = H, None, 0
    for tol in (tol0, tol0 * 0.6, tol0 * 0.35, tol0 * 0.25):
        q = apply_H(best, line_pts)
        d, idx = MODEL_TREE.query(q, distance_upper_bound=tol)
        ok = np.isfinite(d)
        if ok.sum() < 50:
            break
        Hn, _ = cv2.findHomography(line_pts[ok], MODEL[idx[ok]], cv2.RANSAC, tol * 0.5)
        if Hn is None or not np.isfinite(Hn).all():
            break
        Hn = Hn / Hn[2, 2]
        qq = apply_H(Hn, line_pts)
        dd, _ = MODEL_TREE.query(qq, distance_upper_bound=tol)
        good = np.isfinite(dd)
        if good.sum() < 50:
            break
        best = Hn
        rms = float(np.sqrt((dd[good] ** 2).mean()))
        used = int(good.sum())
    return best, rms, used


def order_pencil(lines, mem) -> list[int]:
    """Sort a pencil across the image. Members of one pencil only meet at their
    vanishing point, so their midpoints are ordered along the common normal."""
    d = np.zeros(2)
    for k in mem:
        e = lines[k]["p1"] - lines[k]["p0"]
        e = e / (np.linalg.norm(e) + 1e-12)
        d += e if d @ e >= 0 else -e
    d = d / (np.linalg.norm(d) + 1e-12)
    n = np.array([-d[1], d[0]])
    return sorted(mem, key=lambda k: ((lines[k]["p0"] + lines[k]["p1"]) / 2) @ n)


def hypotheses_grid(lines, fams, probe):
    """Name >=2 lines in each pencil and intersect them. Order is the only real
    constraint available: painted lines do not cross, so their names must run
    monotonically across the image."""
    out = []
    if len(fams) < 2:
        return out
    for a, b in ((0, 1), (1, 0)):
        # pencil a is named with pitch x, pencil b with pitch y (then swapped)
        ma = order_pencil(lines, fams[a]["members"][:4])
        mb = order_pencil(lines, fams[b]["members"][:4])
        if len(ma) < 2 or len(mb) < 2:
            continue
        cross = np.full((len(ma), len(mb), 2), np.nan)
        for i, ka in enumerate(ma):
            for j, kb in enumerate(mb):
                p = np.cross(lines[ka]["l"], lines[kb]["l"])
                if abs(p[2]) > 1e-9:
                    cross[i, j] = hom(p)
        if not np.isfinite(cross).all():
            continue
        for xs in itertools.combinations(X_LINES, len(ma)):
            for xr in (xs, xs[::-1]):
                for ys in itertools.combinations(Y_LINES, len(mb)):
                    for yr in (ys, ys[::-1]):
                        src = cross.reshape(-1, 2)
                        dst = np.array([(xv, yv) for xv in xr for yv in yr], float)
                        H, _ = cv2.findHomography(src, dst, 0)
                        if H is None or not sane_H(H, probe):
                            continue
                        out.append((H / H[2, 2], "grid"))
    return out


def hypotheses_circle(lines, ell, probe):
    """Centre circle + the halfway line + one touchline.

    The pole of the halfway line with respect to the imaged circle is the
    vanishing point of the pitch's length direction (the halfway line is the
    diameter conjugate to it). That fixes one point of the horizon. Three known
    points on the imaged halfway line — where it meets the touchline (y=0 or 68)
    and where it cuts the circle (y=34±9.15) — determine the 1-D projective map
    along it, hence the second horizon point at y=∞, hence the two points where
    the circle is tangent to the length direction, at (52.5±9.15, 34). Five
    correspondences, four of them in general position.
    """
    out = []
    if ell is None:
        return out
    C = ell["C"]
    Ci = np.linalg.inv(C)
    ec = np.array(ell["e"][0])
    maj = max(ell["e"][1]) / 2
    R = CENTRE_CIRCLE_R
    cy = PITCH_WIDTH / 2
    halfway = [k for k, l in enumerate(lines)
               if abs(l["l"] @ [ec[0], ec[1], 1.0]) < 0.20 * maj]
    for kh in halfway:
        lh = lines[kh]["l"]
        ix = line_conic_pts(C, lh)
        if ix is None:
            continue
        A, B = hom(ix[0]), hom(ix[1])
        vlen = Ci @ lh
        if abs(vlen[2]) < 1e-12:
            vlen = vlen / (np.linalg.norm(vlen[:2]) + 1e-12)
        for kt, ln in enumerate(lines):
            if kt == kh:
                continue
            # a touchline runs along the pitch, so it must point at the length
            # vanishing point the circle just handed us.
            if not _through(vlen, ln, tol_deg=4.0):
                continue
            T3 = np.cross(lh, ln["l"])
            if abs(T3[2]) < 1e-9:
                continue
            T = hom(T3)
            d = B - A
            nd = np.linalg.norm(d)
            if nd < 1e-6:
                continue
            d = d / nd
            tA, tB, tT = 0.0, float((B - A) @ d), float((T - A) @ d)
            near_A = abs(tT - tA) < abs(tT - tB)
            hints = ([ln["y_hint"]] if ln.get("y_hint") is not None
                     else [0.0, PITCH_WIDTH])
            for ytouch in hints:
                # the circle crossing nearer the touchline is the one on its side
                near_y = (cy - R) if ytouch < cy else (cy + R)
                far_y = (cy + R) if ytouch < cy else (cy - R)
                yA, yB = (near_y, far_y) if near_A else (far_y, near_y)
                Y = np.array([ytouch, yA, yB])
                Tt = np.array([tT, tA, tB])
                M = np.stack([Y, np.ones(3), -Tt * Y], 1)
                try:
                    a, b, c = np.linalg.solve(M, Tt)   # t = (a y + b)/(c y + 1)
                except np.linalg.LinAlgError:
                    continue
                if abs(c) < 1e-12:
                    continue
                vwid = A + d * (a / c)                 # image of y = infinity
                tang = line_conic_pts(C, C @ np.array([vwid[0], vwid[1], 1.0]))
                if tang is None:
                    continue
                P1, P2 = hom(tang[0]), hom(tang[1])
                src = np.array([T, A, B, P1, P2])
                for flip in (False, True):
                    x1, x2 = ((PITCH_LENGTH / 2 - R, PITCH_LENGTH / 2 + R) if not flip
                              else (PITCH_LENGTH / 2 + R, PITCH_LENGTH / 2 - R))
                    dst = np.array([(PITCH_LENGTH / 2, ytouch),
                                    (PITCH_LENGTH / 2, yA), (PITCH_LENGTH / 2, yB),
                                    (x1, cy), (x2, cy)], float)
                    H, _ = cv2.findHomography(src, dst, 0)
                    if H is None or not sane_H(H, probe):
                        continue
                    out.append((H / H[2, 2], "circle"))
    return out


def canonical_H(H, wid: int, hgt: int):
    """Put a lines-route homography in the house orientation.

    Which goal is x=0 and which touchline is y=0 are naming choices, and the
    pitch model is symmetric under both, so no amount of paint can decide them.
    config.py fixes them: y=0 is the far touchline (higher in the frame, since
    the camera looks across the pitch), and pitch x is taken to increase with
    image x. Both reflections map the model onto itself, so canonicalising costs
    nothing and makes the output reproducible.
    """
    H = np.asarray(H, float)
    p = apply_H(H, np.array([[wid * 0.3, hgt * 0.7], [wid * 0.7, hgt * 0.7],
                             [wid * 0.5, hgt * 0.55], [wid * 0.5, hgt * 0.9]]))
    if p[1, 0] < p[0, 0]:
        H = np.array([[-1.0, 0, PITCH_LENGTH], [0, 1.0, 0], [0, 0, 1.0]]) @ H
    if p[3, 1] < p[2, 1]:
        H = np.array([[1.0, 0, 0], [0, -1.0, PITCH_WIDTH], [0, 0, 1.0]]) @ H
    return H / H[2, 2]


def calibrate_frame(img: np.ndarray, debug: bool = False) -> dict:
    """Everything the lines route can say about one frame."""
    hgt, wid = img.shape[:2]
    res = {"lines": 0, "ellipse": False, "families": 0, "H": None, "score": -1.0,
           "rms_m": None, "points": 0, "inliers": 0, "note": ""}
    reg, grass = pitch_region(img)
    if reg is None:
        res["note"] = "no dominant grass region"
        return res
    m = line_pixels(img, reg)
    lines, pts, used = find_lines(m, wid)
    resid = np.zeros(m.shape, np.uint8)
    rp = pts[~used].astype(int)
    if len(rp):
        resid[rp[:, 1], rp[:, 0]] = 1
    ell = find_ellipse(m, resid, wid, hgt)
    for top in (True, False):
        b = boundary_line(reg, m, wid, hgt, top)
        # Only a boundary that found real paint is a touchline. The bare grass
        # edge sits a metre or three outside it, and naming it y=0 would bake
        # that run-off into every position the pipeline reports.
        if b is None or b["src"] != "paint":
            continue
        if not any(abs(b["l"][:2] @ q["l"][:2]) > np.cos(np.radians(3.0))
                   and abs(b["l"] @ [(q["p0"][0] + q["p1"][0]) / 2,
                                     (q["p0"][1] + q["p1"][1]) / 2, 1.0]) < 14
                   for q in lines):
            lines.append(b)
    fams = vanishing_families(lines)
    res.update(lines=len(lines), ellipse=ell is not None, families=len(fams),
               region=float(reg.mean()), line_px=int(m.sum()))

    probe = probe_points(reg)
    cands = (hypotheses_grid(lines, fams, probe)
             + hypotheses_circle(lines, ell, probe))
    if not cands:
        res["note"] = (f"{len(lines)} straight line(s), "
                       f"{'a' if ell else 'no'} centre-circle ellipse, "
                       f"{len(fams)} vanishing direction(s) — not enough named "
                       "structure to solve for a homography")
        return res
    ctx = {"reg": reg, "wid": wid, "hgt": hgt, "probe": probe,
           "mask_dil": cv2.dilate(m, np.ones((7, 7), np.uint8)),
           "line_pts": pts[::3] if len(pts) > 6000 else pts}
    lp = ctx["line_pts"]
    # coarse pass over every naming, then the full F1 on the survivors: the grid
    # route can put thousands of hypotheses on the table.
    quick = sorted(((score_H(H, ctx, quick=True), i) for i, (H, _) in enumerate(cands)),
                   key=lambda s: -s[0])[:40]
    scored = [(score_H(cands[i][0], ctx), cands[i][0], cands[i][1])
              for q, i in quick if q > 0]
    scored.sort(key=lambda s: -s[0])
    if not scored or scored[0][0] <= 0:
        res["note"] = f"{len(cands)} hypotheses, none consistent with the paint"
        return res
    sc, H, kind = scored[0]
    H2, rms, nused = refine_H(H, lp)
    sc2 = score_H(H2, ctx)
    if sc2 >= sc and rms is not None:
        H, sc = H2, sc2
    else:
        _, rms, nused = refine_H(H, lp)
    H = canonical_H(H, wid, hgt)

    # The pitch model is invariant under reflection in the halfway line and in
    # the y=34 line, so a naming and its mirror score identically. Canonical
    # orientation collapses those four; anything still tied is a genuinely
    # different reading of the paint and the caller is told about it.
    ties = 0
    ref = apply_H(H, probe)
    for s, Hc, _ in scored[1:]:
        if s < sc * 0.98:
            break
        if np.median(np.linalg.norm(apply_H(canonical_H(Hc, wid, hgt), probe) - ref,
                                    axis=1)) > 3.0:
            ties += 1
    res.update(H=H, score=float(sc), rms_m=rms, points=int(len(lp)),
               inliers=int(nused), kind=kind, n_hypotheses=len(cands), ties=ties)
    if debug:
        res["_dbg"] = (reg, m, lines, ell)
    return res


def to_reference(H, pan: dict | None, i: int):
    """Move a homography fitted in frame i's pixels to reference-frame pixels."""
    if pan is None or i == 0 or H is None:
        return H
    d = pan_at(pan, i)
    H = np.asarray(H) @ np.array([[1.0, 0.0, d[0]], [0.0, 1.0, d[1]], [0.0, 0.0, 1.0]])
    return H / H[2, 2]


def fit_from_lines(frames: list[Path], pan: dict | None, n_try: int,
                   debug_path: Path | None) -> dict:
    n = len(frames)
    idx = sorted({0, *(int(round(k * (n - 1) / max(1, n_try - 1)))
                       for k in range(n_try))})
    best = None
    tried, solved = [], []
    for i in idx:
        img = cv2.imread(str(frames[i]))
        if img is None:
            continue
        r = calibrate_frame(img, debug=debug_path is not None)
        tried.append({"frame": i, "lines": r["lines"], "ellipse": r["ellipse"],
                      "families": r["families"], "score": round(r["score"], 3),
                      "rms_m": None if r["rms_m"] is None else round(r["rms_m"], 3)})
        print(f"{TAG}   frame {i:5d}: {r['lines']} lines, "
              f"{'circle' if r['ellipse'] else 'no circle'}, "
              f"{r['families']} vanishing dir, score {r['score']:.2f}"
              + ("" if r["H"] is not None else f" — {r['note']}"))
        if r["H"] is None:
            continue
        solved.append((i, to_reference(r["H"], pan, i)))
        if best is None or r["score"] > best[1]["score"]:
            best = (i, r, img)
    if best is None:
        return {"ok": False, "tried": tried,
                "note": "the lines route found no solvable frame; the best had "
                        f"{max((t['lines'] for t in tried), default=0)} named "
                        "straight lines. Downstream stages must fall back to "
                        "image-space metrics."}
    i, r, img = best
    H = to_reference(r["H"], pan, i)

    # Frames solved independently must agree once they are all expressed in
    # reference pixels. A naming that fits one oblique view and nothing else is
    # the failure mode that matters here: it looks confident and is wrong.
    hgt, wid = img.shape[:2]
    gx, gy = np.meshgrid(np.linspace(0.05, 0.95, 12) * wid,
                         np.linspace(0.35, 0.98, 8) * hgt)
    grid = np.stack([gx.ravel(), gy.ravel()], 1)
    ref = apply_H(H, grid)
    disagree = []
    for j, Hj in solved:
        if j == i:
            continue
        disagree.append(float(np.median(np.linalg.norm(apply_H(Hj, grid) - ref, axis=1))))
    agree = sum(dd <= 3.0 for dd in disagree)
    if not disagree:
        conf = "unconfirmed"
    elif agree >= max(1, len(disagree) // 2):
        conf = "confirmed"
    else:
        conf = "disputed"
    if debug_path is not None and "_dbg" in r:
        reg, m, lines, ell = r["_dbg"]
        vis = img.copy()
        vis[m > 0] = (0, 0, 255)
        vis[reg == 0] = (vis[reg == 0] * 0.45).astype(np.uint8)
        for l in lines:
            cv2.line(vis, tuple(np.int32(l["p0"])), tuple(np.int32(l["p1"])),
                     (255, 255, 0), 2)
        if ell is not None:
            cv2.ellipse(vis, ell["e"], (0, 255, 0), 2)
        proj = apply_H(np.linalg.inv(r["H"]), MODEL)
        for x, y in proj.astype(int):
            if 0 <= x < img.shape[1] and 0 <= y < img.shape[0]:
                cv2.circle(vis, (x, y), 1, (36, 74, 163), -1)
        cv2.imwrite(str(debug_path), vis)
    note = (f"homography from named pitch lines ({r.get('kind')} construction, "
            f"analysis frame {i}"
            + (", moved to reference-frame pixels through `pan`" if i else "")
            + f"), model support {r['score']:.2f}, {conf}. rms_m is the "
            "self-consistency of the fit against the pitch model, not an "
            "independent check. The pitch is symmetric about both its axes, so "
            "which goal is x=0 and which touchline is y=0 cannot be read off the "
            "paint; they follow the config convention (y=0 is the far touchline, "
            "pitch x increases with image x), which need not agree with an "
            "external annotation's choice.")
    if conf == "disputed":
        note += (f" {len(disagree)} other frame(s) solved to a different pitch "
                 f"(median disagreement {np.median(disagree):.0f} m). Either the "
                 "paint does not pin the naming down, or the camera moves by more "
                 "than `pan` can carry between frames; from one frame the two look "
                 "the same. Treat H as a hypothesis over the frames near "
                 f"{i}, not a calibration for the clip.")
    elif conf == "confirmed":
        note += (f" {agree} of {len(disagree)} independently solved frame(s) "
                 "agree within 3 m.")
    if r.get("ties"):
        note += (f" {r['ties']} materially different naming(s) of the same lines "
                 "fit the paint about as well.")
    return {"ok": True, "H": H, "frame": i, "score": r["score"],
            "rms_m": r["rms_m"], "points": r["points"], "inliers": r["inliers"],
            "kind": r.get("kind"), "ties": r.get("ties", 0), "tried": tried,
            "confidence": conf, "solved": len(solved),
            "disagreement_m": [round(x, 2) for x in disagree], "note": note}


# ---------------------------------------------------------------------------
# attack direction


def attack_from_truth(truth: dict) -> tuple[dict, str] | tuple[None, str]:
    keep = {}
    for o in truth.get("objects", []):
        team = o.get("team")
        if team not in ("left", "right"):
            continue
        xs = [p[0] for p in o["pitch"] if p]
        if not xs:
            continue
        role = o.get("role")
        keep.setdefault(team, {"gk": [], "all": []})
        keep[team]["all"] += xs
        if role == "goalkeeper":
            keep[team]["gk"] += xs
    if not keep:
        return None, ""
    mid = PITCH_LENGTH / 2
    out, src = {}, ""
    gks = {t: float(np.mean(v["gk"])) for t, v in keep.items() if v["gk"]}
    if gks:
        src = "goalkeeper mean x"
        for t, x in gks.items():
            out[t] = 1 if x < mid else -1
    else:
        src = "team mean x (no goalkeeper in the truth)"
        means = {t: float(np.mean(v["all"])) for t, v in keep.items()}
        lo = min(means, key=means.get)
        for t in means:
            out[t] = 1 if t == lo else -1
    for t in ("left", "right"):
        if t not in out:
            other = "right" if t == "left" else "left"
            out[t] = -out[other] if other in out else 0
    return {"left": int(out["left"]), "right": int(out["right"])}, src


def attack_from_colour(frames: list[Path], H, n_try: int = 5):
    """Two kit clusters; the one whose mean pitch x is smaller defends the
    left goal, and therefore attacks toward increasing x."""
    n = len(frames)
    idx = sorted({int(round(k * (n - 1) / max(1, n_try - 1))) for k in range(n_try)})
    feats, pos, from_frame = [], [], []
    for i in idx:
        img = cv2.imread(str(frames[i]))
        if img is None:
            continue
        reg, grass = pitch_region(img)
        if reg is None:
            continue
        blobs = ((reg > 0) & (grass == 0)).astype(np.uint8)
        blobs = cv2.morphologyEx(blobs, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        ncc, lab, st, cent = cv2.connectedComponentsWithStats(blobs, 8)
        lab_img = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
        for k in range(1, ncc):
            x, y, w, h, area = st[k]
            if area < 150 or area > 40000 or h < 12 or not (0.9 < h / max(w, 1) < 6):
                continue
            torso = lab_img[y:y + max(1, int(h * 0.45)), x:x + w]
            sel = lab[y:y + max(1, int(h * 0.45)), x:x + w] == k
            if sel.sum() < 30:
                continue
            feats.append(np.median(torso[sel], axis=0))
            pos.append((x + w / 2.0, y + h))
            from_frame.append(i)
    if len(feats) < 12:
        return None, "too few player blobs to cluster kits"
    F = np.array(feats, np.float32)
    P = np.array(pos, np.float64)
    FR = np.array(from_frame)
    K = 3 if len(F) >= 30 else 2
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    _, labels, centres = cv2.kmeans(F, K, None, crit, 8, cv2.KMEANS_PP_CENTERS)
    labels = labels.ravel()
    sizes = np.bincount(labels, minlength=K)
    two = np.argsort(-sizes)[:2]
    if sizes[two].min() < 4:
        return None, "kit clustering did not find two populated teams"
    if H is not None:
        axis = apply_H(H, P)[:, 0]
        src = "mean pitch x of the two kit clusters"
    else:
        axis = P[:, 0]
        src = "mean image x of the two kit clusters (no homography)"
    # Compare the two teams within each frame and vote. A single homography
    # drifts as the camera moves, but both teams drift together, so the sign of
    # the difference survives what the absolute value does not.
    vote = 0.0
    mx = [[], []]
    for i in idx:
        sel = FR == i
        a = axis[sel & (labels == two[0])]
        b = axis[sel & (labels == two[1])]
        if len(a) < 2 or len(b) < 2:
            continue
        mx[0].append(float(np.mean(a)))
        mx[1].append(float(np.mean(b)))
        vote += min(len(a), len(b)) * np.sign(np.mean(a) - np.mean(b))
    if not mx[0]:
        mx = [[float(np.mean(axis[labels == c]))] for c in two]
        vote = np.sign(mx[0][0] - mx[1][0])
    mx = [float(np.mean(v)) for v in mx]
    lo, hi = (0, 1) if vote <= 0 else (1, 0)

    def hexof(c):
        bgr = cv2.cvtColor(np.uint8([[centres[c]]]), cv2.COLOR_LAB2BGR)[0, 0]
        return "#%02x%02x%02x" % (int(bgr[2]), int(bgr[1]), int(bgr[0]))

    return ({"left": 1, "right": -1},
            {"src": src,
             "kit_hint": {"left": hexof(two[lo]), "right": hexof(two[hi])},
             "mean_x": {"left": round(mx[lo], 1), "right": round(mx[hi], 1)}})


# ---------------------------------------------------------------------------
# driver


def calibrate(entry: dict, args) -> dict:
    vid = entry["vid"]
    wd = work_dir(vid)
    frames = sorted((wd / "frames").glob("f_*.jpg"))
    if not frames:
        raise SystemExit(f"{TAG} {vid}: no analysis frames — run stage00_ingest.py")
    an = entry["analysis"]
    wid, hgt = an["width"], an["height"]
    out_path = wd / "calib.json"

    pan = None
    if not args.no_pan:
        pan = estimate_pan(frames, tuple(args.pan_band))

    truth_path = Path(entry["truth"]) if entry.get("truth") else TRUTH_DIR / f"{vid}.json"
    if not truth_path.is_absolute():
        truth_path = Path(__file__).resolve().parent.parent / truth_path
    truth = None
    if args.method in ("auto", "truth"):
        if truth_path.exists():
            truth = json.loads(truth_path.read_text())
        elif args.method == "truth":
            print(f"{TAG}   --method truth asked for, but {truth_path} does not "
                  "exist; falling back to the lines route")

    diag = {"pan_convention": "p_reference = p_frame_i - (pan.dx[i], pan.dy[i])",
            "frames": len(frames)}
    if pan is not None:
        diag["pan_max_px"] = [round(max(map(abs, pan["dx"])), 1),
                              round(max(map(abs, pan["dy"])), 1)]
        diag["pan_resp_mean"] = round(float(np.mean(pan["resp"])), 3)
        diag["pan_band"] = list(args.pan_band)

    method, H, rms, inliers, points, note = None, None, None, 0, 0, None

    if truth is not None:
        tp = truth.get("pitch")
        if tp and (abs(tp[0] - PITCH_LENGTH) > 0.5 or abs(tp[1] - PITCH_WIDTH) > 0.5):
            # the truth's meters are the meters we inherit; say so rather than
            # quietly stretching them onto our model
            diag["truth_pitch"] = tp
            print(f"{TAG}   ground truth uses a {tp[0]}x{tp[1]} m pitch, config "
                  f"says {PITCH_LENGTH}x{PITCH_WIDTH} — positions follow the truth")
        fit = fit_from_truth(truth, entry, pan, args.thresh)
        if fit["ok"]:
            method = "truth-correspondences"
            H = fit["H"]
            rms = fit["rms_m"]
            inliers, points = fit["inliers"], fit["points"]
            for k in ("rms_inlier_m", "median_err_m", "p95_err_m", "frames_seen",
                      "frames_good", "stable_frames", "scale_src_to_analysis"):
                diag[k] = fit[k]
            span = fit["stable_frames"]
            frac = fit["frames_good"] / max(1, fit["frames_seen"])
            diag["stable_fraction"] = round(frac, 3)
            if rms > args.rms_warn:
                secs = (span[1] - span[0] + 1) / an["fps"]
                note = (f"rms_m {rms:.1f} m over all {points} correspondences is "
                        f"above the {args.rms_warn:.1f} m bar: the camera moves by "
                        "more than the translation `pan` can absorb (a pan is a "
                        "rotation, and it induces a homography, not a shift). "
                        f"This single H holds over analysis frames {span[0]}..{span[1]} "
                        f"({secs:.1f}s, {frac*100:.0f}% of frames within "
                        f"{args.rms_warn:.1f} m); outside that window pitch-space "
                        "output is not trustworthy. Median error over all frames "
                        f"is {fit['median_err_m']:.1f} m, inlier rms "
                        f"{fit['rms_inlier_m']:.2f} m over {inliers} points.")
            else:
                note = (f"fitted to {points} truth correspondences, "
                        f"{inliers} inliers within {args.thresh:.2f} m")
        else:
            print(f"{TAG}   truth unusable: {fit['note']}")
            diag["truth_note"] = fit["note"]
            truth = None

    if method is None:
        method = "lines"
        dbg = (wd / "calib_check.jpg") if args.debug else None
        fit = fit_from_lines(frames, pan, args.frames, dbg)
        diag["lines"] = fit.get("tried")
        note = fit["note"]
        if fit["ok"]:
            H = fit["H"]
            rms = fit["rms_m"]
            inliers, points = fit["inliers"], fit["points"]
            diag["lines_frame"] = fit["frame"]
            diag["lines_score"] = round(fit["score"], 3)
            diag["lines_kind"] = fit["kind"]
            diag["lines_ties"] = fit["ties"]
            diag["lines_confidence"] = fit["confidence"]
            diag["lines_disagreement_m"] = fit["disagreement_m"]
            if rms is not None and rms > args.rms_warn:
                note += (f" The model residual {rms:.1f} m is above the "
                         f"{args.rms_warn:.1f} m bar — treat this H as a hint.")

    # -- attack ----------------------------------------------------------
    attack, asrc = None, None
    if truth is not None:
        attack, asrc = attack_from_truth(truth)
    if attack is None:
        got, info = attack_from_colour(frames, H, args.frames)
        if got is not None:
            attack, asrc = got, info["src"]
            diag["kit_hint"] = info["kit_hint"]
            diag["attack_mean_x"] = info["mean_x"]
            diag["attack_labels"] = ("team labels are assigned here, not read: "
                                     "'left' is the cluster nearer x=0, which "
                                     "therefore defends the left goal")
        else:
            attack, asrc = {"left": 1, "right": -1}, f"convention ({info})"
    diag["attack_src"] = asrc

    Hl = None if H is None else [[float(v) for v in row] for row in np.asarray(H)]
    Hi = None
    if H is not None:
        try:
            inv = np.linalg.inv(np.asarray(H, float))
            inv = inv / inv[2, 2]
            Hi = [[float(v) for v in row] for row in inv]
        except np.linalg.LinAlgError:
            Hi = None

    out = {
        "vid": vid,
        "method": method,
        "H": Hl,
        "H_inv": Hi,
        "rms_m": None if rms is None else round(float(rms), 4),
        "inliers": int(inliers),
        "points": int(points),
        "pitch": [PITCH_LENGTH, PITCH_WIDTH],
        "frame_size": [int(wid), int(hgt)],
        "attack": attack,
        "pan": (None if pan is None
                else {"dx": pan["dx"], "dy": pan["dy"]}),
        "note": note,
        "diag": diag,
    }
    out_path.write_text(json.dumps(out, indent=1))
    return out


def input_mtime(vid: str, wd: Path) -> float:
    """Newest thing this stage reads: the decoded frames and the ground truth."""
    fdir = wd / "frames"
    truth = TRUTH_DIR / f"{vid}.json"
    return max(fdir.stat().st_mtime if fdir.exists() else 0.0,
               truth.stat().st_mtime if truth.exists() else 0.0)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vids", nargs="*", help="video ids; default every registered video")
    ap.add_argument("--redo", action="store_true", help="recompute even if up to date")
    ap.add_argument("--no-pan", action="store_true",
                    help="skip per-frame camera-motion estimation")
    ap.add_argument("--pan-band", nargs=4, type=float, default=list(PAN_BAND),
                    metavar=("Y0", "Y1", "X0", "X1"),
                    help="phase-correlation window as frame fractions")
    ap.add_argument("--method", choices=["auto", "truth", "lines"], default="auto",
                    help="auto uses ground truth when present")
    ap.add_argument("--thresh", type=float, default=TRUTH_INLIER_M,
                    help="RANSAC inlier band in meters (truth route)")
    ap.add_argument("--rms-warn", type=float, default=RMS_WARN_M,
                    help="flag the fit above this reprojection RMS, in meters")
    ap.add_argument("--frames", type=int, default=5,
                    help="frames sampled by the lines route and kit clustering")
    ap.add_argument("--debug", action="store_true",
                    help="also write calib_check.jpg for the lines route")
    args = ap.parse_args()

    reg = load_registry()
    entries = [v for v in reg["videos"]
               if not args.vids or v["vid"] in args.vids]
    unknown = set(args.vids) - {v["vid"] for v in reg["videos"]}
    if unknown:
        raise SystemExit(f"{TAG} not registered: {sorted(unknown)} — run stage00_ingest.py")
    if not entries:
        raise SystemExit(f"{TAG} registry is empty — run stage00_ingest.py")

    failed = []
    for entry in entries:
        vid = entry["vid"]
        wd = work_dir(vid)
        out = wd / "calib.json"
        if out.exists() and not args.redo and out.stat().st_mtime >= input_mtime(vid, wd):
            d = json.loads(out.read_text())
            # a forced --method is a different question, so it re-asks
            if args.method == "auto" or d["method"].startswith(args.method):
                print(f"{TAG} {vid}: cached ({d['method']}, rms "
                      f"{d['rms_m'] if d['rms_m'] is not None else 'n/a'})")
                continue
        print(f"{TAG} {vid}")
        try:
            r = calibrate(entry, args)
        except (SystemExit, Exception) as exc:
            # one video without frames, or one unsolvable clip, must not stop
            # the batch — and must not be reported as a success either.
            print(f"{TAG} {vid} FAILED: {type(exc).__name__}: {exc}", flush=True)
            failed.append(vid)
            continue
        rms = "n/a" if r["rms_m"] is None else f"{r['rms_m']:.2f} m"
        print(f"{TAG}   method {r['method']}, H "
              f"{'null' if r['H'] is None else 'fitted'}, rms {rms}, "
              f"{r['inliers']}/{r['points']} inliers, "
              f"attack {r['attack']} ({r['diag']['attack_src']})")
        if r["note"]:
            print(f"{TAG}   note: {r['note']}")
    if failed:
        print(f"{TAG} FAILED on {len(failed)} video(s): {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
