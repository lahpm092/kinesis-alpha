#!/usr/bin/env python
"""Stage 06 — the measurement engine.

Turns one video's tracks, identities, poses and calibration into a value for
every metric in `pipeline/schema.py`, per track, and writes

    data/work/<vid>/observations.json   the numbers a fund prices players on
    data/work/<vid>/biomech.npz         the per-frame joint angles behind them

Nothing here pools, imputes or borrows. A metric this video cannot support for
a track is written as `null` with `n: 0`; the cohort substitutions happen in
stage07, where they can be labelled `src: "pooled"` and argued with. `n` is the
denominator behind each value — frames for a rate or an average over time,
events for a per-event average — so stage07's weighted pooling is correct
without knowing how any single number was made.

Conventions this stage commits to
    * speed / accel / heading are read from tracks.npz. Stage 04 already
      resampled and smoothed them; re-differentiating pitch positions here
      would double-count the smoothing and inflate distance.
    * per-90 metrics are the raw quantity times 5400 / the time actually
      measured over — integrated segment time for distance, co-observed
      player-and-ball time for the ball metrics — never the bare track length.
    * the pose series is read at whatever cadence stage03 wrote it: filters and
      derivatives use that rate, and `source.pose_hz` records it because peak
      angular velocities attenuate as the cadence drops.
    * "running" means smoothed speed above --run-ms (4 m/s by default). Every
      biomechanical number is measured inside running epochs: a walking
      player's knee ROM is not comparable to a sprinting one's, and pooling the
      two would make the metric a proxy for how much of the clip they jogged.
    * attacking direction comes from calib.attack, so both teams are measured
      toward THEIR opponent's goal.
    * ground truth is NOT used here. ARTIFACTS.md gives truth exactly two jobs
      (fit the calibration in stage01, score us in stage09); it reaches this
      stage only through calib.method, which is recorded in `source`.

    python pipeline/stage06_observe.py
    python pipeline/stage06_observe.py SNGS-021 --redo
    python pipeline/stage06_observe.py --run-ms 3.5
"""
from __future__ import annotations

import argparse
import json
import sys
import warnings
from pathlib import Path

import numpy as np
from scipy.signal import butter, filtfilt, savgol_filter
from scipy.spatial import Voronoi

sys.path.insert(0, str(Path(__file__).parent))
from config import (ACCEL_EVENT, FPS_ANALYSIS, HSR_MS, JOINT_CHAINS, KP,
                    KP_CONF_MIN, MAX_PLAUSIBLE_SPEED, MIN_TRACK_SECONDS,
                    PITCH_LENGTH, PITCH_WIDTH, SPRINT_MS, load_registry,
                    work_dir)
from schema import METRIC_BY_KEY, METRICS

# --- thresholds this stage owns (the shared ones live in config) ------------
RUN_MS = 4.0                 # the "is running" gate for biomech + turn metrics
MAX_PLAUSIBLE_ACCEL = 12.0   # |m/s^2|; above this it is the tracker, not a human
ACCEL_RELEASE = 0.5          # an accel event must fall back below 0.5x before re-arming
SPRINT_MIN_S = 0.4           # Reche-Soto: an excursion shorter than this is a stride
GAP_MAX_S = 0.4              # time hole a kinematic segment may bridge
POSSESSION_M = 2.0           # closest player inside this radius owns the ball
PASS_MS = 4.0                # ball speed separating a pass from a lost touch
MIN_PASS_M = 1.5             # a ball that travels less than this went nowhere
POSS_MERGE_S = 0.32          # loose-ball flicker shorter than this rejoins a possession
MIN_POSS_SAMPLES = 2         # 1-frame proximity is usually the ball flying past
MIN_RUN_SAMPLES = 8          # ~0.6 s of running before a biomech number means anything
MIN_FFT_SAMPLES = 16         # ~1.3 s: three stride cycles at 12.5 Hz
NFFT = 128
STRIDE_BAND = (0.7, 3.6)     # Hz — plausible single-leg knee-cycle rate
ANGLE_LP_HZ = 4.0            # joint-angle low-pass
YAW_LP_HZ = 2.0              # head-yaw low-pass
SCAN_FLOOR = 0.25            # yaw-proxy units/s below which a wobble is not a scan
MIN_YAW_SAMPLES = 20
MAX_INTERP = 5               # frames of pose dropout we bridge before smoothing
MAX_TURN_DEG = 90.0          # per-sample heading jump above this is a track swap
SERIES_TARGET = 200          # decimated series length for the profile UI
VORONOI_MAX_FRAMES = 2500    # Voronoi is per-frame work; sample long videos

CHAINS = list(JOINT_CHAINS)  # stable column order for biomech.npz
DECIMALS = {k: (int(m.fmt[1]) if len(m.fmt) > 1 and m.fmt[1].isdigit() else 2)
            for k, m in METRIC_BY_KEY.items()}


# ---------------------------------------------------------------------------
# small numeric helpers


def _mask_runs(mask) -> list[tuple[int, int]]:
    """[start, stop) index ranges over which a boolean mask is True."""
    mask = np.asarray(mask, bool)
    if mask.size == 0 or not mask.any():
        return []
    d = np.diff(mask.astype(np.int8))
    starts = (np.flatnonzero(d == 1) + 1).tolist()
    stops = (np.flatnonzero(d == -1) + 1).tolist()
    if mask[0]:
        starts.insert(0, 0)
    if mask[-1]:
        stops.append(int(mask.size))
    return list(zip(starts, stops))


def _blocks(frames, max_step: int) -> list[tuple[int, int]]:
    """[start, stop) index ranges over which `frames` advances by <= max_step.

    Not "steps by exactly one": stage03 is free to pose every second frame, or
    only the frames where the box cleared MIN_BOX_PX. Demanding consecutive
    frame numbers would make every sample its own block on such a series, which
    silently deletes every derivative — no angular velocity, no stride
    frequency, no scan rate — while leaving the position metrics looking fine.
    """
    frames = np.asarray(frames)
    if frames.size == 0:
        return []
    brk = np.flatnonzero(np.diff(frames) > max_step) + 1
    edges = [0, *brk.tolist(), int(frames.size)]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def _step_of(frames) -> int:
    """The series' own sampling stride in frames (1 when densely posed)."""
    if np.size(frames) < 2:
        return 1
    d = np.diff(np.asarray(frames))
    d = d[d > 0]
    return max(1, int(np.median(d))) if d.size else 1


def _pct(a, q) -> tuple[float | None, int]:
    a = np.asarray(a, float)
    a = a[np.isfinite(a)]
    if a.size == 0:
        return None, 0
    return float(np.percentile(a, q)), int(a.size)


def _interp_gaps(x: np.ndarray, max_gap: int) -> tuple[np.ndarray, np.ndarray]:
    """Bridge interior NaN runs no longer than `max_gap`. Returns (filled, was_nan)."""
    x = np.asarray(x, float).copy()
    bad = ~np.isfinite(x)
    if not bad.any() or bad.all():
        return x, bad
    idx = np.arange(x.size)
    good = ~bad
    ref = np.interp(idx, idx[good], x[good])
    for s, e in _mask_runs(bad):
        if s == 0 or e == x.size:       # nothing to interpolate *between*
            continue
        if e - s <= max_gap:
            x[s:e] = ref[s:e]
    return x, bad


def _smooth1d(x: np.ndarray, fps_eff: float, cutoff: float) -> np.ndarray:
    """Zero-lag low-pass — or nothing, when the sample rate cannot support one.

    The `wn >= 0.95` branch matters more than it looks. If poses arrive at
    6.25 Hz and the knee cycles at 2.3 Hz there are 2.7 samples per cycle, and
    a 3-tap moving average at that spacing removes 83% of the amplitude: the
    measured knee ROM comes out at 9 degrees instead of 55. A series already
    band-limited by its own sampling has nothing left to filter out, so we
    return it untouched and let the noise show rather than smooth away the
    signal we came for. Savitzky-Golay covers the too-short-for-filtfilt case
    because it preserves the peaks a moving average flattens.
    """
    wn = cutoff / (0.5 * fps_eff)
    if wn >= 0.95:
        return x
    if x.size <= 12:
        w = x.size if x.size % 2 else x.size - 1
        return x if w < 5 else savgol_filter(x, w, 2)
    b, a = butter(2, wn)
    return filtfilt(b, a, x)


def _smooth_and_rate(x, tvec, fps_eff: float, cutoff: float,
                     unwrap: bool = False,
                     min_len: int = 5) -> tuple[np.ndarray, np.ndarray]:
    """Low-pass a gappy series and central-difference it against real time.

    `tvec` is the sample's own time in seconds and `fps_eff` the series' own
    sampling rate, so a signal posed every second frame differentiates to the
    right deg/s instead of double. Short interior gaps are bridged only so that
    the filter and the difference see a continuous signal; the bridged samples
    are masked back out afterwards, so no interpolated value is ever reported
    as a measurement.
    """
    x = np.asarray(x, float)
    tvec = np.asarray(tvec, float)
    sm = np.full(x.size, np.nan)
    dv = np.full(x.size, np.nan)
    filled, was_nan = _interp_gaps(x, MAX_INTERP)
    for s, e in _mask_runs(np.isfinite(filled)):
        seg = filled[s:e]
        if seg.size < min_len:
            sm[s:e] = seg                # keep the raw angle; no derivative
            continue
        if unwrap:
            seg = np.unwrap(seg, period=360.0)
        seg = _smooth1d(seg, fps_eff, cutoff)
        sm[s:e] = seg
        dv[s:e] = np.gradient(seg, tvec[s:e])
    sm[was_nan] = np.nan
    dv[was_nan] = np.nan
    return sm, dv


def _wrap_deg(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


# ---------------------------------------------------------------------------
# pitch geometry


def _clip_rect(poly, x0, y0, x1, y1):
    """Sutherland-Hodgman clip of a convex polygon to an axis-aligned rect."""
    def clip(pts, inside, inter):
        out = []
        for i in range(len(pts)):
            a, b = pts[i], pts[(i + 1) % len(pts)]
            ia, ib = inside(a), inside(b)
            if ia and ib:
                out.append(b)
            elif ia and not ib:
                out.append(inter(a, b))
            elif ib:
                out.append(inter(a, b))
                out.append(b)
        return out

    p = [tuple(q) for q in poly]
    lerp = lambda a, b, t: (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
    edges = [
        (lambda q: q[0] >= x0, lambda a, b: lerp(a, b, (x0 - a[0]) / (b[0] - a[0]))),
        (lambda q: q[0] <= x1, lambda a, b: lerp(a, b, (x1 - a[0]) / (b[0] - a[0]))),
        (lambda q: q[1] >= y0, lambda a, b: lerp(a, b, (y0 - a[1]) / (b[1] - a[1]))),
        (lambda q: q[1] <= y1, lambda a, b: lerp(a, b, (y1 - a[1]) / (b[1] - a[1]))),
    ]
    for inside, inter in edges:
        if not p:
            return []
        p = clip(p, inside, inter)
    return p


def _poly_area(poly) -> float:
    if len(poly) < 3:
        return 0.0
    a = np.asarray(poly, float)
    x, y = a[:, 0], a[:, 1]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _voronoi_areas(pts: np.ndarray, L: float, W: float) -> np.ndarray | None:
    """Exact Voronoi cell area per point, clipped to the pitch rectangle.

    Mirroring the point set across the four touchlines makes every real cell
    bounded, which is what lets us take a polygon area instead of counting a
    grid. Returns None if qhull cannot triangulate the frame (duplicate or
    collinear positions), in which case the caller drops that frame.
    """
    n = len(pts)
    m = np.vstack([
        pts,
        np.column_stack([pts[:, 0], -pts[:, 1]]),
        np.column_stack([pts[:, 0], 2 * W - pts[:, 1]]),
        np.column_stack([-pts[:, 0], pts[:, 1]]),
        np.column_stack([2 * L - pts[:, 0], pts[:, 1]]),
    ])
    try:
        vor = Voronoi(m)
    except Exception:
        return None
    out = np.zeros(n)
    for i in range(n):
        reg = vor.regions[vor.point_region[i]]
        if not reg or -1 in reg:
            continue
        poly = np.asarray([vor.vertices[k] for k in reg], float)
        # qhull's region order is not guaranteed; the cell is convex, so an
        # angular sort about its centroid always yields the simple polygon.
        c = poly.mean(axis=0)
        poly = poly[np.argsort(np.arctan2(poly[:, 1] - c[1], poly[:, 0] - c[0]))]
        out[i] = _poly_area(_clip_rect(poly, 0.0, 0.0, L, W))
    return out


# ---------------------------------------------------------------------------
# pose -> angles


def _chain_angles(kp: np.ndarray, sc: np.ndarray) -> dict[str, np.ndarray]:
    """Interior angle at B for every A-B-C in JOINT_CHAINS, degrees.

    theta = arccos( (a-b).(c-b) / |a-b||c-b| ), the same normalised dot product
    the KINESIS study and the web goniometer draw. NaN wherever any of the
    three keypoints fell below KP_CONF_MIN — a joint we cannot see does not vote.
    """
    out = {}
    for name, (na, nb, nc) in JOINT_CHAINS.items():
        ia, ib, ic = KP[na], KP[nb], KP[nc]
        ok = ((sc[:, ia] >= KP_CONF_MIN) & (sc[:, ib] >= KP_CONF_MIN)
              & (sc[:, ic] >= KP_CONF_MIN))
        u = kp[:, ia] - kp[:, ib]
        v = kp[:, ic] - kp[:, ib]
        den = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
        good = ok & (den > 1e-6)
        cos = np.divide((u * v).sum(axis=1), den, out=np.zeros(len(kp)),
                        where=den > 1e-6)
        ang = np.degrees(np.arccos(np.clip(cos, -1.0, 1.0)))
        ang[~good] = np.nan
        out[name] = ang
    return out


def _head_yaw(kp: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """Scale-free head-yaw proxy: nose offset from the ear midpoint.

    Signed along the ear axis, so positive is a turn to the player's left in
    image terms, and divided by the nose-neck distance rather than the ear
    separation: the ear separation collapses to zero as the head turns, which
    is precisely when we need the denominator to hold still.
    """
    n, le, re, nk = KP["nose"], KP["l_ear"], KP["r_ear"], KP["neck"]
    ok = ((sc[:, n] >= KP_CONF_MIN) & (sc[:, le] >= KP_CONF_MIN)
          & (sc[:, re] >= KP_CONF_MIN) & (sc[:, nk] >= KP_CONF_MIN))
    axis = kp[:, re] - kp[:, le]
    ear_len = np.linalg.norm(axis, axis=1)
    mid = 0.5 * (kp[:, le] + kp[:, re])
    scale = np.linalg.norm(kp[:, n] - kp[:, nk], axis=1)
    good = ok & (ear_len > 1e-3) & (scale > 1e-3)
    proj = ((kp[:, n] - mid) * axis).sum(axis=1) / np.maximum(ear_len, 1e-9)
    return np.where(good, proj / np.maximum(scale, 1e-9), np.nan)


def _trunk_lean(kp: np.ndarray, sc: np.ndarray) -> np.ndarray:
    """Deviation of the neck-hip axis from image vertical, degrees.

    Distinct from JOINT_CHAINS["trunk"], which is the interior angle at the hip
    between the neck and the left knee. This is a monocular proxy: camera
    perspective adds an apparent lean that we cannot separate without a 3D
    lift, so it is comparable between players in one video and only roughly so
    across videos shot from different heights.
    """
    nk, hp = KP["neck"], KP["hip"]
    ok = (sc[:, nk] >= KP_CONF_MIN) & (sc[:, hp] >= KP_CONF_MIN)
    d = kp[:, nk] - kp[:, hp]
    lean = np.degrees(np.arctan2(np.abs(d[:, 0]), np.abs(d[:, 1]) + 1e-9))
    return np.where(ok, lean, np.nan)


def _stride_freq(signals, run_mask, frames, fps_eff, max_step
                 ) -> tuple[float | None, int]:
    """Dominant frequency of the knee-angle signal inside running epochs.

    Power is accumulated over epochs rather than over one concatenated series:
    joining epochs would introduce step discontinuities that dominate the
    spectrum. At 12.5 Hz analysis a 2.4 Hz knee cycle is only ~5 samples, so
    the band is capped at 0.45*fps_eff and the number is honest to about
    0.4 Hz. A sparser pose series lowers that ceiling, and the metric drops out
    rather than reporting an alias.
    """
    freqs = np.fft.rfftfreq(NFFT, 1.0 / fps_eff)
    power = np.zeros(freqs.size)
    total = 0
    for sig in signals:
        ok = run_mask & np.isfinite(sig)
        for s, e in _mask_runs(ok):
            for a, b in _blocks(frames[s:e], max_step):
                seg = sig[s + a:s + b]
                if seg.size < MIN_FFT_SAMPLES:
                    continue
                w = np.hanning(seg.size)
                sp = np.abs(np.fft.rfft((seg - seg.mean()) * w, NFFT)) ** 2
                power += sp * seg.size
                total += seg.size
    if total < 2 * MIN_FFT_SAMPLES:
        return None, 0
    band = (freqs >= STRIDE_BAND[0]) & (freqs <= min(STRIDE_BAND[1], 0.45 * fps_eff))
    if not band.any() or power[band].max() <= 0:
        return None, 0
    return float(freqs[band][int(np.argmax(power[band]))]), int(total)


def _decimate(arrays: dict[str, np.ndarray], target: int = SERIES_TARGET) -> dict:
    """Block-mean each series down to ~`target` samples on a shared grid."""
    n = max(len(a) for a in arrays.values())
    step = max(1, int(np.ceil(n / target)))
    nb = int(np.ceil(n / step))
    out = {}
    for k, a in arrays.items():
        b = np.full(nb * step, np.nan)
        b[:len(a)] = np.asarray(a, float)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            v = np.nanmean(b.reshape(nb, step), axis=1)
        out[k] = [None if not np.isfinite(x) else round(float(x), 2) for x in v]
    return out


# ---------------------------------------------------------------------------
# one track's answer sheet


class Row:
    """Every metric key, null until something measures it."""

    def __init__(self, track: int, seconds: float):
        self.track = int(track)
        self.seconds = float(seconds)
        self.metrics: dict[str, float | None] = {m.key: None for m in METRICS}
        self.n: dict[str, int] = {m.key: 0 for m in METRICS}

    def put(self, key: str, value, n: int, secs: float | None = None) -> None:
        """`secs` overrides the per-90 denominator.

        A rate must be extrapolated from the time it was actually measured
        over, not from the time the track existed. Distance integrates only
        across trustworthy segments; ball events can only be seen while the
        ball is also tracked. Scaling either by the full track duration would
        quietly report a detector's blind spots as the player standing still —
        and would do it by a different amount in every video.
        """
        if value is None or n <= 0 or not np.isfinite(value):
            return
        value = float(value)
        if METRIC_BY_KEY[key].p90:
            span = self.seconds if secs is None else float(secs)
            if span <= 0:
                return
            value *= 5400.0 / span
        self.metrics[key] = round(value, DECIMALS[key])
        self.n[key] = int(n)

    def as_json(self, series: dict) -> dict:
        return {"track": self.track, "seconds": round(self.seconds, 2),
                "metrics": self.metrics, "n": self.n, "series": series}


# ---------------------------------------------------------------------------
# input loading


def _load_identity(path: Path) -> tuple[dict, dict, dict]:
    """track -> team, track -> role, track -> kind. Empty dicts when absent."""
    if not path.exists():
        return {}, {}, {}
    d = json.loads(path.read_text())
    team, role, kind = {}, {}, {}
    for rec in d.get("tracks", []):
        t = int(rec["track"])
        team[t] = rec.get("team")
        role[t] = rec.get("role") or "player"
        kind[t] = rec.get("kind") or "player"
    return team, role, kind


def _load_calib(path: Path) -> tuple[float, float, dict, str | None]:
    if not path.exists():
        return PITCH_LENGTH, PITCH_WIDTH, {}, None
    d = json.loads(path.read_text())
    pitch = d.get("pitch") or [PITCH_LENGTH, PITCH_WIDTH]
    return float(pitch[0]), float(pitch[1]), (d.get("attack") or {}), d.get("method")


# ---------------------------------------------------------------------------
# the stage


CACHED = "cached"          # observe() succeeded by doing nothing


def observe(vid: str, args) -> dict | str | None:
    """The document, CACHED when the outputs are already current, or None on
    failure. The three cases are distinct because the orchestrator has to tell
    "nothing to do" from "produced nothing"."""
    wd = work_dir(vid)
    p_tracks = wd / "tracks.npz"
    p_ident = wd / "identity.json"
    p_poses = wd / "poses.npz"
    p_calib = wd / "calib.json"
    out_json = wd / "observations.json"
    out_bio = wd / "biomech.npz"

    if not p_tracks.exists():
        print(f"[observe] {vid}: no tracks.npz — run stage04 first")
        return None

    inputs = [p for p in (p_tracks, p_ident, p_poses, p_calib) if p.exists()]
    if (not args.redo and out_json.exists() and out_bio.exists()
            and all(out_json.stat().st_mtime >= p.stat().st_mtime for p in inputs)):
        print(f"[observe] {vid}: up to date (--redo to force)")
        return CACHED

    z = np.load(p_tracks)
    if z["track"].size == 0:
        print(f"[observe] {vid}: tracks.npz is empty — nothing to measure")
        return None
    trk = z["track"].astype(np.int64)
    frm = z["frame"].astype(np.int64)
    tsec = z["t"].astype(np.float64)
    xy = z["xy"].astype(np.float64)
    # A sample at or above MAX_PLAUSIBLE_SPEED is a track swap, not a fast
    # human, so it is dropped rather than clipped: clipping would pile every
    # glitch onto the cap and hand a p99 top speed of exactly the cap to anyone
    # the tracker lost once. The comparison is strict because stage04 may have
    # clipped there already — no real player measures 11.000000 m/s, so a value
    # sitting exactly on the guard is upstream saturation, not a sprint.
    spd = z["speed"].astype(np.float64)
    spd = np.where(np.isfinite(spd) & (spd >= 0) & (spd < MAX_PLAUSIBLE_SPEED),
                   spd, np.nan)
    acc = z["accel"].astype(np.float64)
    hdg = z["heading"].astype(np.float64)
    kind_row = z["kind"].astype(np.int64) if "kind" in z.files else np.zeros(len(trk), np.int64)
    keep_ids = (z["track_ids"].astype(np.int64) if "track_ids" in z.files
                else np.unique(trk))

    order = np.lexsort((frm, trk))
    trk, frm, tsec, xy = trk[order], frm[order], tsec[order], xy[order]
    spd, acc, hdg, kind_row = spd[order], acc[order], hdg[order], kind_row[order]

    L, W, attack, calib_method = _load_calib(p_calib)
    team_of, role_of, kind_of = _load_identity(p_ident)

    # sampling rate: `t` is what the data actually is, the registry is what we
    # asked for. Trust the data and say so when they disagree.
    dt_all = np.diff(tsec)
    dt_all = dt_all[(dt_all > 0) & (trk[1:] == trk[:-1])]
    dt_med = float(np.median(dt_all)) if dt_all.size else 1.0 / FPS_ANALYSIS
    fps = 1.0 / dt_med
    reg_fps = None
    for v in load_registry()["videos"]:
        if v["vid"] == vid:
            reg_fps = float(v["analysis"]["fps"])
    if reg_fps and abs(fps - reg_fps) / reg_fps > 0.05:
        print(f"[observe] {vid}: tracks sampled at {fps:.2f} fps, registry says "
              f"{reg_fps:.2f} — using {fps:.2f}")
    gap_max = max(GAP_MAX_S, 2.5 * dt_med)

    # --- which tracks are what -------------------------------------------
    ball_ids = {int(t) for t in np.unique(trk[kind_row == 1])}
    ball_ids |= {t for t, k in kind_of.items() if k == "ball"}
    ids = [int(t) for t in keep_ids if int(t) not in ball_ids]
    ids.sort()
    if not ids:
        print(f"[observe] {vid}: no player tracks survived stage04")
        return None
    col = {t: i for i, t in enumerate(ids)}
    K = len(ids)
    F = int(frm.max()) + 1

    teams = np.array([team_of.get(t) for t in ids], dtype=object)
    roles = np.array([role_of.get(t, "player") for t in ids], dtype=object)
    on_pitch = roles != "referee"          # referees own no space and press no one

    # --- dense (frame, track) position/speed grids ------------------------
    X = np.full((F, K), np.nan, np.float32)
    Y = np.full((F, K), np.nan, np.float32)
    SP = np.full((F, K), np.nan, np.float32)
    ids_arr = np.asarray(ids, np.int64)
    keep = np.isin(trk, ids_arr)
    ci = np.searchsorted(ids_arr, trk[keep])      # ids_arr is sorted
    fi = frm[keep]
    X[fi, ci] = xy[keep, 0]
    Y[fi, ci] = xy[keep, 1]
    SP[fi, ci] = spd[keep]

    # --- per-track row slices --------------------------------------------
    slices: dict[int, slice] = {}
    bounds = np.flatnonzero(np.r_[True, trk[1:] != trk[:-1], True])
    for a, b in zip(bounds[:-1], bounds[1:]):
        slices[int(trk[a])] = slice(int(a), int(b))

    rows: dict[int, Row] = {}
    for t in ids:
        sl = slices[t]
        rows[t] = Row(t, (sl.stop - sl.start) * dt_med)

    print(f"[observe] {vid}: {K} tracks, {F} frames @ {fps:.2f} fps"
          f"{', ball ' + ','.join(str(b) for b in sorted(ball_ids)) if ball_ids else ', no ball'}")

    # =====================================================================
    # kinematic
    for t in ids:
        r = rows[t]
        sl = slices[t]
        tt, v, a, h = tsec[sl], spd[sl], acc[sl], hdg[sl]
        n = v.size
        if n < 2:
            continue
        # a segment is a run of trustworthy samples with no time hole in it;
        # everything that integrates over time works segment by segment.
        segs = []
        for s0, s1 in _mask_runs(np.isfinite(v)):
            ix = np.arange(s0, s1)
            segs.extend(np.split(ix, np.flatnonzero(np.diff(tt[ix]) > gap_max) + 1))

        top, n_v = _pct(v, 99)
        r.put("top_speed", top, n_v)
        if n_v:
            r.put("mean_speed", float(np.mean(v[np.isfinite(v)])), n_v)

        dist = hsr = load = t_int = 0.0
        n_int = 0
        sprints = 0
        turn_deg = turn_m = 0.0
        n_turn = 0
        for g in segs:
            if g.size < 2:
                continue
            d = np.diff(tt[g])
            vg, ag, hg = v[g], a[g], h[g]
            vm = 0.5 * (vg[:-1] + vg[1:])
            am = 0.5 * (np.abs(ag[:-1]) + np.abs(ag[1:]))
            am = np.where(np.isfinite(am) & (am <= MAX_PLAUSIBLE_ACCEL), am, 0.0)
            step = vm * d
            dist += float(step.sum())
            hsr += float(step[vm >= HSR_MS].sum())
            load += float((am * d).sum())
            t_int += float(d.sum())
            n_int += int(d.size)
            # sprints: contiguous excursions above SPRINT_MS lasting >= 0.4 s
            for s0, s1 in _mask_runs(vg >= SPRINT_MS):
                if (tt[g][s1 - 1] - tt[g][s0]) + dt_med >= SPRINT_MIN_S:
                    sprints += 1
            # change of direction while running
            fast = (vg[:-1] > args.run_ms) & (vg[1:] > args.run_ms)
            dth = np.abs(_wrap_deg(np.degrees(hg[1:] - hg[:-1])))
            use = fast & (dth <= MAX_TURN_DEG)   # a 180 deg step is a track swap
            turn_deg += float(dth[use].sum())
            turn_m += float(step[use].sum())
            n_turn += int(use.sum())

        r.put("distance", dist, n_int, secs=t_int)
        r.put("hsr_distance", hsr, n_int, secs=t_int)
        r.put("sprint_count", float(sprints), n_int, secs=t_int)
        r.put("accel_load", load, n_int, secs=t_int)

        af = a[np.isfinite(a) & (np.abs(a) <= MAX_PLAUSIBLE_ACCEL)]
        pos, npos = _pct(af[af > 0], 95)
        neg, nneg = _pct(-af[af < 0], 95)
        r.put("max_accel", pos, npos)
        r.put("max_decel", neg, nneg)

        # accel/decel events with a Schmitt trigger: an event must fall back
        # below half the threshold before it can fire again, otherwise a single
        # burst around 3 m/s^2 is counted five times.
        ev, state = 0, 0
        for x in af:
            if state <= 0 and x >= ACCEL_EVENT:
                state, ev = 1, ev + 1
            elif state >= 0 and x <= -ACCEL_EVENT:
                state, ev = -1, ev + 1
            elif state == 1 and x < ACCEL_EVENT * ACCEL_RELEASE:
                state = 0
            elif state == -1 and x > -ACCEL_EVENT * ACCEL_RELEASE:
                state = 0
        r.put("accel_events", float(ev), n_int, secs=t_int)

        if n_turn >= 5 and turn_m > 1.0:
            r.put("turn_sharpness", turn_deg / turn_m, n_turn)

    # =====================================================================
    # spatial
    for t in ids:
        r, sl = rows[t], slices[t]
        px, py = xy[sl, 0], xy[sl, 1]
        n = px.size
        if n == 0:
            continue
        q = np.percentile(py, [25, 75])
        r.put("lateral_range", float(q[1] - q[0]), n)
        q = np.percentile(px, [25, 75])
        r.put("longitudinal_range", float(q[1] - q[0]), n)
        sgn = attack.get(team_of.get(t)) if team_of.get(t) else None
        if sgn:
            # 0 at their own goal line, 1 at the opponent's. Clipped to the
            # pitch first: a position off the field is tracker error, not a
            # tactical choice, and it should not drag the mean.
            u = np.clip(px, 0.0, L) / L
            r.put("mean_third", float(np.mean(u if sgn > 0 else 1.0 - u)), n)

    # pressure: mean distance to the nearest opponent, both directions at once
    left = np.flatnonzero((teams == "left") & on_pitch)
    right = np.flatnonzero((teams == "right") & on_pitch)
    if left.size and right.size:
        s_near = np.zeros(K)
        n_near = np.zeros(K, int)
        # Keep the whole nearest-opponent series, not just its mean: its time
        # derivative is the relative velocity of the duel, which is a different
        # and more revealing thing than the distance. A player who sits 4 m off
        # their marker all half and one who repeatedly closes from 8 m to 1 m
        # have the same `pressure` and completely different games.
        near = np.full((F, K), np.nan)
        for f0 in range(0, F, 4096):
            f1 = min(f0 + 4096, F)
            dx = X[f0:f1, left][:, :, None] - X[f0:f1, right][:, None, :]
            dy = Y[f0:f1, left][:, :, None] - Y[f0:f1, right][:, None, :]
            d = np.hypot(dx, dy)
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                la = np.nanmin(d, axis=2)
                ra = np.nanmin(d, axis=1)
            for arr, cols in ((la, left), (ra, right)):
                ok = np.isfinite(arr)
                s_near[cols] += np.where(ok, arr, 0.0).sum(axis=0)
                n_near[cols] += ok.sum(axis=0)
                near[f0:f1, cols] = arr
        for t in ids:
            c = col[t]
            if n_near[c] > 0:
                rows[t].put("pressure", s_near[c] / n_near[c], int(n_near[c]))
            series = near[:, c]
            # differentiate only across consecutive observed frames, and only
            # while the duel is live (under 10 m); a jump across a tracking gap
            # is not a closing movement
            ok = np.isfinite(series)
            idx = np.flatnonzero(ok[:-1] & ok[1:])
            if idx.size:
                live = idx[(series[idx] < 10.0) | (series[idx + 1] < 10.0)]
                if live.size >= 5:
                    rate = np.abs(series[live + 1] - series[live]) * fps
                    # a metre per frame at 25 Hz is 25 m/s of closing speed:
                    # tracker noise, not two players
                    rate = rate[rate < 2.0 * MAX_PLAUSIBLE_SPEED]
                    if rate.size >= 5:
                        rows[t].put("closing_rate", float(np.mean(rate)),
                                    int(rate.size))

    # team coupling: the player against the block they move in. The player is
    # excluded from their own centroid — with a handful of surviving tracks a
    # self-contribution would manufacture the correlation we are measuring.
    for side in ("left", "right"):
        mates = np.flatnonzero((teams == side) & on_pitch)
        if mates.size < 3:
            continue
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            tot = np.nansum(X[:, mates], axis=1)
            cnt = np.isfinite(X[:, mates]).sum(axis=1)
        for c in mates:
            xk = X[:, c].astype(np.float64)
            other = cnt - np.isfinite(xk)
            with np.errstate(invalid="ignore", divide="ignore"):
                cen = (tot - np.where(np.isfinite(xk), xk, 0.0)) / other
            m = np.isfinite(xk) & np.isfinite(cen) & (other >= 2)
            if m.sum() < 10:
                continue
            u, w = xk[m], cen[m]
            if u.std() < 1e-6 or w.std() < 1e-6:
                continue
            rows[ids[c]].put("team_coupling", float(np.corrcoef(u, w)[0, 1]),
                             int(m.sum()))

    # space owned: mean clipped Voronoi cell area
    elig = np.flatnonzero(on_pitch)
    if elig.size >= 3:
        stride = max(1, int(np.ceil(F / VORONOI_MAX_FRAMES)))
        s_area = np.zeros(K)
        n_area = np.zeros(K, int)
        for f in range(0, F, stride):
            here = elig[np.isfinite(X[f, elig])]
            if here.size < 3:
                continue
            pts = np.column_stack([np.clip(X[f, here], 0.0, L),
                                   np.clip(Y[f, here], 0.0, W)]).astype(np.float64)
            pts += (np.arange(here.size)[:, None] % 2) * 1e-6   # break exact ties
            ar = _voronoi_areas(pts, L, W)
            if ar is None:
                continue
            good = ar > 0
            s_area[here[good]] += ar[good]
            n_area[here[good]] += 1
        for t in ids:
            c = col[t]
            if n_area[c] > 0:
                rows[t].put("space_owned", s_area[c] / n_area[c], int(n_area[c]))
        vor_note = f"scipy.spatial.Voronoi, mirrored + polygon-clipped, every {stride} frame(s)"
    else:
        vor_note = "not computed (fewer than 3 simultaneous players)"

    # =====================================================================
    # ball
    ball_note = None
    if ball_ids:
        # several ball masklets can overlap on a frame; average them rather
        # than pick, so a flickering second detection cannot teleport the ball.
        bsel = np.isin(trk, np.asarray(sorted(ball_ids), np.int64))
        sx = np.zeros(F)
        sy = np.zeros(F)
        cn = np.zeros(F)
        np.add.at(sx, frm[bsel], xy[bsel, 0])
        np.add.at(sy, frm[bsel], xy[bsel, 1])
        np.add.at(cn, frm[bsel], 1.0)
        have = cn > 0
        bx = np.where(have, sx / np.maximum(cn, 1), np.nan)
        by = np.where(have, sy / np.maximum(cn, 1), np.nan)
        # the ball is small and fast and stage02 will lose it; tolerate a gap
        # of up to POSS_MERGE_S inside one possession run rather than
        # shattering every intermittently-detected possession into single
        # frames, and take ball speed between consecutive *detections* rather
        # than consecutive frames — otherwise a ball seen on alternate frames
        # has no measurable speed at all and no pass is ever found.
        ball_gap = max(1, int(round(POSS_MERGE_S / dt_med)))
        bspeed = np.full(F, np.nan)
        fb = np.flatnonzero(have)
        if fb.size > 1:
            span = np.diff(fb)
            v_b = np.hypot(np.diff(bx[fb]), np.diff(by[fb])) / (span * dt_med)
            near = span <= ball_gap
            bspeed[fb[1:][near]] = v_b[near]

        pcols = np.flatnonzero(on_pitch)
        owner = np.full(F, -1, int)
        if pcols.size:
            d = np.hypot(X[:, pcols] - bx[:, None], Y[:, pcols] - by[:, None])
            d = np.where(np.isfinite(d), d, np.inf)
            j = np.argmin(d, axis=1)
            best = d[np.arange(F), j]
            owner = np.where(have & (best <= args.possession_m), pcols[j], -1)

        # Contiguous runs of one owner. Runs are then rejoined across a brief
        # loose spell or a brief ball dropout: the ball leaving the 2 m radius
        # for two frames is a touch, not a change of possession.
        raw: list[list[int]] = []
        f_here = fb
        for s, e in _blocks(f_here, ball_gap):
            seq = owner[f_here[s:e]]
            brk = np.flatnonzero(np.diff(seq)) + 1
            edges = [0, *brk.tolist(), int(seq.size)]
            for a, b in zip(edges[:-1], edges[1:]):
                raw.append([int(seq[a]), int(f_here[s + a]), int(f_here[s + b - 1])])
        merged: list[list[int]] = []
        for c_, f0_, f1_ in raw:
            same_after_hole = (merged and merged[-1][0] == c_
                               and (f0_ - merged[-1][2]) * dt_med <= POSS_MERGE_S)
            loose_between = (len(merged) >= 2 and c_ >= 0 and merged[-1][0] == -1
                             and merged[-2][0] == c_
                             and (merged[-1][2] - merged[-1][1] + 1) * dt_med
                             <= POSS_MERGE_S)
            if same_after_hole:
                merged[-1][2] = f1_
            elif loose_between:
                merged.pop()
                merged[-1][2] = f1_
            else:
                merged.append([c_, f0_, f1_])
        poss = [p for p in merged
                if p[0] >= 0 and (p[2] - p[1] + 1) >= MIN_POSS_SAMPLES]

        touches = np.zeros(K, int)
        dur_sum = np.zeros(K)
        attempts = np.zeros(K, int)
        judged = np.zeros(K, int)
        completed = np.zeros(K, int)
        len_sum = np.zeros(K)
        len_n = np.zeros(K, int)
        prog = np.zeros(K)
        turnovers = np.zeros(K, int)
        for i, (c, f0, f1) in enumerate(poss):
            touches[c] += 1
            dur_sum[c] += (f1 - f0 + 1) * dt_med
            sgn = attack.get(teams[c]) if teams[c] else None
            if sgn:
                gain = sgn * (X[f1, c] - X[f0, c])
                if np.isfinite(gain) and gain > 0:
                    prog[c] += float(gain)
            if i + 1 >= len(poss):
                continue
            c2, g0, _ = poss[i + 1]
            if c2 == c:
                continue                     # lost and recovered: a carry
            flight = bspeed[f1:g0 + 1]
            flight = flight[np.isfinite(flight)]
            dd = float(np.hypot(bx[g0] - bx[f1], by[g0] - by[f1]))
            # MIN_PASS_M keeps a scramble honest: two players inside each
            # other's possession radius trading a ball that never travels is a
            # duel, and counting it as a pass inflates volume and completion.
            if (flight.size and float(flight.max()) > PASS_MS
                    and np.isfinite(dd) and dd >= MIN_PASS_M):
                attempts[c] += 1
                if teams[c] is not None and teams[c2] is not None:
                    judged[c] += 1
                    if teams[c2] == teams[c]:
                        completed[c] += 1
                        len_sum[c] += dd
                        len_n[c] += 1
            if (teams[c] is not None and teams[c2] is not None
                    and teams[c2] != teams[c]):
                turnovers[c] += 1

        for t in ids:
            c, r = col[t], rows[t]
            # a player can only be seen touching the ball while the ball is
            # also tracked, so ball rates are per 90 minutes of *co-observed*
            # time. n is that same window, which is what tells stage07 how
            # little a thin ball track is worth.
            n_obs = int((np.isfinite(X[:, c]) & have).sum())
            secs = n_obs * dt_med
            r.put("touches", float(touches[c]), n_obs, secs=secs)
            if touches[c]:
                r.put("possession_time", dur_sum[c] / touches[c], int(touches[c]))
            r.put("pass_attempts", float(attempts[c]), n_obs, secs=secs)
            if judged[c]:
                r.put("pass_completion", 100.0 * completed[c] / judged[c],
                      int(judged[c]))
            if len_n[c]:
                r.put("pass_length", len_sum[c] / len_n[c], int(len_n[c]))
            if teams[c] is not None:
                r.put("progressive", prog[c], n_obs, secs=secs)
                r.put("turnovers", float(turnovers[c]), n_obs, secs=secs)
        ball_note = (f"{int(np.isfinite(bx).sum())} ball frames, "
                     f"{len(poss)} possessions, "
                     f"{int(attempts.sum())} passes")
    else:
        ball_note = "no ball track — ball metrics left null"

    # =====================================================================
    # biomechanical + perception (poses)
    bio_cols: dict[str, list] = {c: [] for c in CHAINS}
    bio_cols.update({f"omega_{c}": [] for c in CHAINS})
    bio_track: list[np.ndarray] = []
    bio_frame: list[np.ndarray] = []
    knee_series: dict[int, tuple[np.ndarray, np.ndarray, np.ndarray]] = {}
    pose_note = "no poses.npz — biomech + scan_rate left null"
    pose_hz: float | None = None
    steps: list[int] = []

    if p_poses.exists():
        pz = np.load(p_poses)
        pfrm = pz["frame_idx"].astype(np.int64)
        pobj = pz["obj_id"].astype(np.int64)
        # kept at their stored width and never globally reordered: a 90-minute
        # video is millions of pose rows, and a float64 copy of kp2d is a
        # gigabyte we do not need. Only the per-track slice is promoted.
        kp_all = pz["kp2d"]
        sc_all = pz["kp2d_s"]
        n_posed = 0
        for t in ids:
            sel = np.flatnonzero((pobj == t) & (pfrm < F))
            if sel.size == 0:
                continue
            sel = sel[np.argsort(pfrm[sel], kind="stable")]
            pf = pfrm[sel]
            kp = kp_all[sel].astype(np.float64)
            sc = sc_all[sel].astype(np.float64)
            # this track's own pose cadence: everything downstream filters and
            # differentiates at the rate the poses actually arrived.
            pstep = _step_of(pf)
            steps.append(pstep)
            fps_p = fps / pstep
            gap_p = max(2 * pstep, MAX_INTERP)
            ptime = pf / fps
            blocks = _blocks(pf, gap_p)

            ang = _chain_angles(kp, sc)
            sm: dict[str, np.ndarray] = {}
            om: dict[str, np.ndarray] = {}
            for name, a in ang.items():
                s_ = np.full(a.size, np.nan)
                d_ = np.full(a.size, np.nan)
                for i0, i1 in blocks:
                    s_[i0:i1], d_[i0:i1] = _smooth_and_rate(
                        a[i0:i1], ptime[i0:i1], fps_p, ANGLE_LP_HZ, unwrap=True)
                sm[name], om[name] = s_, d_

            bio_track.append(np.full(pf.size, t, np.int32))
            bio_frame.append(pf.astype(np.int32))
            for c in CHAINS:
                bio_cols[c].append(sm[c].astype(np.float32))
                bio_cols[f"omega_{c}"].append(om[c].astype(np.float32))
            n_posed += pf.size

            r = rows[t]
            run = np.nan_to_num(SP[pf, col[t]], nan=-1.0) > args.run_ms
            knee_series[t] = (pf, sm["l_knee"], sm["r_knee"])

            def gated(arr, q):
                return _pct(np.asarray(arr)[run], q)

            def rom(name):
                lo, n_lo = gated(sm[name], 5)
                hi, n_hi = gated(sm[name], 95)
                if lo is None or n_hi < MIN_RUN_SAMPLES:
                    return None, 0
                return hi - lo, n_hi

            def omega(name):
                v_, n_ = gated(np.abs(om[name]), 95)
                return (v_, n_) if n_ >= MIN_RUN_SAMPLES else (None, 0)

            kl, kr = rom("l_knee"), rom("r_knee")
            hl, hr = rom("l_hip"), rom("r_hip")
            okl, okr = omega("l_knee"), omega("r_knee")
            ohl, ohr = omega("l_hip"), omega("r_hip")

            def both(a, b):
                got = [(v, n) for v, n in (a, b) if v is not None]
                if not got:
                    return None, 0
                return sum(v for v, _ in got) / len(got), sum(n for _, n in got)

            r.put("knee_rom", *both(kl, kr))
            r.put("hip_rom", *both(hl, hr))
            r.put("peak_knee_omega", *both(okl, okr))
            r.put("peak_hip_omega", *both(ohl, ohr))

            ratios, support = [], []
            for lo_, hi_ in ((kl, kr), (hl, hr), (okl, okr), (ohl, ohr)):
                if lo_[0] is None or hi_[0] is None or lo_[0] + hi_[0] <= 1e-6:
                    continue
                ratios.append(abs(lo_[0] - hi_[0]) / (lo_[0] + hi_[0]))
                support.append(min(lo_[1], hi_[1]))
            if ratios:
                # n is the thinner side's sample count, not the number of
                # ratios: an asymmetry is the difference of two noisy estimates
                # and is only as trustworthy as the weaker of them. On a short
                # look this metric is mostly pose noise, and stage07 has to be
                # able to see that from n alone.
                r.put("asymmetry", 100.0 * float(np.mean(ratios)), min(support))

            f_, n_ = _stride_freq([sm["l_knee"], sm["r_knee"]], run, pf,
                                  fps_p, gap_p)
            r.put("stride_freq", f_, n_)

            lean = _trunk_lean(kp, sc)[run]
            lean = lean[np.isfinite(lean)]
            if lean.size >= MIN_RUN_SAMPLES:
                r.put("trunk_lean", float(np.mean(lean)), int(lean.size))

            # scan rate is deliberately NOT gated on running: the scanning that
            # matters happens in the seconds before a player receives the ball.
            yaw = _head_yaw(kp, sc)
            dy = np.full(yaw.size, np.nan)
            for i0, i1 in blocks:
                _, dy[i0:i1] = _smooth_and_rate(yaw[i0:i1], ptime[i0:i1], fps_p,
                                                YAW_LP_HZ, min_len=7)
            d_ok = dy[np.isfinite(dy)]
            if d_ok.size >= MIN_YAW_SAMPLES:
                floor = max(SCAN_FLOOR, float(np.median(np.abs(d_ok))))
                flips, state = 0, 0
                for x in d_ok:
                    s_ = 1 if x > floor else (-1 if x < -floor else 0)
                    if s_ == 0:
                        continue
                    if state and s_ != state:
                        flips += 1
                    state = s_
                # the rate's denominator is the time those yaw samples span,
                # not the whole track: an unreadable head is not a still one.
                r.put("scan_rate", flips / (d_ok.size / fps_p) * 60.0,
                      int(d_ok.size))
        pose_hz = round(fps / float(np.median(steps)), 3) if steps else None
        pose_note = (f"{n_posed} posed (track, frame) rows"
                     + (f", cadence {int(np.median(steps))} frame(s) "
                        f"= {pose_hz} Hz" if steps else ""))

    # --- biomech.npz ------------------------------------------------------
    if bio_track:
        bio = {"track": np.concatenate(bio_track),
               "frame": np.concatenate(bio_frame)}
        for k, v in bio_cols.items():
            bio[k] = np.concatenate(v)
        o = np.lexsort((bio["frame"], bio["track"]))
        bio = {k: v[o] for k, v in bio.items()}
    else:
        bio = {"track": np.zeros(0, np.int32), "frame": np.zeros(0, np.int32)}
        for c in CHAINS:
            bio[c] = np.zeros(0, np.float32)
            bio[f"omega_{c}"] = np.zeros(0, np.float32)
    np.savez_compressed(out_bio, **bio)

    # =====================================================================
    # series for the profile UI, on each track's own frame grid
    out_tracks = []
    for t in ids:
        sl = slices[t]
        kf = frm[sl]
        kl = np.full(kf.size, np.nan)
        kr = np.full(kf.size, np.nan)
        if kf.size and t in knee_series:
            # angles live on the pose frame grid; place them on the track's
            # kinematic grid so every series in the UI shares one x axis.
            pf, a_l, a_r = knee_series[t]
            pos = np.clip(np.searchsorted(kf, pf), 0, kf.size - 1)
            hit = kf[pos] == pf
            kl[pos[hit]] = a_l[hit]
            kr[pos[hit]] = a_r[hit]
        series = _decimate({"t": tsec[sl], "speed": spd[sl],
                            "knee_l": kl, "knee_r": kr})
        out_tracks.append(rows[t].as_json(series))

    seconds = float(F * dt_med)
    doc = {
        "vid": vid,
        "seconds": round(seconds, 2),
        "fps": round(fps, 4),
        "pitch": [L, W],
        "params": {"run_ms": args.run_ms, "sprint_ms": SPRINT_MS, "hsr_ms": HSR_MS,
                   "accel_event": ACCEL_EVENT, "possession_m": args.possession_m,
                   "pass_ms": PASS_MS, "kp_conf_min": KP_CONF_MIN,
                   "min_track_seconds": MIN_TRACK_SECONDS},
        "source": {
            "positions": "tracks.npz",
            "calib": calib_method,
            "attack": attack or None,
            "identity": "identity.json" if p_ident.exists() else None,
            "poses": pose_note,
            # angular-velocity metrics attenuate with the pose cadence — a knee
            # differentiated at 6 Hz reads lower than the same knee at 12 Hz.
            # stage07 must not pool peak_*_omega across videos whose pose_hz
            # differs without saying so.
            "pose_hz": pose_hz,
            "ball": ball_note,
            "space_owned": vor_note,
            "truth_used": False,
            "truth_note": ("ground truth reaches stage06 only through "
                           "calib.method; measurement is from tracks.npz"),
        },
        "tracks": out_tracks,
    }
    out_json.write_text(json.dumps(doc, indent=1, allow_nan=False))
    print(f"[observe] {vid}: wrote {out_json.relative_to(out_json.parents[3])} "
          f"({out_json.stat().st_size/1e3:.0f} kB) and biomech.npz "
          f"({bio['track'].size} rows)")
    return doc


def coverage(doc: dict) -> None:
    """metric key -> how many tracks got a real value."""
    n = len(doc["tracks"])
    print(f"[observe] {doc['vid']} coverage over {n} tracks")
    fam = None
    for m in METRICS:
        got = sum(1 for t in doc["tracks"] if t["metrics"][m.key] is not None)
        if m.family != fam:
            fam = m.family
            print(f"  -- {fam}")
        bar = "#" * int(round(20 * got / max(n, 1)))
        print(f"     {m.key:<20} {got:>4}/{n:<4} {bar}")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vids", nargs="*", help="video ids; default every registered video")
    ap.add_argument("--redo", action="store_true", help="recompute even if up to date")
    ap.add_argument("--run-ms", type=float, default=RUN_MS,
                    help=f"speed that counts as running (default {RUN_MS})")
    ap.add_argument("--possession-m", type=float, default=POSSESSION_M,
                    help=f"ball possession radius in m (default {POSSESSION_M})")
    ap.add_argument("--quiet", action="store_true", help="skip the coverage table")
    args = ap.parse_args()

    reg = load_registry()
    vids = args.vids or [v["vid"] for v in reg["videos"]]
    if not vids:
        raise SystemExit("no videos registered — run pipeline/stage00_ingest.py")

    done, failed = 0, []
    for vid in vids:
        try:
            doc = observe(vid, args)
        except Exception as exc:            # one bad video must not sink the batch
            print(f"[observe] {vid} FAILED: {type(exc).__name__}: {exc}", flush=True)
            doc = None
        if doc is None:
            failed.append(vid)
            continue
        done += 1
        if doc is not CACHED and not args.quiet:
            coverage(doc)
    print(f"[observe] {done}/{len(vids)} videos measured")
    if failed:
        # observations.json is what stage07 prices players off; success without
        # it would let the orchestrator march on into an empty book.
        print(f"[observe] FAILED on {len(failed)} video(s): {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
