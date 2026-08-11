#!/usr/bin/env python
"""Stage 06b — the ball in three dimensions.

Every other stage in this pipeline works on the ground plane, because a
homography is a map between two planes and nothing else. That is fine for
players, whose feet are on the grass by definition. It is wrong for the ball
the moment somebody lifts it: back-projecting an airborne ball through the
ground homography puts it wherever the ray from the camera happens to cross the
turf, which is metres past where it really is, and it is exactly why stage 01b
excludes the ball from its correspondences ("a ball in flight is not on the
ground plane").

So the product could not answer the question a simulator has to answer: does
this player pass through the air, and how? This stage measures that.

    1. LIFT THE CAMERA.  A homography H maps image -> pitch. Its inverse G maps
       (X, Y, 1) -> image. A full camera additionally needs the image of the
       vertical direction, a 3-vector c, so that a point at height Z above the
       ground point (X, Y) lands at

           m = G (X, Y, 1)^T + Z c          (homogeneous)

       c is fitted per frame, by least squares, from the pipeline's own pose
       keypoints: the ankle midpoint is on the ground, the head keypoint is a
       known height above it. One anthropometric assumption enters here
       (Z_HEAD), and it is the only one — it is declared `modelled` and it is
       printed in the run log.

       The fit is then VALIDATED on keypoints it never saw: hip and knee, whose
       heights are known and which were not used to fit c. That held-out pixel
       error, converted to metres at the local image scale, is what this stage
       is willing to claim about ball height.

    2. FIT EACH FLIGHT.  Between one possession and the next the ball is in the
       air or on the grass, and either way it is a ballistic body. We fit

           p(t) = p0 + v0 t + (1/2)(g + a_c) t^2

       where g is gravity and a_c is a constant acceleration perpendicular to
       the launch direction — the residual of a curled ball, measured rather
       than assumed. The fit minimises REPROJECTION error against the observed
       ball pixels, so it is judged in the space where the data actually lives.
       A flight is cut at its first ground contact; what happens after a bounce
       is a different arc and is fitted as one.

    3. REPORT WHAT A PLAYER DOES.  Per track: launch speed, elevation, curve,
       the share of releases that leave the ground, the perpendicular scatter of
       arrivals around the receiver (the honest measure of release accuracy),
       and, for balls arriving at a player, whether they controlled it.

Everything is emitted with its n. This footage contains a handful of passes per
clip; stage 07 is what decides how much a handful is worth, and it is told the
count rather than left to guess.

Writes  data/work/<vid>/ballistics.json.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from config import KP, REGISTRY, WORK, TRUTH_DIR, load_registry, work_dir

try:
    from scipy.optimize import least_squares
except Exception:                                        # pragma: no cover
    least_squares = None

# --------------------------------------------------------------------------
# constants
#
# The two anthropometric numbers are the only assumptions in the camera lift,
# and both are stated on the artifact. A senior professional footballer is
# 1.82 m on average; the halpe26 `head` keypoint sits at the crown, the hip and
# knee keypoints at the usual anthropometric fractions of stature.

STATURE_M = 1.82            # modelled — squad-average height
Z_HEAD = 0.965 * STATURE_M  # 1.756 m
Z_HIP = 0.530 * STATURE_M   # 0.965 m   (held out of the fit)
Z_KNEE = 0.285 * STATURE_M  # 0.519 m   (held out of the fit)
Z_ANKLE = 0.039 * STATURE_M  # 0.071 m  (treated as the ground contact)

KP_MIN = 0.40               # a keypoint below this does not enter the lift
MIN_PLAYERS_PER_FRAME = 3   # c has 3 unknowns; 3 players give 6 equations

BALL_R = 0.11
G = 9.81

# The ball model. These are not free parameters of this stage: they are the
# constants the simulator integrates, copied from web/src/sim/engine.js so that
# what is measured off the footage is measured in the same physics the
# simulator will later reproduce. If they drift apart, a flight fitted here
# stops predicting the flight the user watches.
AIR_DRAG = 0.31             # s^-1, the linear equivalent of 1/2 rho Cd A v^2
ROLL_DECEL = 2.9            # m/s^2 on the turf
RESTITUTION = 0.34
GRASS_GRAB = 0.58
SETTLE_VZ = 1.3
MAX_LATERAL = 8.0           # m/s^2 — a heavily curled ball, not a banana
LATERAL_PRIOR = 0.35        # regularisation: curve has to earn its place
INT_DT = 0.01

POSSESSION_M = 2.0          # matches stage06
POSS_MERGE_S = 0.32
MIN_POSS_SAMPLES = 3
CONTACT_MS = 6.0            # a ball at somebody's feet is slow on the ground
MIN_FLIGHT_SAMPLES = 6      # below this a 6-parameter fit is not a measurement
MIN_FLIGHT_M = 4.0          # a ball that went nowhere is a touch, not a flight
MIN_LAUNCH_MS = 7.0         # below this nobody struck it; it was rolling or carried
MAX_FLIGHT_S = 3.0          # longer than this and the segment spans two contacts
KICK_MS = 4.0               # apparent ground speed that says the ball was struck
KICK_TURN = 0.60            # rad — a corner in the track is a new contact
GROW_RMS_PX = 9.0           # a window stops growing when the arc stops explaining it
STRUCK_BY_M = 4.0           # nobody nearer than this at launch: no owner named

# technique bands, by the apex of the fitted arc
APEX_GROUND = 0.45          # never really left the turf
APEX_DRIVEN = 1.80          # hit hard and flat, over a foot but under a head

MAX_LAUNCH_MS = 45.0        # a fit above this is a fit failure, not a strike
MAX_REPROJ_PX = 26.0        # and so is one that does not explain the pixels


# --------------------------------------------------------------------------
# camera lift


def fit_vertical(G_img: np.ndarray, ground_px: np.ndarray, head_px: np.ndarray,
                 z_head: float) -> np.ndarray | None:
    """Least-squares c such that G(X,Y,1) + Z c reprojects the head keypoints.

    Each player contributes two linear equations, from the two components of
    the collinearity constraint q x (g + Z c) = 0.
    """
    n = len(ground_px)
    if n < MIN_PLAYERS_PER_FRAME:
        return None
    A = np.zeros((2 * n, 3))
    b = np.zeros(2 * n)
    for i in range(n):
        g = ground_px[i]
        qx, qy = head_px[i]
        A[2 * i] = (z_head, 0.0, -qx * z_head)
        b[2 * i] = qx * g[2] - g[0]
        A[2 * i + 1] = (0.0, z_head, -qy * z_head)
        b[2 * i + 1] = qy * g[2] - g[1]
    c, *_ = np.linalg.lstsq(A, b, rcond=None)
    return c


def lift_camera(vid: str, cal: dict, poses: dict) -> dict:
    """Per analysis frame: the ground homography, its inverse, and c.

    Returns {"frames": {i: (H, Ginv, c)}, "validation": {...}}.
    """
    Hs = [np.asarray(h, float) if h else None for h in (cal.get("H_frames") or [])]
    if not Hs:
        H = cal.get("H")
        Hs = [np.asarray(H, float)] * 4000 if H else []
    kp, ks, fi = poses["kp2d"], poses["kp2d_s"], poses["frame_idx"]

    def mid(a: str, b: str):
        return ((kp[:, KP[a]] + kp[:, KP[b]]) / 2,
                np.minimum(ks[:, KP[a]], ks[:, KP[b]]))

    ank, s_ank = mid("l_ankle", "r_ankle")
    hip, s_hip = mid("l_hip", "r_hip")
    kne, s_kne = mid("l_knee", "r_knee")
    head, s_head = kp[:, KP["head"]], ks[:, KP["head"]]

    out: dict[int, tuple] = {}
    e_head: list[float] = []
    e_hip: list[float] = []
    e_knee: list[float] = []
    scale_px_m: list[float] = []

    for f, H in enumerate(Hs):
        if H is None:
            continue
        try:
            Ginv = np.linalg.inv(H)                       # pitch -> image
        except np.linalg.LinAlgError:
            continue
        sel = np.flatnonzero((fi == f) & (s_ank > KP_MIN) & (s_head > KP_MIN))
        if sel.size < MIN_PLAYERS_PER_FRAME:
            continue
        # ground image point of each ankle midpoint, re-projected so that the
        # ground point and the head point come from the same homography
        gs = np.empty((sel.size, 3))
        for j, i in enumerate(sel):
            w = H @ np.array([ank[i, 0], ank[i, 1], 1.0])
            gs[j] = Ginv @ np.array([w[0] / w[2], w[1] / w[2], 1.0])
        c = fit_vertical(Ginv, gs, head[sel], Z_HEAD - Z_ANKLE)
        if c is None or not np.all(np.isfinite(c)):
            continue
        out[f] = (H, Ginv, c)

        for j, i in enumerate(sel):
            g = gs[j]

            def proj(z: float, g=g, c=c) -> np.ndarray:
                m = g + z * c
                return np.array([m[0] / m[2], m[1] / m[2]])

            e_head.append(float(np.linalg.norm(proj(Z_HEAD - Z_ANKLE) - head[i])))
            if s_hip[i] > KP_MIN:
                e_hip.append(float(np.linalg.norm(proj(Z_HIP - Z_ANKLE) - hip[i])))
            if s_kne[i] > KP_MIN:
                e_knee.append(float(np.linalg.norm(proj(Z_KNEE - Z_ANKLE) - kne[i])))
            # pixels per metre of height, here, now — what a pixel of error costs
            scale_px_m.append(float(np.linalg.norm(proj(1.0) - proj(0.0))))

    def stat(v: list[float]) -> dict | None:
        if not v:
            return None
        a = np.asarray(v)
        return {"n": int(a.size), "median_px": round(float(np.median(a)), 2),
                "p90_px": round(float(np.percentile(a, 90)), 2)}

    px_m = float(np.median(scale_px_m)) if scale_px_m else None
    held = e_hip + e_knee
    val = {
        "method": "vertical direction fitted per frame from ankle->head pose pairs",
        "assumption": {"stature_m": STATURE_M, "src": "modelled",
                       "note": "squad-average height; the only anthropometric "
                               "input to the camera lift"},
        "fitted_head": stat(e_head),
        "heldout_hip": stat(e_hip),
        "heldout_knee": stat(e_knee),
        "px_per_metre_height": round(px_m, 1) if px_m else None,
        "heldout_height_error_m": (round(float(np.median(held)) / px_m, 3)
                                   if held and px_m else None),
        "frames_lifted": len(out),
        "frames_total": int(sum(1 for h in Hs if h is not None)),
    }
    return {"frames": out, "validation": val}


# --------------------------------------------------------------------------
# ball observations


def ball_pixels(vid: str, reg: dict, n_ana: int) -> tuple[np.ndarray, np.ndarray, str]:
    """(analysis-frame index, pixel) for the ball, at the SOURCE frame rate.

    The index is fractional: the broadcast runs at 25 fps and the analysis grid
    at 12.5, so every other ball observation lands halfway between two fitted
    cameras. Throwing those away would halve the only data this stage has, so
    the camera is interpolated instead — and that interpolation is measured
    (see `interp_check`) rather than assumed to be harmless.

    Annotations only. stage 09 measured the ball estimator at 0% within 25 px,
    and a trajectory fitted to a detector that never finds the ball is a fit to
    noise, so the estimate is not offered as a fallback: without annotations
    this stage declines to measure.
    """
    tp = TRUTH_DIR / f"{vid}.json"
    if not tp.exists():
        return np.zeros(0), np.zeros((0, 2)), "no annotations"
    truth = json.loads(tp.read_text())
    sw, sh = reg["source"]["width"], reg["source"]["height"]
    aw, ah = reg["analysis"]["width"], reg["analysis"]["height"]
    sx, sy = aw / sw, ah / sh
    step = reg["source"]["fps"] / reg["analysis"]["fps"]
    win = (reg.get("analysis") or {}).get("window")
    f0 = float(win[0]) * float(reg["source"]["fps"]) if win else 0.0

    us: list[float] = []
    px: list[list[float]] = []
    for o in truth["objects"]:
        if o["role"] != "ball":
            continue
        for k, f in enumerate(o["frames"]):
            u = (f - f0) / step
            if not (0.0 <= u <= n_ana - 1.0):
                continue
            p = o["img"][k]
            us.append(float(u))
            px.append([p[0] * sx, p[1] * sy])
    if not us:
        return np.zeros(0), np.zeros((0, 2)), "annotations carry no ball"
    idx = np.argsort(us, kind="stable")
    uu = np.asarray(us, float)[idx]
    pp = np.asarray(px, float)[idx]
    keep = np.r_[True, np.diff(uu) > 1e-6]      # one observation per instant
    return uu[keep], pp[keep], f"{int(keep.sum())} annotated ball frames"


# --------------------------------------------------------------------------
# the camera between two fitted frames


def cam_at(cam: dict, u: float):
    """The lifted camera at a fractional analysis-frame index, or None."""
    i = int(np.floor(u))
    a = cam["frames"].get(i)
    if a is None:
        return None
    w = u - i
    if w < 1e-6:
        return a
    b = cam["frames"].get(i + 1)
    if b is None:
        return a
    return tuple((1 - w) * x + w * y for x, y in zip(a, b))


def interp_check(cam: dict, reg: dict, vid: str) -> dict | None:
    """Held-out cost of interpolating the camera onto odd source frames.

    Annotated players on the half-frames are projected pitch -> image through
    the interpolated camera and compared with where the annotation says they
    are. Nothing here was used to fit anything.
    """
    tp = TRUTH_DIR / f"{vid}.json"
    if not tp.exists():
        return None
    truth = json.loads(tp.read_text())
    sw, sh = reg["source"]["width"], reg["source"]["height"]
    aw, ah = reg["analysis"]["width"], reg["analysis"]["height"]
    sx, sy = aw / sw, ah / sh
    stepf = reg["source"]["fps"] / reg["analysis"]["fps"]
    win = (reg.get("analysis") or {}).get("window")
    f0 = float(win[0]) * float(reg["source"]["fps"]) if win else 0.0
    n_ana = int(reg["analysis"]["frames"])

    err_half: list[float] = []
    err_whole: list[float] = []
    for o in truth["objects"]:
        if o["role"] == "ball":
            continue
        for k, f in enumerate(o["frames"]):
            g = o["pitch"][k]
            if g is None:
                continue
            u = (f - f0) / stepf
            if not (0.0 <= u <= n_ana - 1.0):
                continue
            ent = cam_at(cam, u)
            if ent is None:
                continue
            q = project_point(ent, np.array([g[0], g[1], 0.0]))
            if not np.all(np.isfinite(q)):
                continue
            p = o["img"][k]
            e = float(np.hypot(q[0] - p[0] * sx, q[1] - p[1] * sy))
            (err_whole if abs(u - round(u)) < 1e-6 else err_half).append(e)
    if not err_half:
        return None
    return {
        "on_fitted_frames_px": round(float(np.median(err_whole)), 2) if err_whole else None,
        "on_interpolated_frames_px": round(float(np.median(err_half)), 2),
        "n": len(err_half),
        "note": "ground-plane reprojection of annotated players; the gap "
                "between the two is what interpolating the camera costs",
    }


# --------------------------------------------------------------------------
# possession segmentation, on the naive ground back-projection
#
# The ground projection of an airborne ball is wrong, which is the whole point
# of this stage — but it is right whenever the ball is at a player's feet, and
# that is the only moment the segmentation needs it to be right. The gate below
# is what makes that true: an airborne ball's phantom ground point races across
# the pitch and passes within two metres of somebody every time, which chops
# every long ball into a chain of imaginary possessions and is why the first
# run of this stage found no aerial passes at all.


def ground_xy(cam: dict, us: np.ndarray, px: np.ndarray) -> np.ndarray:
    out = np.full((len(us), 2), np.nan)
    for i, u in enumerate(us):
        ent = cam_at(cam, float(u))
        if ent is None:
            continue
        w = ent[0] @ np.array([px[i, 0], px[i, 1], 1.0])
        if abs(w[2]) < 1e-12:
            continue
        out[i] = (w[0] / w[2], w[1] / w[2])
    return out


def player_at(X: np.ndarray, Y: np.ndarray, u: float) -> tuple[np.ndarray, np.ndarray]:
    i = int(np.floor(u))
    w = u - i
    j = min(i + 1, X.shape[0] - 1)
    return (X[i] * (1 - w) + X[j] * w, Y[i] * (1 - w) + Y[j] * w)


def possessions(us: np.ndarray, gxy: np.ndarray, X: np.ndarray, Y: np.ndarray,
                dt_ana: float) -> list[tuple[int, float, float]]:
    """[(track column, first u, last u)] — runs of one player in contact."""
    n = len(us)
    # apparent ground speed of the ball, which is honest while it is low and
    # wildly overstated while it is not — which is exactly the discriminator
    speed = np.full(n, np.inf)
    for i in range(1, n):
        dtu = (us[i] - us[i - 1]) * dt_ana
        if dtu <= 0 or not np.isfinite(gxy[i, 0]) or not np.isfinite(gxy[i - 1, 0]):
            continue
        speed[i] = float(np.hypot(*(gxy[i] - gxy[i - 1]))) / dtu
    if n > 1:
        speed[0] = speed[1]

    owner = np.full(n, -1, int)
    for i in range(n):
        if not np.isfinite(gxy[i, 0]) or speed[i] > CONTACT_MS:
            continue
        px_, py_ = player_at(X, Y, float(us[i]))
        d = np.hypot(px_ - gxy[i, 0], py_ - gxy[i, 1])
        if not np.any(np.isfinite(d)):
            continue
        j = int(np.nanargmin(d))
        if d[j] <= POSSESSION_M:
            owner[i] = j

    gap_u = POSS_MERGE_S / dt_ana
    raw: list[list] = []
    start = 0
    for i in range(1, n + 1):
        brk = (i == n or owner[i] != owner[i - 1] or us[i] - us[i - 1] > gap_u)
        if brk:
            raw.append([owner[start], float(us[start]), float(us[i - 1]), i - start])
            start = i
    merged: list[list] = []
    for c, u0, u1, cnt in raw:
        if (merged and merged[-1][0] == c
                and (u0 - merged[-1][2]) * dt_ana <= POSS_MERGE_S):
            merged[-1][2] = u1
            merged[-1][3] += cnt
        elif (len(merged) >= 2 and c >= 0 and merged[-1][0] == -1
              and merged[-2][0] == c
              and (merged[-1][2] - merged[-1][1]) * dt_ana <= POSS_MERGE_S):
            merged.pop()
            merged[-1][2] = u1
            merged[-1][3] += cnt
        else:
            merged.append([c, u0, u1, cnt])
    return [(c, u0, u1) for c, u0, u1, cnt in merged
            if c >= 0 and cnt >= MIN_POSS_SAMPLES]


# --------------------------------------------------------------------------
# segmenting the ball's own motion
#
# The first version of this stage cut flights out of the gaps between
# possessions. That inherits every weakness of player tracking: on SNGS-033,
# where stage 09 measured a median of sixteen tracks per annotated player, the
# ball is "possessed" five times in thirty seconds and one alleged flight lasts
# 9.6 seconds. So flights are found from the BALL, and the fit's own
# reprojection error decides where one ends — a segment is a flight for exactly
# as long as one ballistic arc explains the pixels. Players are consulted
# afterwards, only to say who struck it and who got it.


def launch_candidates(us: np.ndarray, gxy: np.ndarray, dt: float) -> list[int]:
    """Indices where the ball plausibly leaves a foot."""
    n = len(us)
    if n < 3:
        return []
    v = np.full((n, 2), np.nan)
    for i in range(1, n):
        h = (us[i] - us[i - 1]) * dt
        if h > 0:
            v[i] = (gxy[i] - gxy[i - 1]) / h
    sp = np.hypot(v[:, 0], v[:, 1])
    out: list[int] = [0]
    for i in range(2, n):
        if not np.isfinite(sp[i]) or sp[i] < KICK_MS:
            continue
        prev = sp[i - 1]
        turn = 0.0
        if np.isfinite(v[i - 1, 0]) and prev > 0.5 and sp[i] > 0.5:
            c = float(np.dot(v[i], v[i - 1]) / (sp[i] * prev))
            turn = float(np.arccos(np.clip(c, -1, 1)))
        if (not np.isfinite(prev)) or prev < KICK_MS * 0.6 or sp[i] > 1.8 * prev \
                or turn > KICK_TURN:
            if not out or i - out[-1] >= 2:
                out.append(i)
    return out


def project_point(ent: tuple, p: np.ndarray) -> np.ndarray:
    """3D pitch point -> image pixel, through the lifted camera."""
    _H, Ginv, c = ent
    m = Ginv @ np.array([p[0], p[1], 1.0]) + p[2] * c
    if abs(m[2]) < 1e-12:
        return np.array([np.nan, np.nan])
    return np.array([m[0] / m[2], m[1] / m[2]])


def integrate(p0: np.ndarray, v0: np.ndarray, a_lat: float,
              ts: np.ndarray) -> tuple[np.ndarray, float]:
    """The simulator's ball, run forward and sampled at `ts`.

    Gravity, linear-equivalent air drag in flight, a constant lateral
    acceleration perpendicular to the horizontal heading (what a curled ball
    does), a bounce that keeps a third of the vertical and most of the
    horizontal, and rolling deceleration once it settles. Returns the sampled
    positions and the apex height.
    """
    p = np.array(p0, float)
    v = np.array(v0, float)
    out = np.empty((len(ts), 3))
    apex = float(p[2])
    t = 0.0
    k = 0
    n_steps = int(np.ceil(float(ts[-1]) / INT_DT)) + 2 if len(ts) else 0
    for _ in range(max(n_steps, 1)):
        while k < len(ts) and ts[k] <= t + 1e-9:
            out[k] = p
            k += 1
        if k >= len(ts):
            break
        airborne = p[2] > BALL_R + 1e-4 or v[2] > 0.0
        h = np.hypot(v[0], v[1])
        if airborne:
            # heading read before the step changes it; see the same note in
            # web/src/sim/aiming.js stepBall
            hx = v[0] / h if h > 1e-6 else 0.0
            hy = v[1] / h if h > 1e-6 else 0.0
            v[2] -= G * INT_DT
            v[0] -= AIR_DRAG * v[0] * INT_DT
            v[1] -= AIR_DRAG * v[1] * INT_DT
            if h > 1e-6 and a_lat:
                v[0] += -hy * a_lat * INT_DT
                v[1] += hx * a_lat * INT_DT
        else:
            if h > 1e-6:
                nh = max(0.0, h - ROLL_DECEL * INT_DT)
                v[0] *= nh / h
                v[1] *= nh / h
            v[2] = 0.0
        p += v * INT_DT
        if p[2] < BALL_R:
            p[2] = BALL_R
            if v[2] < -SETTLE_VZ:
                v[2] = -v[2] * RESTITUTION
                v[0] *= GRASS_GRAB
                v[1] *= GRASS_GRAB
            else:
                v[2] = 0.0
        if p[2] > apex:
            apex = float(p[2])
        t += INT_DT
    while k < len(ts):
        out[k] = p
        k += 1
    return out, apex


def fit_flight(cam: dict, us: np.ndarray, px: np.ndarray, dt: float,
               anchor: np.ndarray | None) -> dict | None:
    """Least-squares ballistic arc through the observed ball pixels."""
    if least_squares is None or len(us) < MIN_FLIGHT_SAMPLES:
        return None
    ents = [cam_at(cam, float(u)) for u in us]
    keep = [i for i, e in enumerate(ents) if e is not None]
    if len(keep) < MIN_FLIGHT_SAMPLES:
        return None
    us = us[keep]
    px = px[keep]
    ents = [ents[i] for i in keep]
    t = (us - us[0]) * dt

    # A first guess from the naive ground track: right in x and y wherever the
    # ball is low, which is at both ends of any flight that starts and finishes
    # at a player's feet.
    g0 = ground_xy(cam, us, px)
    ok = np.isfinite(g0[:, 0])
    if ok.sum() < 2:
        return None
    p_start = np.array([g0[ok][0, 0], g0[ok][0, 1], BALL_R])
    if anchor is not None and np.all(np.isfinite(anchor)):
        p_start[0], p_start[1] = anchor[0], anchor[1]
    p_end = g0[ok][-1]
    span = max(1e-3, t[ok][-1] - t[ok][0])
    v_guess = np.array([(p_end[0] - p_start[0]) / span,
                        (p_end[1] - p_start[1]) / span,
                        0.5 * G * span * 0.5])
    x0 = np.r_[p_start[:2], v_guess, 0.0]
    lo = np.array([p_start[0] - 4, p_start[1] - 4, -45, -45, -3, -MAX_LATERAL])
    hi = np.array([p_start[0] + 4, p_start[1] + 4, 45, 45, 25, MAX_LATERAL])
    x0 = np.clip(x0, lo + 1e-6, hi - 1e-6)

    def residual(q: np.ndarray) -> np.ndarray:
        p0 = np.array([q[0], q[1], BALL_R])
        pos, _apex = integrate(p0, q[2:5], float(q[5]), t)
        r = np.empty(2 * len(t))
        for i, e in enumerate(ents):
            u = project_point(e, pos[i])
            r[2 * i] = u[0] - px[i, 0]
            r[2 * i + 1] = u[1] - px[i, 1]
        r = np.nan_to_num(r, nan=0.0, posinf=0.0, neginf=0.0)
        # Two priors, both stated. The launch belongs at the passer's feet
        # rather than anywhere along the viewing ray that fits equally well;
        # and curve is the last thing a short, noisy arc should be allowed to
        # explain itself with, so it has to beat a penalty to be reported.
        if anchor is not None and np.all(np.isfinite(anchor)):
            r = np.r_[r, 8.0 * (q[0] - anchor[0]), 8.0 * (q[1] - anchor[1])]
        return np.r_[r, LATERAL_PRIOR * np.sqrt(len(t)) * q[5]]

    try:
        sol = least_squares(residual, x0, bounds=(lo, hi), method="trf",
                            max_nfev=600, xtol=1e-8, ftol=1e-8)
    except Exception:
        return None
    q = sol.x
    p0 = np.array([q[0], q[1], BALL_R])
    v0 = np.array(q[2:5], float)
    curve = float(q[5])

    n = len(t)
    r = residual(q)[: 2 * n].reshape(n, 2)
    rms = float(np.sqrt(np.mean(np.sum(r * r, axis=1))))
    speed = float(np.linalg.norm(v0))
    if not np.isfinite(speed) or speed > MAX_LAUNCH_MS or speed < 1.0:
        return None
    if rms > MAX_REPROJ_PX:
        return None

    vz = float(v0[2])
    dense = np.arange(0.0, float(t[-1]) + INT_DT, INT_DT)
    path, apex = integrate(p0, v0, curve, dense)
    ground = np.flatnonzero(path[:, 2] <= BALL_R + 1e-3)
    t_land = float(dense[ground[0]]) if ground.size and ground[0] > 0 else 0.0
    end = path[-1]
    # how the ball was travelling when it got there — the two numbers that
    # decide whether it can be controlled
    end_v = ((path[-1] - path[-2]) / INT_DT) if len(path) > 1 else v0
    return {
        "p0": [round(float(p0[0]), 2), round(float(p0[1]), 2), BALL_R],
        "v0": [round(float(v0[0]), 2), round(float(v0[1]), 2), round(vz, 2)],
        "speed_ms": round(speed, 2),
        "azimuth_deg": round(float(np.degrees(np.arctan2(v0[1], v0[0]))), 1),
        "elevation_deg": round(float(np.degrees(np.arcsin(np.clip(vz / speed, -1, 1)))), 1),
        "apex_m": round(float(apex), 2),
        "curve_ms2": round(curve, 2),
        "airtime_s": round(float(t_land), 2),
        "duration_s": round(float(t[-1]), 2),
        "end": [round(float(end[0]), 2), round(float(end[1]), 2), round(float(end[2]), 2)],
        "end_speed_ms": round(float(np.linalg.norm(end_v)), 2),
        "end_height_m": round(float(end[2]), 2),
        "reproj_rms_px": round(rms, 1),
        "n_obs": int(n),
    }


# --------------------------------------------------------------------------
# per-video processing


def technique(apex: float) -> str:
    if apex < APEX_GROUND:
        return "ground"
    if apex < APEX_DRIVEN:
        return "driven"
    return "lofted"


def process(vid: str, reg_entry: dict, args) -> dict | None:
    wd = work_dir(vid)
    cp = wd / "calib.json"
    pp = wd / "poses.npz"
    tp = wd / "tracks.npz"
    ip = wd / "identity.json"
    for p in (cp, pp, tp, ip):
        if not p.exists():
            print(f"[ballistics] {vid}: missing {p.name} — run the earlier stages")
            return None

    cal = json.loads(cp.read_text())
    with np.load(pp) as z:
        poses = {k: z[k] for k in z.files}
    with np.load(tp) as z:
        trk, frm, xy = z["track"], z["frame"], z["xy"]
        kind = z["kind"] if "kind" in z.files else np.zeros(len(trk), np.int8)
    ident = json.loads(ip.read_text())

    fps = float(reg_entry["analysis"]["fps"])
    dt = 1.0 / fps
    n_ana = int(reg_entry["analysis"]["frames"])

    cam = lift_camera(vid, cal, poses)
    if not cam["frames"]:
        print(f"[ballistics] {vid}: camera could not be lifted — no ball height")
        return None

    # player tracks on a dense (frame, track) grid
    player_ids = sorted({int(t) for t in np.unique(trk[kind == 0])})
    col = {t: i for i, t in enumerate(player_ids)}
    K = len(player_ids)
    X = np.full((n_ana, K), np.nan)
    Y = np.full((n_ana, K), np.nan)
    sel = kind == 0
    for t, f, p in zip(trk[sel], frm[sel], xy[sel]):
        if 0 <= f < n_ana:
            X[f, col[int(t)]] = p[0]
            Y[f, col[int(t)]] = p[1]

    team_of: dict[int, str | None] = {}
    for rec in ident.get("tracks", []):
        team_of[int(rec["track"])] = rec.get("team")

    us, px, ball_note = ball_pixels(vid, reg_entry, n_ana)
    if us.size == 0:
        return {"vid": vid, "camera": cam["validation"], "flights": [],
                "tracks": [], "note": ball_note}

    gxy = ground_xy(cam, us, px)
    poss = possessions(us, gxy, X, Y, dt)

    def nearest(u: float, xy_: tuple[float, float]) -> tuple[int | None, float]:
        pxs, pys = player_at(X, Y, u)
        d = np.hypot(pxs - xy_[0], pys - xy_[1])
        if not np.any(np.isfinite(d)):
            return None, float("inf")
        j = int(np.nanargmin(d))
        return j, float(d[j])

    flights: list[dict] = []
    n = len(us)
    cands = launch_candidates(us, gxy, dt)
    used_to = 0
    for a in cands:
        if a < used_to or a + MIN_FLIGHT_SAMPLES > n:
            continue
        j0, d0 = nearest(float(us[a]), (gxy[a, 0], gxy[a, 1]))
        anchor = None
        if j0 is not None and d0 <= STRUCK_BY_M and np.isfinite(gxy[a, 0]):
            pxs, pys = player_at(X, Y, float(us[a]))
            anchor = np.array([pxs[j0], pys[j0]])
        # Grow the window while one arc still explains the pixels. The fit's
        # own reprojection error is the segmentation criterion; nothing else
        # decides where a flight ends.
        best = None
        best_rms = float("inf")
        w = MIN_FLIGHT_SAMPLES
        while a + w <= n and (us[a + w - 1] - us[a]) * dt <= MAX_FLIGHT_S:
            fit = fit_flight(cam, us[a:a + w], px[a:a + w], dt, anchor)
            if fit is None:
                break
            rms = fit["reproj_rms_px"]
            # One arc, and only one. Growing past the next contact shows up as
            # the error jumping rather than creeping, which is the signal the
            # window has swallowed a second event.
            if rms > GROW_RMS_PX or rms > 1.6 * best_rms + 2.0:
                break
            best_rms = min(best_rms, rms)
            best = (fit, w)
            w += 2
        if best is None:
            continue
        fit, w = best
        b = a + w - 1
        dist = float(np.hypot(fit["end"][0] - fit["p0"][0],
                              fit["end"][1] - fit["p0"][1]))
        if dist < MIN_FLIGHT_M or fit["speed_ms"] < MIN_LAUNCH_MS:
            continue
        j1, d1 = nearest(float(us[b]), (fit["end"][0], fit["end"][1]))
        t_from = player_ids[j0] if (j0 is not None and d0 <= STRUCK_BY_M) else None
        t_to = player_ids[j1] if (j1 is not None and d1 <= POSSESSION_M) else None
        team_a = team_of.get(t_from) if t_from is not None else None
        team_b = team_of.get(t_to) if t_to is not None else None
        # Where the receiver was standing when the ball was struck. Comparing
        # the arrival with where they ended up would measure nothing — they got
        # there, that is why they are the receiver. What a passer controls is
        # the SIDEWAYS error: a receiver can run along a pass, and cannot run
        # across one.
        miss = None
        if t_to is not None:
            pxs, pys = player_at(X, Y, float(us[a]))
            rx, ry = pxs[j1], pys[j1]
            if np.isfinite(rx):
                dx = fit["end"][0] - rx
                dy = fit["end"][1] - ry
                ux = (fit["end"][0] - fit["p0"][0]) / max(dist, 1e-6)
                uy = (fit["end"][1] - fit["p0"][1]) / max(dist, 1e-6)
                miss = {
                    "perp_m": round(abs(-uy * dx + ux * dy), 2),
                    "along_m": round(ux * dx + uy * dy, 2),
                }
        used_to = b
        flights.append({
            **fit,
            "frame": round(float(us[a]), 2),
            "t": round(float(us[a]) * dt, 2),
            "from_track": t_from,
            "to_track": t_to,
            "from_team": team_a,
            "to_team": team_b,
            "completed": (team_a is not None and team_b is not None
                          and team_a == team_b),
            "distance_m": round(dist, 1),
            "technique": technique(fit["apex_m"]),
            "miss": miss,
        })

    # ---- per-track aggregates -------------------------------------------
    by_track: dict[int, dict] = {}
    for fl in flights:
        for key, bucket in (("from_track", "launch"), ("to_track", "arrivals")):
            t = fl[key]
            if t is None:
                continue           # nobody was close enough to name
            r = by_track.setdefault(t, {"track": t, "launch": [], "arrivals": []})
            r[bucket].append(fl)

    tracks_out = []
    for t, r in sorted(by_track.items()):
        L = r["launch"]
        A = r["arrivals"]
        rec = {"track": t}
        if L:
            apex = np.array([f["apex_m"] for f in L])
            spd = np.array([f["speed_ms"] for f in L])
            elev = np.array([f["elevation_deg"] for f in L])
            curve = np.array([abs(f["curve_ms2"]) for f in L])
            perp = np.array([f["miss"]["perp_m"] for f in L
                             if f["miss"] and f["completed"]])
            rng = np.array([f["distance_m"] for f in L if f["completed"]])
            rec["launch"] = {
                "n": len(L),
                "speed_ms": round(float(np.median(spd)), 2),
                "elevation_deg": round(float(np.median(elev)), 1),
                "apex_m": round(float(np.median(apex)), 2),
                "curve_ms2": round(float(np.median(curve)), 2),
                "aerial_share": round(float(np.mean(apex >= APEX_GROUND)), 3),
                "lofted_share": round(float(np.mean(apex >= APEX_DRIVEN)), 3),
                "by_technique": {k: int(sum(1 for f in L if f["technique"] == k))
                                 for k in ("ground", "driven", "lofted")},
            }
            if perp.size and rng.size:
                # release accuracy as an ANGLE: the perpendicular miss divided
                # by the range it was struck over. This is the quantity the
                # simulator needs, and it is scale-free, so a 6 m pass and a
                # 30 m pass are the same measurement of the same skill.
                sig = float(np.sqrt(np.mean((perp / np.maximum(rng, 1.0)) ** 2)))
                rec["launch"]["sigma_rad"] = round(sig, 4)
                rec["launch"]["sigma_n"] = int(perp.size)
        if A:
            kept = [f for f in A if f["completed"]]
            rec["reception"] = {
                "n": len(A),
                "controlled": len(kept),
                "arrival_speed_ms": round(float(np.median(
                    [f["end_speed_ms"] for f in A])), 2),
                "arrival_height_m": round(float(np.median(
                    [f["end_height_m"] for f in A])), 2),
            }
        if len(rec) > 1:
            tracks_out.append(rec)

    pop = population(flights)
    cam["validation"]["interpolation"] = interp_check(cam, reg_entry, vid)
    note = (f"{ball_note}, {len(poss)} possessions, {len(flights)} flights fitted")
    print(f"[ballistics] {vid}: {note}")
    v = cam["validation"]
    print(f"[ballistics] {vid}: camera lift held out "
          f"{v.get('heldout_height_error_m')} m of height "
          f"({v.get('heldout_hip', {}) or {}})")
    if flights:
        by_t = {k: sum(1 for f in flights if f["technique"] == k)
                for k in ("ground", "driven", "lofted")}
        print(f"[ballistics] {vid}: technique {by_t}, "
              f"median reprojection {np.median([f['reproj_rms_px'] for f in flights]):.1f} px")

    return {
        "vid": vid,
        "fps": fps,
        "camera": cam["validation"],
        "flights": flights,
        "tracks": tracks_out,
        "population": pop,
        "params": {
            "possession_m": POSSESSION_M, "min_flight_samples": MIN_FLIGHT_SAMPLES,
            "min_flight_m": MIN_FLIGHT_M, "apex_ground_m": APEX_GROUND,
            "apex_driven_m": APEX_DRIVEN, "max_reproj_px": MAX_REPROJ_PX,
        },
        "note": note,
    }


def population(flights: list[dict]) -> dict:
    """What this footage says about footballers in general, not about one."""
    if not flights:
        return {"n": 0}
    apex = np.array([f["apex_m"] for f in flights])
    spd = np.array([f["speed_ms"] for f in flights])
    elev = np.array([f["elevation_deg"] for f in flights])
    dist = np.array([f["distance_m"] for f in flights])
    curve = np.array([abs(f["curve_ms2"]) for f in flights])
    perp = np.array([f["miss"]["perp_m"] for f in flights
                     if f["miss"] and f["completed"]])
    rng = np.array([f["distance_m"] for f in flights
                    if f["miss"] and f["completed"]])
    out = {
        "n": len(flights),
        "speed_ms": {"median": round(float(np.median(spd)), 2),
                     "p90": round(float(np.percentile(spd, 90)), 2)},
        "elevation_deg": {"median": round(float(np.median(elev)), 1),
                          "p90": round(float(np.percentile(elev, 90)), 1)},
        "apex_m": {"median": round(float(np.median(apex)), 2),
                   "p90": round(float(np.percentile(apex, 90)), 2)},
        "distance_m": {"median": round(float(np.median(dist)), 1)},
        "curve_ms2": {"median": round(float(np.median(curve)), 2),
                      "p90": round(float(np.percentile(curve, 90)), 2)},
        "aerial_share": round(float(np.mean(apex >= APEX_GROUND)), 3),
        "lofted_share": round(float(np.mean(apex >= APEX_DRIVEN)), 3),
        "by_technique": {k: int(sum(1 for f in flights if f["technique"] == k))
                         for k in ("ground", "driven", "lofted")},
    }
    named = [f for f in flights if f["to_track"] is not None]
    if named:
        kept = [f for f in named if f["completed"]]
        out["reception"] = {
            "n": len(named),
            "controlled": len(kept),
            "rate": round(len(kept) / len(named), 3),
            "arrival_speed_ms": {
                "median": round(float(np.median([f["end_speed_ms"] for f in named])), 2),
                "p90": round(float(np.percentile([f["end_speed_ms"] for f in named], 90)), 2),
            },
            "arrival_height_m": {
                "median": round(float(np.median([f["end_height_m"] for f in named])), 2),
                "p90": round(float(np.percentile([f["end_height_m"] for f in named], 90)), 2),
            },
        }
    out["attributed"] = int(sum(1 for f in flights if f["from_track"] is not None))
    if perp.size:
        out["sigma_rad"] = {
            "value": round(float(np.sqrt(np.mean((perp / np.maximum(rng, 1.0)) ** 2))), 4),
            "n": int(perp.size),
        }
    # speed as a function of range: the regression the simulator uses to pick
    # how hard to strike a ball it wants to travel d metres.
    if len(flights) >= 4:
        A = np.c_[np.ones(len(dist)), dist]
        coef, *_ = np.linalg.lstsq(A, spd, rcond=None)
        pred = A @ coef
        ss = float(np.sum((spd - pred) ** 2))
        tot = float(np.sum((spd - spd.mean()) ** 2))
        out["speed_vs_range"] = {
            "intercept_ms": round(float(coef[0]), 2),
            "slope_ms_per_m": round(float(coef[1]), 3),
            "r2": round(1 - ss / tot, 3) if tot > 0 else None,
            "n": len(flights),
            "valid_over_m": [round(float(dist.min()), 1), round(float(dist.max()), 1)],
            "note": "DESCRIPTIVE ONLY. Fitted over a narrow range of distances, "
                    "so extrapolating it to a 40 m ball gives a nonsense speed. "
                    "The simulator solves the launch speed from the ball model "
                    "instead, and this line is what that solution is checked "
                    "against inside the range it was measured over.",
        }
    return out


# --------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("vids", nargs="*", help="video ids (default: all registered)")
    ap.add_argument("--redo", action="store_true", help="ignore existing output")
    args = ap.parse_args()

    if least_squares is None:
        print("[ballistics] scipy is required for the trajectory fit", file=sys.stderr)
        return 2

    reg = {v["vid"]: v for v in load_registry()["videos"]}
    vids = args.vids or sorted(reg)
    failed = 0
    for vid in vids:
        if vid not in reg:
            print(f"[ballistics] {vid}: not registered", file=sys.stderr)
            failed += 1
            continue
        out = work_dir(vid) / "ballistics.json"
        if out.exists() and not args.redo:
            print(f"[ballistics] {vid}: {out.name} exists — --redo to refit")
            continue
        try:
            res = process(vid, reg[vid], args)
        except Exception as e:                             # noqa: BLE001
            print(f"[ballistics] {vid}: {type(e).__name__}: {e}", file=sys.stderr)
            failed += 1
            continue
        if res is None:
            failed += 1
            continue
        out.write_text(json.dumps(res, indent=1))
        print(f"[ballistics] {vid}: -> {out}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
