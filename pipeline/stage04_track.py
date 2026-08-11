#!/usr/bin/env python
"""Stage 04 — SAM3 masklets + calibration -> pitch-space tracks with kinematics.

SAM3 gives us a stable id per masklet, which is most of a tracker already. What
it does not give us is metres, and it does not survive occlusion: a masklet that
walks behind a defender comes back with a new id. This stage supplies both.

    masks/frame_%05d.npz  (ids, boxes, cls)      stage02
    calib.json            (H, per-frame pan)     stage01 / stage01b
      -> bbox bottom-centre as the ground contact point
      -> pan-corrected, projected through H to pitch metres
      -> off-pitch and homography-blow-up detections dropped
      -> fragments bridged across short occlusions (time + distance + kit)
      -> resampled to FPS_KINEMATIC, Savitzky-Golay smoothed, differentiated
      -> data/work/<vid>/tracks.npz  +  tracks_summary.json

    python pipeline/stage04_track.py                 # every registered video
    python pipeline/stage04_track.py SNGS-021 --redo
    python pipeline/stage04_track.py --no-kit        # skip frame decoding

GROUND CONTACT
    The bottom-centre of the bounding box is taken as the point where the
    player meets the grass. This is the standard monocular assumption: a
    single homography maps the *pitch plane* to the image, so only points on
    that plane can be inverted, and the only part of a standing player on it is
    their feet. It fails exactly when the assumption does — a player in the air
    (jump, header, dive) projects to where their feet would be if they were
    standing at that image row, i.e. long. Nothing in this stage can fix that;
    stage09 measures it against ground truth.

PAN CONVENTION
    calib.json's optional `pan` holds, per analysis frame, the pixel offset of
    that frame's content relative to the frame H was fitted on. We therefore
    subtract it before projecting:  u_ref = u - dx[f],  v_ref = v - dy[f].
    If stage01b ever adopts the opposite sign, `--pan-invert` flips it without
    a re-fit. The `img` and `box` columns in the output are the *observed*
    pixels, uncorrected, because stage05 crops the actual frame with them.

DEGRADATION
    If `H` is null or calib.json is absent the stage still runs: `xy`, `speed`,
    `accel` and `heading` come out NaN while `img` and `box` stay populated, so
    downstream stages lose metres but not tracks. Every consumer of tracks.npz
    must therefore use nan-aware reductions.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
from scipy.signal import savgol_filter

sys.path.insert(0, str(Path(__file__).parent))
from config import (FPS_KINEMATIC, MAX_PLAUSIBLE_SPEED, MIN_TRACK_SECONDS,
                    PITCH_LENGTH, PITCH_WIDTH, load_registry, video_entry,
                    work_dir)

# --- gates -----------------------------------------------------------------

PITCH_MARGIN_M = 3.0        # keep the technical area and a wide throw-in
BALL_MAX_SPEED = 35.0       # a struck ball clears 30 m/s; the player guard would eat it
MAX_CONSEC_DROPS = 3        # consecutive speed-guard rejections before re-anchoring

BRIDGE_SECONDS = 0.6        # a masklet lost behind a body is back inside this
BRIDGE_METRES = 3.0         # residual error allowed on the extrapolated position
BRIDGE_BOX_HEIGHTS = 1.7    # 3 m in units of standing height, for the no-H path
BRIDGE_HEADROOM = 1.5       # ...or 1.5x the fragment's own travel, whichever is larger
BRIDGE_PX_SPEED_HEIGHTS = 20.0   # sanity ceiling on a pixel-space extrapolation
BRIDGE_TIGHTEN = 0.5        # gate multiplier when kit colour is unknown
EXTRAP_SECONDS = 0.4        # tail window the bridging velocity is fitted over
# Kit agreement is not a fixed CIE76 distance. Measured over the 27 masklets of
# a real broadcast clip, the frame-to-frame dispersion of a track's own kit
# median runs from 12 dE (a tight crop on the shirt) to 44 dE (a loose box that
# keeps swallowing grass), and a threshold that discriminates in the first case
# rejects everything in the second. The gate is therefore K dispersions wide,
# using the dispersion the two fragments themselves exhibit, so a detector that
# crops well gets a sharp test and one that crops badly is told, correctly,
# that colour cannot decide this.
KIT_DE_K = 3.0
KIT_DE_FLOOR = 8.0          # below this the test is measuring JPEG noise
KIT_DE_CEIL = 35.0          # above this colour has stopped discriminating
KIT_SAMPLES = 12            # frames sampled per track for the kit median

MAX_GAP_SECONDS = 0.6       # longer hole -> separate kinematic segment
SG_WINDOW_SECONDS = 0.44    # position window, 11 samples at 25 Hz = one stride
SG_DERIV_SECONDS = 0.80     # velocity/acceleration window; see kinematics()
SG_POLY = 2
ACCEL_CLIP = 12.0           # m/s^2, players; Harper 2019 peaks sit near 8
BALL_ACCEL_CLIP = 400.0     # a boot on a ball is ~100 g for a few ms


# ---------------------------------------------------------------------------
# calibration


def load_calib(wd: Path) -> dict:
    p = wd / "calib.json"
    if not p.exists():
        return {"H": None, "method": None, "pan": None, "rms_m": None,
                "pitch": [PITCH_LENGTH, PITCH_WIDTH]}
    c = json.loads(p.read_text())
    H = np.asarray(c["H"], float) if c.get("H") else None
    # stage01b fits a homography per frame. A single H plus a translation
    # cannot describe a camera that pans and zooms — measured against ground
    # truth the single-H model put players 23 m from where they were, and the
    # per-frame fit puts them 0.15 m out — so when H_frames is present it wins
    # and `pan` is ignored (the per-frame fit already absorbs camera motion).
    Hf = c.get("H_frames")
    H_frames = ([None if h is None else np.asarray(h, float) for h in Hf]
                if Hf else None)
    return {"H": H, "H_frames": H_frames, "method": c.get("method"),
            "pan": None if H_frames else c.get("pan"),
            "rms_m": c.get("rms_m"),
            "pitch": c.get("pitch") or [PITCH_LENGTH, PITCH_WIDTH]}


def project(H: np.ndarray, uv: np.ndarray) -> np.ndarray:
    """Image px -> pitch metres. Degenerate points come back NaN.

    Near the horizon the third homogeneous coordinate crosses zero and the
    projection explodes to +-1e9 metres; those are the blow-ups the margin
    filter is there to catch, so mark them rather than let them alias back
    onto the pitch with the wrong sign.
    """
    n = len(uv)
    if n == 0:
        return np.zeros((0, 2))
    hom = np.concatenate([uv, np.ones((n, 1))], 1) @ H.T
    w = hom[:, 2]
    bad = np.abs(w) < 1e-9
    w = np.where(bad, np.nan, w)
    return np.stack([hom[:, 0] / w, hom[:, 1] / w], 1)


# ---------------------------------------------------------------------------
# masks


def mask_files(wd: Path) -> list[tuple[int, Path]]:
    out = []
    for p in sorted((wd / "masks").glob("frame_*.npz")):
        try:
            out.append((int(p.stem.split("_")[1]), p))
        except (IndexError, ValueError):
            continue
    return sorted(out)


def read_detections(wd: Path) -> dict:
    """Flat detection table over every mask file. Filename index is the frame."""
    frame, ids, boxes, scores, cls, slot = [], [], [], [], [], []
    for fi, p in mask_files(wd):
        with np.load(p) as z:
            if "ids" not in z.files or len(z["ids"]) == 0:
                continue
            n = len(z["ids"])
            frame.append(np.full(n, fi, np.int64))
            ids.append(z["ids"].astype(np.int64))
            boxes.append(z["boxes"].astype(np.float64))
            scores.append(z["scores"].astype(np.float64)
                          if "scores" in z.files else np.ones(n))
            cls.append(z["cls"].astype(np.int64)
                       if "cls" in z.files else np.zeros(n, np.int64))
            slot.append(np.arange(n, dtype=np.int64))
    if not frame:
        return {"frame": np.zeros(0, np.int64), "id": np.zeros(0, np.int64),
                "box": np.zeros((0, 4)), "score": np.zeros(0),
                "cls": np.zeros(0, np.int64), "slot": np.zeros(0, np.int64)}
    return {"frame": np.concatenate(frame), "id": np.concatenate(ids),
            "box": np.concatenate(boxes), "score": np.concatenate(scores),
            "cls": np.concatenate(cls), "slot": np.concatenate(slot)}


def unpack_mask(z, k: int, mrect) -> np.ndarray | None:
    key = f"mask_{k}"
    if key not in z.files:
        return None
    x0, y0, x1, y1 = (int(v) for v in mrect)
    h, w = y1 - y0, x1 - x0
    if h <= 0 or w <= 0:
        return None
    bits = np.unpackbits(z[key])
    if bits.size < h * w:
        return None
    return bits[: h * w].reshape(h, w).astype(bool)


# ---------------------------------------------------------------------------
# kit colour — the only reason this stage opens an image


def _to_lab(px_bgr: np.ndarray) -> np.ndarray:
    """OpenCV 8-bit Lab rescaled to real CIE units so dE means something."""
    import cv2
    lab = cv2.cvtColor(px_bgr.reshape(1, -1, 3).astype(np.uint8),
                       cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float64)
    lab[:, 0] *= 100.0 / 255.0
    lab[:, 1:] -= 128.0
    return lab


def sample_kit(img, box, mask, mrect, is_ball: bool):
    """Median (Lab, BGR) of a detection's shirt pixels, or None."""
    h_img, w_img = img.shape[:2]
    bx0, by0, bx1, by1 = box
    bh = by1 - by0
    # 15%..55% of box height: below the head and hair, above the shorts and the
    # grass that a loose bbox always includes at the feet.
    ry0, ry1 = (by0, by1) if is_ball else (by0 + 0.15 * bh, by0 + 0.55 * bh)
    x0, x1 = int(max(0, np.floor(bx0))), int(min(w_img, np.ceil(bx1)))
    y0, y1 = int(max(0, np.floor(ry0))), int(min(h_img, np.ceil(ry1)))
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None

    sel = None
    if mask is not None and mrect is not None:
        mx0, my0 = int(mrect[0]), int(mrect[1])
        cy0, cy1 = max(0, y0 - my0), min(mask.shape[0], y1 - my0)
        cx0, cx1 = max(0, x0 - mx0), min(mask.shape[1], x1 - mx0)
        if cy1 - cy0 >= 2 and cx1 - cx0 >= 2:
            sel = mask[cy0:cy1, cx0:cx1]
            crop = img[my0 + cy0: my0 + cy1, mx0 + cx0: mx0 + cx1]
    if sel is None or sel.sum() < 12:
        crop, sel = img[y0:y1, x0:x1], None

    px = crop[sel] if sel is not None else crop.reshape(-1, 3)
    if len(px) < 12:
        return None
    return np.median(_to_lab(px), 0), np.median(px.astype(np.float64), 0)


def kit_colours(wd: Path, tracks: dict, n_needed: int = KIT_SAMPLES) -> dict:
    """Per-track median kit colour, sampled from the analysis frames.

    A frame is only decoded when it carries a detection of a track that is
    still short of its quota, which keeps a 90-minute video from paying for a
    full decode pass while still covering the two-frame fragments that the
    bridging gate exists to rescue.
    """
    frames_dir = wd / "frames"
    if not frames_dir.exists():
        return {}
    try:
        import cv2
    except ImportError:
        return {}

    want: dict[int, list[int]] = {}
    for tid, tr in tracks.items():
        for k, f in enumerate(tr["frame"]):
            want.setdefault(int(f), []).append(tid)
    got: dict[int, list] = {tid: [] for tid in tracks}
    # detection lookup: (frame, sam3 id) -> (box, slot, cls)
    where = {}
    for tid, tr in tracks.items():
        for k in range(len(tr["frame"])):
            where[(int(tr["frame"][k]), tid)] = (tr["box"][k], int(tr["slot"][k]),
                                                 int(tr["cls"]))

    decoded = 0
    for fi, p in mask_files(wd):
        due = [t for t in want.get(fi, []) if len(got[t]) < n_needed]
        if not due:
            continue
        jpg = frames_dir / f"f_{fi + 1:05d}.jpg"   # frames are 1-based, masks 0-based
        if not jpg.exists():
            continue
        img = cv2.imread(str(jpg))
        if img is None:
            continue
        decoded += 1
        with np.load(p) as z:
            mrects = z["mrects"] if "mrects" in z.files else None
            for tid in due:
                box, slot, c = where[(fi, tid)]
                mr = mrects[slot] if mrects is not None and slot < len(mrects) else None
                mk = unpack_mask(z, slot, mr) if mr is not None else None
                s = sample_kit(img, box, mk, mr, c == 1)
                if s is not None:
                    got[tid].append(s)

    out = {}
    for tid, samples in got.items():
        if not samples:
            continue
        A = np.stack([s[0] for s in samples])
        lab = np.median(A, 0)
        bgr = np.median(np.stack([s[1] for s in samples]), 0)
        b, g, r = (int(np.clip(v, 0, 255)) for v in bgr)
        # 68th percentile of the sample-to-median distance: a one-sigma spread
        # that a handful of grass-filled outliers cannot inflate.
        spread = (float(np.percentile(np.linalg.norm(A - lab, axis=1), 68))
                  if len(A) >= 4 else None)
        out[tid] = {"lab": lab, "hex": f"#{r:02x}{g:02x}{b:02x}",
                    "n": len(samples), "spread": spread}
    if decoded:
        print(f"  kit colour from {decoded} decoded frames, "
              f"{len(out)}/{len(tracks)} tracks coloured")
    return out


# ---------------------------------------------------------------------------
# guards


def speed_guard(t: np.ndarray, xy: np.ndarray, ceiling: float) -> np.ndarray:
    """Reject detections implying an impossible step from the last kept one.

    Walks forward against the last *accepted* position rather than the last
    row, so one bad frame does not disqualify the good frame after it. After
    MAX_CONSEC_DROPS rejections in a row the reference is more likely to be the
    outlier than everything it rejects, so we re-anchor on the current point.
    """
    keep = np.ones(len(t), bool)
    if len(t) < 2:
        return keep
    last, consec = 0, 0
    for i in range(1, len(t)):
        dt = t[i] - t[last]
        if dt <= 0:                      # duplicate frame for one masklet id
            keep[i] = False
            continue
        if np.hypot(*(xy[i] - xy[last])) / dt > ceiling:
            consec += 1
            if consec >= MAX_CONSEC_DROPS:
                last, consec = i, 0      # re-anchor
            else:
                keep[i] = False
            continue
        last, consec = i, 0
    return keep


def tail_velocity(t: np.ndarray, p: np.ndarray, ceiling: float) -> np.ndarray:
    """Least-squares velocity over the final EXTRAP_SECONDS of a fragment."""
    if len(t) < 2:
        return np.zeros(2)
    m = t >= t[-1] - EXTRAP_SECONDS
    if m.sum() < 2:
        m = np.zeros(len(t), bool)
        m[-2:] = True
    tt, pp = t[m], p[m]
    A = np.stack([tt - tt.mean(), np.ones(len(tt))], 1)
    sol, *_ = np.linalg.lstsq(A, pp - pp.mean(0), rcond=None)
    v = sol[0]
    s = float(np.hypot(*v))
    return v * (ceiling / s) if s > ceiling else v


# ---------------------------------------------------------------------------
# fragment bridging


def bridge(tracks: dict, kit: dict, have_H: bool,
           kit_spread: float | None = None) -> tuple[dict, dict]:
    """Merge fragments of the same object across a short occlusion.

    THE GATE. Fragment B is joined to fragment A when all of:
      * same class (a ball is never the continuation of a player);
      * A ends before B starts, and the hole is <= BRIDGE_SECONDS (0.6 s —
        about what a body-width occlusion or a SAM3 re-prompt costs, and short
        enough that a genuine substitution of one player for another in the
        same place is unlikely);
      * B's first position is within BRIDGE_METRES (3 m) of A's position
        extrapolated at constant velocity to B's first timestamp. 3 m over
        0.6 s is 5 m/s of *residual* error after extrapolation, which is
        deliberately loose, because
      * their kit medians agree to within KIT_DE_K times the colour dispersion
        those two fragments actually exhibit, floored and capped by
        KIT_DE_FLOOR / KIT_DE_CEIL. This is meant to be the discriminating
        term, and it is exactly as discriminating as the detector's boxes
        allow — see the KIT_DE_K comment. When either kit is unknown the test
        cannot run at all, so the distance gate is tightened by BRIDGE_TIGHTEN
        rather than geometry being trusted on its own.

    Without a homography the distance test runs in pixels on the pan-corrected
    point — not the observed one, because a broadcast camera can travel 100 px
    in the 0.6 s the gate allows and would swamp a 35 px gate by itself. The
    gate is the larger of BRIDGE_BOX_HEIGHTS standing heights (3 m expressed in
    the only unit left) and BRIDGE_HEADROOM times the fragment's own travel
    over the gap. The second term is not padding: a bounding box measures
    pixels per metre of *height*, while a player crossing the frame moves
    through pixels per metre of *lateral* ground, and on an oblique broadcast
    view the second is 3-6x the first. Scaling by what the fragment was
    already doing recovers that anisotropy without a homography to measure it.

    Candidates are taken cheapest-first (normalised distance + gap + colour),
    and a merge is only accepted while A is still the tail of its chain and B
    still the head of its, which lets A->B->C chain and forbids forks.
    """
    ids = sorted(tracks)
    parent = {t: t for t in ids}

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    comp = {t: {"first": tracks[t]["t"][0], "last": tracks[t]["t"][-1],
                "head": t, "tail": t} for t in ids}

    cands = []
    for a in ids:
        A = tracks[a]
        ceil_a = BALL_MAX_SPEED if A["cls"] == 1 else MAX_PLAUSIBLE_SPEED
        if have_H:
            base = BRIDGE_METRES
            pa, va = A["xy"], tail_velocity(A["t"], A["xy"], ceil_a)
        else:
            bh = float(np.median(A["box"][:, 3] - A["box"][:, 1]))
            base = max(BRIDGE_BOX_HEIGHTS * bh, 8.0)
            pa = A["ref"]
            va = tail_velocity(A["t"], A["ref"], BRIDGE_PX_SPEED_HEIGHTS * bh)
        speed_a = float(np.hypot(*va))
        for b in ids:
            if b == a or tracks[b]["cls"] != A["cls"]:
                continue
            B = tracks[b]
            gap = B["t"][0] - A["t"][-1]
            if not (0 < gap <= BRIDGE_SECONDS):
                continue
            pred = pa[-1] + va * gap
            pb = (B["xy"] if have_H else B["ref"])[0]
            dist = float(np.hypot(*(pred - pb)))
            # metres are already isotropic; only the pixel gate needs the
            # fragment's own travel to stand in for the unknown local scale.
            gate = base if have_H else max(base, BRIDGE_HEADROOM * speed_a * gap)
            ka, kb = kit.get(a), kit.get(b)
            if ka is not None and kb is not None:
                de = float(np.linalg.norm(ka["lab"] - kb["lab"]))
                sp = [s for s in (ka.get("spread"), kb.get("spread")) if s]
                disp = float(np.mean(sp)) if sp else (kit_spread or KIT_DE_FLOOR)
                de_max = float(np.clip(KIT_DE_K * disp, KIT_DE_FLOOR, KIT_DE_CEIL))
                if de > de_max:
                    continue
                lim, colour_cost = gate, de / de_max
            else:
                de, lim, colour_cost = None, gate * BRIDGE_TIGHTEN, 1.0
            if dist > lim:
                continue
            cands.append((dist / lim + gap / BRIDGE_SECONDS + 0.5 * colour_cost,
                          a, b, dist, gap, de))

    merges: dict[int, list[int]] = {}
    for _, a, b, *_rest in sorted(cands, key=lambda c: (c[0], c[1], c[2])):
        ra, rb = find(a), find(b)
        if ra == rb:
            continue
        if comp[ra]["tail"] != a or comp[rb]["head"] != b:
            continue                      # only tail-to-head, no forks
        if comp[rb]["first"] <= comp[ra]["last"]:
            continue                      # chains must stay time-disjoint
        keep, gone = (ra, rb) if comp[ra]["first"] <= comp[rb]["first"] else (rb, ra)
        parent[gone] = keep
        comp[keep] = {"first": min(comp[ra]["first"], comp[rb]["first"]),
                      "last": max(comp[ra]["last"], comp[rb]["last"]),
                      "head": comp[ra]["head"] if comp[ra]["first"] <= comp[rb]["first"]
                      else comp[rb]["head"],
                      "tail": comp[rb]["tail"] if comp[rb]["last"] >= comp[ra]["last"]
                      else comp[ra]["tail"]}

    groups: dict[int, list[int]] = {}
    for t in ids:
        groups.setdefault(find(t), []).append(t)

    out = {}
    for root, members in groups.items():
        # the surviving id is the earliest fragment's, so a track keeps the
        # masklet id it was first seen under.
        members.sort(key=lambda m: (tracks[m]["t"][0], m))
        head = members[0]
        if len(members) > 1:
            merges[head] = members[1:]
        cat = {k: np.concatenate([tracks[m][k] for m in members])
               for k in ("frame", "t", "xy", "img", "ref", "box", "score", "slot")}
        order = np.argsort(cat["frame"], kind="stable")
        cat = {k: v[order] for k, v in cat.items()}
        cat["cls"] = tracks[head]["cls"]
        out[head] = cat
    return out, merges


# ---------------------------------------------------------------------------
# kinematics


def _fit_window(want: int, n: int) -> int:
    """Largest odd window <= min(want, n); 0 when the segment is too short."""
    w = min(want, n if n % 2 else n - 1)
    return w if w >= 5 else 0


def kinematics(t: np.ndarray, xy: np.ndarray, fps_k: float, is_ball: bool,
               win_s: float, der_s: float, max_gap: float) -> dict:
    """Resample to a uniform grid, smooth, differentiate, sample back.

    Detections arrive at FPS_ANALYSIS on an irregular grid (masklets drop
    frames). Differentiating that directly makes the derivative a function of
    which frames happened to survive, so each contiguous run is lifted onto a
    uniform FPS_KINEMATIC grid first. Holes longer than max_gap are not
    interpolated across — each side becomes its own segment, so a two-second
    occlusion cannot manufacture a straight line at whatever speed closes it.

    TWO WINDOWS, both Savitzky-Golay of order 2.

    Position, win_s = 0.44 s (11 samples at 25 Hz). Order 2 reproduces any
    locally quadratic trajectory exactly, so a constant-acceleration sprint
    passes through unattenuated however wide the window — the failure mode of
    a moving average, which really would shave the peak off a 7 m/s run, does
    not apply. Measured on a synthetic 0 -> 7 m/s sprint the recovered peak is
    7.04 m/s. What the window removes is the ~2.3 Hz stride oscillation of the
    bbox foot point (the box bottom rises and falls with each ground contact)
    and the per-frame homography jitter; 0.44 s is one stride cycle at sprint
    cadence, so exactly one period is averaged out. Schafer's (2011) cutoff for
    order 2 over 11 samples lands near 2.4 Hz — above everything present in a
    centre-of-mass path, below the stride artefact.

    Derivatives, der_s = 0.80 s, taken as the analytic derivative of the local
    polynomial rather than a finite difference of the smoothed series. Both
    choices are load-bearing. Monocular foot-point noise is 15-25 cm in pitch
    metres at broadcast range, and differentiating twice amplifies it hard: at
    sigma = 0.15 m, np.gradient over the 0.44 s position fit returns a 95th
    percentile acceleration of 18.7 m/s^2 against a true 3.5, while the SG
    derivative over 0.80 s returns 3.8 and holds 4.1 even at sigma = 0.25 m.
    The wider window costs a little peak deceleration (5.3 against a true 6.0)
    and that is the trade accepted here: a peak decel biased 10% low is worth
    far more than one inflated fivefold by noise. Peak speed over the same
    sweep stays within 7.1-7.8 m/s of a true 7.0.

    The ball keeps the 0.44 s window for its derivatives: it is a small,
    well-localised object whose events (a struck pass) last a few tenths of a
    second, so the player's noise/latency trade does not apply to it.

    NOTE FOR STAGE 06. Distance covered should be integrated from `speed`, not
    measured as the polyline length of `xy`. Position noise inflates a path
    length by roughly +11% at sigma = 0.15 m and +17% at 0.25 m however the
    positions are smoothed, whereas the speed series here is conditioned for
    exactly this.
    """
    n = len(t)
    out = {k: np.full(n, np.nan) for k in ("speed", "accel", "heading")}
    out["xy"] = xy.astype(float).copy()
    if n == 0 or not np.isfinite(xy).all():
        return out

    dt_k = 1.0 / fps_k
    v_ceiling = BALL_MAX_SPEED if is_ball else MAX_PLAUSIBLE_SPEED
    a_ceiling = BALL_ACCEL_CLIP if is_ball else ACCEL_CLIP
    want_p = max(5, int(round(win_s * fps_k)) | 1)
    want_d = max(5, int(round((win_s if is_ball else der_s) * fps_k)) | 1)

    cuts = np.where(np.diff(t) > max_gap)[0] + 1
    for seg in np.split(np.arange(n), cuts):
        if len(seg) < 2:
            continue                                # lone detection: no derivative
        ts = t[seg]
        n_g = int(round((ts[-1] - ts[0]) * fps_k)) + 1
        if n_g < 2:
            continue
        tg = ts[0] + np.arange(n_g) * dt_k
        gx = np.interp(tg, ts, xy[seg, 0])
        gy = np.interp(tg, ts, xy[seg, 1])

        wp = _fit_window(want_p, n_g)
        sx = savgol_filter(gx, wp, SG_POLY) if wp else gx
        sy = savgol_filter(gy, wp, SG_POLY) if wp else gy

        # derivatives come off the raw grid, not off sx/sy: cascading a second
        # least-squares fit onto the first would smooth twice and lag twice.
        wd = _fit_window(want_d, n_g)
        if wd:
            vx = savgol_filter(gx, wd, SG_POLY, deriv=1, delta=dt_k)
            vy = savgol_filter(gy, wd, SG_POLY, deriv=1, delta=dt_k)
        else:
            vx, vy = np.gradient(gx, dt_k), np.gradient(gy, dt_k)
        sp = np.hypot(vx, vy)
        # Do NOT clip to the ceiling. Clipping turns "this track is wrong here"
        # into "this player ran at exactly 11.00 m/s", and that value then flows
        # into top_speed as if it had been observed — every track in the first
        # run reported a 99th-percentile speed of exactly the ceiling. An
        # implausible speed is missing data, so it is marked as such and the
        # metric layer drops it and reports lower coverage.
        bad = sp > v_ceiling
        sp = np.where(bad, np.nan, sp)
        # signed along-path acceleration: a . v_hat is identically d|v|/dt
        with np.errstate(invalid="ignore"):
            filled = np.where(bad, np.nan, sp)
            if np.isnan(filled).all():
                ac = np.full_like(sp, np.nan)
            else:
                # interpolate across the gaps only to differentiate, then put
                # the gaps back — a derivative needs a continuous series, but
                # the answer over a gap is still unknown
                idx = np.arange(len(sp))
                good = ~np.isnan(filled)
                tmp = np.interp(idx, idx[good], filled[good])
                ac = savgol_filter(tmp, wd, SG_POLY, deriv=1, delta=dt_k) if wd \
                    else np.gradient(tmp, dt_k)
                ac = np.where(bad, np.nan, np.clip(ac, -a_ceiling, a_ceiling))

        out["xy"][seg, 0] = np.interp(ts, tg, sx)
        out["xy"][seg, 1] = np.interp(ts, tg, sy)
        out["speed"][seg] = np.interp(ts, tg, sp)
        out["accel"][seg] = np.interp(ts, tg, ac)
        out["heading"][seg] = np.arctan2(np.interp(ts, tg, vy),
                                         np.interp(ts, tg, vx))
    return out


# ---------------------------------------------------------------------------
# one video


def run(vid: str, args) -> bool:
    entry = video_entry(vid)
    wd = work_dir(vid)
    out_npz = wd / "tracks.npz"
    out_json = wd / "tracks_summary.json"

    files = mask_files(wd)
    if not files:
        print(f"[stage04 {vid}] no masks — run stage02 first")
        return False

    newest = max([p.stat().st_mtime for _, p in files]
                 + [(wd / "calib.json").stat().st_mtime
                    if (wd / "calib.json").exists() else 0.0])
    if out_npz.exists() and out_npz.stat().st_mtime > newest and not args.redo:
        print(f"[stage04 {vid}] up to date ({out_npz.name})")
        return True

    fps_a = float(entry["analysis"]["fps"])
    fps_k = float(args.fps_kinematic)
    cal = load_calib(wd)
    H = cal["H"]
    pan = cal["pan"]
    n_frames = int(entry["analysis"]["frames"] or (files[-1][0] + 1))

    det = read_detections(wd)
    n_det0 = len(det["frame"])
    if n_det0 == 0:
        print(f"[stage04 {vid}] masks are empty")
        return False

    # -- ground contact + pan correction ------------------------------------
    img_pt = np.stack([(det["box"][:, 0] + det["box"][:, 2]) * 0.5,
                       det["box"][:, 3]], 1)          # bottom-centre
    ref_pt = img_pt.copy()
    if pan and pan.get("dx") is not None:
        dx = np.asarray(pan["dx"], float)
        dy = np.asarray(pan.get("dy") or np.zeros_like(dx), float)
        pad = max(0, n_frames - len(dx))
        dx = np.concatenate([dx, np.zeros(pad)])
        dy = np.concatenate([dy, np.zeros(max(0, n_frames - len(dy)))])
        f = np.clip(det["frame"], 0, len(dx) - 1)
        s = -1.0 if args.pan_invert else 1.0
        ref_pt[:, 0] -= s * dx[f]
        ref_pt[:, 1] -= s * dy[np.clip(det["frame"], 0, len(dy) - 1)]

    H_frames = cal.get("H_frames")
    have_H = H is not None or H_frames is not None
    if H_frames is not None:
        # per-frame homography: project each frame's detections with its own H,
        # and leave detections on frames that never got a fit as NaN so the
        # margin filter drops them rather than inventing a position
        xy = np.full((n_det0, 2), np.nan)
        fr = np.clip(det["frame"], 0, len(H_frames) - 1)
        for f in np.unique(fr):
            Hf = H_frames[int(f)]
            if Hf is None:
                continue
            sel = np.flatnonzero(fr == f)
            xy[sel] = project(Hf, ref_pt[sel])
    elif have_H:
        xy = project(H, ref_pt)
    else:
        xy = np.full((n_det0, 2), np.nan)
        print(f"[stage04 {vid}] no homography — emitting image-space tracks only")

    if have_H:
        lo_x, hi_x = -PITCH_MARGIN_M, cal["pitch"][0] + PITCH_MARGIN_M
        lo_y, hi_y = -PITCH_MARGIN_M, cal["pitch"][1] + PITCH_MARGIN_M
        with np.errstate(invalid="ignore"):
            on_pitch = ((xy[:, 0] >= lo_x) & (xy[:, 0] <= hi_x)
                        & (xy[:, 1] >= lo_y) & (xy[:, 1] <= hi_y))
    else:
        on_pitch = np.ones(n_det0, bool)
    n_off = int((~on_pitch).sum())

    # -- group into masklet tracks ------------------------------------------
    tracks: dict[int, dict] = {}
    idx = np.where(on_pitch)[0]
    order = idx[np.lexsort((det["frame"][idx], det["id"][idx]))]
    uid = det["id"][order]
    bounds = np.concatenate([[0], np.where(np.diff(uid) != 0)[0] + 1, [len(uid)]])
    for a, b in zip(bounds[:-1], bounds[1:]):
        sl = order[a:b]
        tid = int(det["id"][sl[0]])
        # a masklet's class is a per-frame vote; ties resolve to person
        c = int(np.bincount(det["cls"][sl].clip(0, 1)).argmax())
        tracks[tid] = {
            "frame": det["frame"][sl].astype(np.int64),
            "t": det["frame"][sl] / fps_a,
            "xy": xy[sl], "img": img_pt[sl], "ref": ref_pt[sl],
            "box": det["box"][sl],
            "score": det["score"][sl], "slot": det["slot"][sl], "cls": c,
        }

    # -- physical-plausibility guard ----------------------------------------
    n_fast = 0
    if have_H:
        for tid in list(tracks):
            tr = tracks[tid]
            ceiling = BALL_MAX_SPEED if tr["cls"] == 1 else MAX_PLAUSIBLE_SPEED
            keep = speed_guard(tr["t"], tr["xy"], ceiling)
            n_fast += int((~keep).sum())
            if keep.sum() == 0:
                del tracks[tid]
                continue
            for k in ("frame", "t", "xy", "img", "ref", "box", "score", "slot"):
                tr[k] = tr[k][keep]

    # -- split identity switches --------------------------------------------
    # The guard re-anchors after a run of rejections, which is right when one
    # detection was bad and wrong when the tracker swapped two players: the
    # re-anchor stitches the two halves into one track and manufactures a
    # teleport. Any step that still implies an impossible speed after the guard
    # is therefore treated as an identity break and the track is cut there. Two
    # honest fragments beat one lying track.
    n_split = 0
    if have_H:
        next_id = max(tracks) + 1 if tracks else 1
        for tid in list(tracks):
            tr = tracks[tid]
            ceiling = BALL_MAX_SPEED if tr["cls"] == 1 else MAX_PLAUSIBLE_SPEED
            t, xy_t = tr["t"], tr["xy"]
            if len(t) < 3:
                continue
            dt = np.diff(t)
            step = np.linalg.norm(np.diff(xy_t, axis=0), axis=1)
            with np.errstate(divide="ignore", invalid="ignore"):
                v = np.where(dt > 0, step / dt, np.inf)
            cuts = np.flatnonzero(v > ceiling) + 1
            if not len(cuts):
                continue
            pieces = np.split(np.arange(len(t)), cuts)
            del tracks[tid]
            for j, piece in enumerate(pieces):
                if len(piece) < 2:
                    continue
                new = tid if j == 0 else next_id
                if j:
                    next_id += 1
                    n_split += 1
                tracks[new] = {k: (tr[k][piece] if isinstance(tr[k], np.ndarray)
                                   else tr[k])
                               for k in tr}
    n_frag = len(tracks)

    # -- bridge fragments ----------------------------------------------------
    kit = {} if args.no_kit else kit_colours(wd, tracks)
    spreads = [k["spread"] for k in kit.values() if k.get("spread")]
    kit_spread = float(np.median(spreads)) if spreads else None
    tracks, merges = bridge(tracks, kit, have_H, kit_spread)
    n_bridged = sum(len(v) for v in merges.values())

    # -- kinematics + length filter -----------------------------------------
    rows, summary = [], []
    for tid in sorted(tracks):
        tr = tracks[tid]
        is_ball = tr["cls"] == 1
        seconds = len(tr["frame"]) / fps_a
        # The ball is exempt: it is one object in the scene, it is invisible
        # for long stretches, and every ball metric downstream needs whatever
        # of it we have.
        if not is_ball and seconds < MIN_TRACK_SECONDS:
            continue
        if is_ball and len(tr["frame"]) < 2:
            continue
        kin = kinematics(tr["t"], tr["xy"], fps_k, is_ball,
                         args.sg_window, args.sg_deriv, args.max_gap)
        n = len(tr["frame"])
        rows.append({
            "track": np.full(n, tid, np.int32),
            "frame": tr["frame"].astype(np.int32),
            "t": tr["t"].astype(np.float32),
            "xy": kin["xy"].astype(np.float32),
            "img": tr["img"].astype(np.float32),
            "box": tr["box"].astype(np.float32),
            "speed": kin["speed"].astype(np.float32),
            "accel": kin["accel"].astype(np.float32),
            "heading": kin["heading"].astype(np.float32),
            "kind": np.full(n, 1 if is_ball else 0, np.int8),
        })
        sp = kin["speed"][np.isfinite(kin["speed"])]
        bh = tr["box"][:, 3] - tr["box"][:, 1]
        summary.append({
            "track": tid,
            "kind": 1 if is_ball else 0,
            "frames": int(n),
            "seconds": round(seconds, 3),
            "span_seconds": round(float(tr["t"][-1] - tr["t"][0]), 3),
            "first_frame": int(tr["frame"][0]),
            "last_frame": int(tr["frame"][-1]),
            "mean_speed": round(float(sp.mean()), 3) if sp.size else None,
            "median_speed": round(float(np.median(sp)), 3) if sp.size else None,
            "top_speed": round(float(np.percentile(sp, 99)), 3) if sp.size else None,
            "box_h_median": round(float(np.median(bh)), 2),
            "box_w_median": round(float(np.median(tr["box"][:, 2] - tr["box"][:, 0])), 2),
            "score_median": round(float(np.median(tr["score"])), 3),
            "kit": kit.get(tid, {}).get("hex"),
            "merged_from": merges.get(tid, []),
            "xy_valid": bool(np.isfinite(kin["xy"]).all()),
        })

    if not rows:
        print(f"[stage04 {vid}] no track survived MIN_TRACK_SECONDS")
        return False

    cat = {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}
    o = np.lexsort((cat["frame"], cat["track"]))
    cat = {k: v[o] for k, v in cat.items()}
    track_ids = np.array(sorted({s["track"] for s in summary}), np.int32)

    np.savez_compressed(out_npz, track=cat["track"], frame=cat["frame"],
                        t=cat["t"], xy=cat["xy"], img=cat["img"], box=cat["box"],
                        speed=cat["speed"], accel=cat["accel"],
                        heading=cat["heading"], kind=cat["kind"],
                        track_ids=track_ids)

    n_players = sum(1 for s in summary if s["kind"] == 0)
    n_balls = len(summary) - n_players
    win_p = max(5, int(round(args.sg_window * fps_k)) | 1)
    win_d = max(5, int(round(args.sg_deriv * fps_k)) | 1)
    out_json.write_text(json.dumps({
        "vid": vid,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "fps_analysis": fps_a,
        "fps_kinematic": fps_k,
        "pitch": cal["pitch"],
        "ground_point": "bbox bottom-centre (monocular pitch-plane assumption)",
        "calibration": {
            "path": "calib.json" if (wd / "calib.json").exists() else None,
            "method": cal["method"],
            "rms_m": cal["rms_m"],
            "homography": bool(have_H),
            "pan_applied": bool(pan and pan.get("dx") is not None),
            "pan_sign": -1 if args.pan_invert else 1,
        },
        "truth_available": bool(entry.get("truth")),
        "truth_used": False,   # positions here are ours; stage09 does the scoring
        "smoothing": {
            "filter": "savitzky-golay",
            "polyorder": SG_POLY,
            "grid_fps": fps_k,
            "position_window_samples": win_p,
            "position_window_seconds": round(win_p / fps_k, 4),
            "derivative_window_samples": win_d,
            "derivative_window_seconds": round(win_d / fps_k, 4),
            "ball_derivative_window_seconds": round(win_p / fps_k, 4),
            "derivative": "analytic derivative of the local polynomial (deriv=1)",
            "max_gap_seconds": args.max_gap,
            "note": ("order 2 reproduces constant-acceleration motion exactly, so a "
                     "7 m/s sprint is recovered at 7.04 m/s; the position window is "
                     "one stride cycle, which removes the bbox foot-point "
                     "oscillation; the wider derivative window keeps peak "
                     "acceleration honest under 15-25 cm foot-point noise"),
            "distance_hint": ("integrate `speed`; the polyline length of `xy` is "
                              "inflated by position noise"),
        },
        "gates": {
            "pitch_margin_m": PITCH_MARGIN_M,
            "max_speed_player_ms": MAX_PLAUSIBLE_SPEED,
            "max_speed_ball_ms": BALL_MAX_SPEED,
            "accel_clip_player": ACCEL_CLIP,
            "accel_clip_ball": BALL_ACCEL_CLIP,
            "min_track_seconds": MIN_TRACK_SECONDS,
            "bridge_seconds": BRIDGE_SECONDS,
            "bridge_metres": BRIDGE_METRES,
            "bridge_box_heights": BRIDGE_BOX_HEIGHTS,
            "bridge_headroom": BRIDGE_HEADROOM,
            "kit_sampled": not args.no_kit and bool(kit),
            "kit_dispersion_de": round(kit_spread, 2) if kit_spread else None,
            "kit_delta_e_max": (round(float(np.clip(KIT_DE_K * kit_spread,
                                                    KIT_DE_FLOOR, KIT_DE_CEIL)), 2)
                                if kit_spread else None),
            "kit_note": ("kit agreement is gated at KIT_DE_K dispersions; a large "
                         "dispersion means the boxes crop poorly and colour is not "
                         "deciding these merges"),
        },
        "counts": {
            "detections_in": int(n_det0),
            "dropped_off_pitch": n_off,
            "dropped_implausible_speed": int(n_fast),
            "masklets": n_frag,
            "bridged_away": int(n_bridged),
            "tracks_out": len(summary),
            "players": n_players,
            "balls": n_balls,
            "rows": int(len(cat["track"])),
            "rows_without_speed": int(np.isnan(cat["speed"]).sum()),
        },
        "tracks": sorted(summary, key=lambda s: -s["frames"]),
    }, indent=1))

    print(f"[stage04 {vid}] {n_det0} det -> {len(summary)} tracks "
          f"({n_players} player, {n_balls} ball) · dropped {n_off} off-pitch, "
          f"{n_fast} too fast · split {n_split} identity switches · "
          f"bridged {n_bridged} fragments · "
          f"{len(cat['track'])} rows -> {out_npz.name}")
    return True


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vids", nargs="*", help="video ids; default every registered video")
    ap.add_argument("--redo", action="store_true", help="recompute even if up to date")
    ap.add_argument("--no-kit", action="store_true",
                    help="skip frame decoding; bridge on geometry alone")
    ap.add_argument("--pan-invert", action="store_true",
                    help="add rather than subtract calib.json's pan offset")
    ap.add_argument("--fps-kinematic", type=float, default=FPS_KINEMATIC,
                    help="uniform grid the kinematics are computed on")
    ap.add_argument("--sg-window", type=float, default=SG_WINDOW_SECONDS,
                    metavar="SEC", help="Savitzky-Golay position window, seconds")
    ap.add_argument("--sg-deriv", type=float, default=SG_DERIV_SECONDS,
                    metavar="SEC", help="Savitzky-Golay derivative window, seconds")
    ap.add_argument("--max-gap", type=float, default=MAX_GAP_SECONDS,
                    metavar="SEC", help="hole above which a track is segmented")
    args = ap.parse_args()

    reg = load_registry()
    known = [v["vid"] for v in reg["videos"]]
    vids = args.vids or known
    unknown = [v for v in vids if v not in known]
    if unknown:
        raise SystemExit(f"not registered: {unknown} — run stage00_ingest.py")
    if not vids:
        raise SystemExit("registry is empty — run stage00_ingest.py")

    ok, failed = 0, []
    for v in vids:
        try:
            good = bool(run(v, args))
        except Exception as exc:              # one bad video must not sink the batch
            print(f"[stage04 {v}] FAILED: {type(exc).__name__}: {exc}", flush=True)
            good = False
        ok += good
        if not good:
            failed.append(v)
    print(f"[stage04] {ok}/{len(vids)} videos tracked")
    if failed:
        # tracks.npz is the input to stages 05-07; reporting success without it
        # makes the orchestrator skip ahead into a cascade of missing files.
        print(f"[stage04] FAILED on: {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
