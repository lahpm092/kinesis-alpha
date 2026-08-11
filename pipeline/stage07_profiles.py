#!/usr/bin/env python
"""Stage 07 — pool per-video observations into cross-video player profiles.

Stages 00-06 answer "what happened in this video". This stage answers "who is
this person, everywhere we have seen them, and how good are they". It is the
only stage that reads every video at once, and the only one that produces the
book the valuation and the UI are priced off.

    python pipeline/stage07_profiles.py                 # every registered video
    python pipeline/stage07_profiles.py SNGS-021        # pool only these
    python pipeline/stage07_profiles.py --redo --link-max 0.40

Reads  data/registry.json
       data/work/<vid>/identity.json      (required — a video without it is skipped)
       data/work/<vid>/observations.json  (metrics; absent = the video contributes
                                           presence but no numbers)
       data/work/<vid>/tracks.npz         (frame spans, for the same-video constraint)
       data/work/<vid>/calib.json         (method + rms for videos.json)
       data/truth/<vid>.json              (optional; scored against, never used to link)
Writes store/players.json, web/public/data/players.json, web/public/data/videos.json

IDENTITY
    Tracks from all videos are clustered with average-linkage agglomeration.
    The pair distance is a weighted blend of three terms, renormalised over
    whichever ones are available:

        embed  0.55   (1 - cos)/2 over identity.json's L2-normalised vector
        kit    0.25   CIE-Lab distance between the two kit signatures
        gait   0.20   1 - exp(-mean(dz^2)/2) over the biomechanical signature
                      (stride frequency, ROMs, angular velocities, trunk lean,
                      asymmetry, top speed, peak acceleration), robustly
                      standardised across the whole pool. identity.json carries
                      no limb lengths, so this scale-free gait signature is what
                      stands in for body proportions.

    The strongest evidence short-circuits the blend: agreeing kit signature plus
    the same confidently-read jersey pulls the distance to 0.05 + 0.25*d. Three
    hard cannot-link constraints are then applied and propagate through the
    linkage (an infinite pair distance survives the Lance-Williams average):

        1. two tracks of the SAME video sharing >= 2 frames — one person cannot
           be in two places. Same-video tracks that are disjoint in time may
           still merge; that is how a fragmented masklet is rejoined.
        2. two confidently-read but different jersey numbers.
        3. goalkeeper against outfield player.

    Kit is deliberately *not* a constraint: the same human wears a different
    shirt in the next match.

    Ids are "KA-%04d" assigned by total observed seconds descending, so they are
    stable between runs as long as the footage is.

POOLING
    Per metric, v = sum(n_i v_i) / sum(n_i) over the observations that carry it;
    n = sum(n_i); sd = the reliability-weighted sample spread of the per-video
    values, which is 0 for a player seen in one video — read `confidence` and
    `n`, not `sd`, for those.

    confidence = (1 - exp(-seconds/600)) * (0.60 + 0.40*(1 - exp(-(V-1)/1.5)))

    with V the number of distinct videos. Ten minutes of footage in one video
    reaches 0.38; the same ten minutes spread over four videos reaches 0.60. It
    saturates at 1 and is never 1 in practice. Nobody gets priced off eight
    seconds of footage without the UI being told.

COHORT, PILLARS, PPI
    z is signed by the schema direction, so positive z is always "better"; pct
    is the same-signed empirical percentile (for direction-0 descriptors, z is 0
    and pct is the raw percentile). A pillar is the weighted mean of the signed
    z of its metrics mapped through the normal CDF, x100. Metrics that are
    missing *or direction-0* drop out and the remaining weights are renormalised
    — there is no defensible "better" direction for a descriptor, so it cannot
    contribute to a score. `pillar_cover` records the fraction of each pillar's
    nominal weight that survived. ppi is the PILLAR_WEIGHTS-weighted mean of the
    pillars, again renormalised over the pillars that had any metric at all.
    Averaging z shrinks its spread, so pillar scores sit closer to 50 than a
    single-metric percentile would; the ranking is unaffected.

SIM
    schema.SIM_PARAMS whose unit is physical get the raw pooled value clamped to
    a plausible range; the abstract ones get the signed percentile; pass_acc
    gets the measured completion as a probability. Missing metrics fall back to
    the cohort median (physical) or 0.5 (abstract) and are named in
    `sim_defaulted` — the simulator cannot step a null, but it can say so.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import (FPS_ANALYSIS, MAX_PLAUSIBLE_SPEED, MIN_TRACK_SECONDS,
                    PITCH_LENGTH, PITCH_WIDTH, REGISTRY, ROOT, STORE,
                    TRUTH_DIR, WEB_DATA, WORK, load_registry)
from schema import METRIC_BY_KEY, METRICS, PILLAR_WEIGHTS, PILLARS, SIM_PARAMS

# -- linkage ---------------------------------------------------------------
W_EMBED, W_KIT, W_GAIT = 0.55, 0.25, 0.20
# Average-linkage cut. Tuned on the sample footage by cardinality, because the
# obvious quality metrics do not discriminate here: completeness stays at 1.00
# from 0.45 all the way down to 0.03 (only 55 of ~137 tracks carry a truth id,
# and each of those identities lands in one cluster at every setting), so it
# cannot see over-splitting, while homogeneity rises monotonically as the cut
# tightens and therefore just rewards refusing to merge at all.
#
# What we do know: SNGS-021 and SNGS-033 are the same fixture (GSR game_id 2)
# and SNGS-052 is a different one, so the true population across the three is
# roughly two squads — 44 to 52 people. Measured player counts:
#
#     0.45 -> 30    0.34 -> 37    0.28 -> 41    0.22 -> 47    0.16 -> 59
#
# 0.22 is the only setting inside that range. Its measured homogeneity is 0.67,
# which is the honest headline: about a third of clusters still mix two people.
# The fix is not a threshold — it is jersey numbers, which read at 17% here (see
# docs/RESULTS.md). Until that improves, cross-MATCH linking should be treated
# as unreliable and within-match linking as fair.
LINK_MAX = 0.22
KIT_SAME = 0.25          # below this two kit signatures are "the same kit"
JERSEY_AGREE = 0.35      # jersey_conf needed for a number to count as evidence
JERSEY_TRUST = 0.50      # ... and to count as a contradiction
OVERLAP_FRAMES = 2       # shared frames before a same-video pair is barred
DE_SCALE = 60.0          # Lab dE that saturates the kit term

# The person-intrinsic, camera-independent part of the observation vector. This
# is the closest thing the artifacts carry to anthropometry.
GAIT_KEYS = ("stride_freq", "knee_rom", "hip_rom", "peak_knee_omega",
             "peak_hip_omega", "trunk_lean", "asymmetry", "top_speed",
             "max_accel")
GAIT_MIN_DIMS = 3

# -- confidence ------------------------------------------------------------
CONF_TAU_S = 600.0
CONF_VIDEO_FLOOR = 0.60
CONF_VIDEO_TAU = 1.5

# -- position --------------------------------------------------------------
POS_DF_MAX = 0.40        # mean_third bands, 0 = own goal line
POS_MF_MAX = 0.60
POS_GK_THIRD = 0.15
POS_GK_RANGE = 10.0
POS_ROAM_RANGE = 32.0    # a defender covering this much length is a wing-back

# -- sim -------------------------------------------------------------------
SIM_CLAMP = {
    "v_max": (4.0, MAX_PLAUSIBLE_SPEED),
    "a_max": (1.5, 8.0),
    "d_max": (1.5, 9.0),
    "pass_range": (3.0, 60.0),
}
SIM_FALLBACK = {"v_max": 6.5, "a_max": 3.2, "d_max": 3.6, "pass_range": 14.0}
ABSTRACT_CLAMP = (0.03, 0.97)
PASS_ACC_CLAMP = (0.30, 0.99)
# A professional match completes about 82% of its passes. Used only where the
# footage cannot say — which, on thirty-second clips, is everywhere. It is a
# stated constant and every profile that takes this route says so by name.
PASS_ACC_FALLBACK = 0.82

# -- technique -------------------------------------------------------------
# A ball flight is rare. Three clips gave twenty-three of them between
# forty-seven players, so a per-player mean is not a measurement — it is one
# kick. Every technique parameter is therefore a partial pool:
#
#     value = w * own + (1 - w) * population,      w = n / (n + POOL_N0)
#
# with n the player's own flight count and the population the same quantity
# measured across every flight in the book. w is published next to the value,
# so a reader can see at a glance that almost all of these are the population
# wearing a player's name — which is the truth about this footage.
POOL_N0 = 6.0
CATCH_RADIUS_M = 1.5     # how close a pass has to land to be a pass
AIM_SIGMA_CLAMP = (0.020, 0.240)      # rad: 1.1 deg to 14 deg of scatter
LOFT_CLAMP = (0.02, 0.60)
CURVE_CLAMP = (0.0, 6.0)
RECEIVE_CLAMP = (0.30, 0.95)
NOMINAL_RANGE_M = 14.0   # the range aim_sigma is quoted at when none is known

# Fallbacks, used only when the book contains no fitted flight at all — an
# unannotated archive, or footage the trajectory fit could not explain. They
# are the pooled values this footage produced, so the simulator degrades to
# "what these three clips looked like" rather than to an invention.
TECHNIQUE_FALLBACK = {
    "loft_share": 0.09, "curve_ms2": 0.90, "elevation_deg": 10.3,
}
# How far a standard deviation of measured technical ability moves the two
# parameters no player has enough flights to establish on their own. A player a
# full z above the cohort strikes the ball about 22% tighter and curls it about
# 30% more; the effect is deliberately modest, because it is an inference from
# adjacent evidence, not a measurement of the thing itself.
TECH_Z_TO_SIGMA = 0.25
CURVE_Z_GAIN = 0.30
# Loft is a habit of the job. A keeper distributing and a centre back clearing
# put the ball in the air constantly; a midfielder in traffic almost never.
POSITION_LOFT = {"GK": 2.6, "DF": 1.35, "MF": 0.75, "FW": 0.95}

PALETTE = {
    "White": "#f2f2f2", "Silver": "#c0c4c8", "Slate": "#6b7480",
    "Charcoal": "#33383d", "Black": "#141618", "Crimson": "#8f2230",
    "Scarlet": "#d0202a", "Rose": "#e0708a", "Amber": "#e08a20",
    "Gold": "#f0c419", "Sand": "#ddc9a3", "Chocolate": "#6a4326",
    "Lime": "#9ad11f", "Emerald": "#2fae6a", "Forest": "#1d6b3a",
    "Teal": "#1f8f8f", "Cyan": "#39c2d7", "Azure": "#2f7fd8",
    "Navy": "#1b2d6b", "Indigo": "#4b3ba8", "Violet": "#8a4bd0",
    "Magenta": "#c93bb0",
}


# ---------------------------------------------------------------------------
# small numerics


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _load_json(p: Path):
    try:
        return json.loads(p.read_text())
    except (OSError, ValueError):
        return None


_M_RGB_XYZ = np.array([[0.4124, 0.3576, 0.1805],
                       [0.2126, 0.7152, 0.0722],
                       [0.0193, 0.1192, 0.9505]])
_WHITE_D65 = np.array([0.95047, 1.0, 1.08883])


def _lab(hexstr: str | None):
    """sRGB hex -> CIELAB. Kit colours differ in lightness as much as in hue,
    and Euclidean RGB mis-ranks exactly that; Lab does not."""
    h = (hexstr or "").strip().lstrip("#")
    if len(h) == 3:
        h = "".join(c * 2 for c in h)
    if len(h) != 6:
        return None
    try:
        rgb = np.array([int(h[i:i + 2], 16) for i in (0, 2, 4)], float) / 255.0
    except ValueError:
        return None
    lin = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    xyz = (_M_RGB_XYZ @ lin) / _WHITE_D65
    f = np.where(xyz > 0.008856, np.cbrt(xyz), 7.787 * xyz + 16.0 / 116.0)
    return np.array([116 * f[1] - 16, 500 * (f[0] - f[1]), 200 * (f[1] - f[2])])


_PALETTE_LAB = {k: _lab(v) for k, v in PALETTE.items()}


def colour_name(hexstr: str | None) -> str:
    lab = _lab(hexstr)
    if lab is None:
        return "Unknown"
    return min(_PALETTE_LAB, key=lambda k: float(np.linalg.norm(_PALETTE_LAB[k] - lab)))


# ---------------------------------------------------------------------------
# loading


def load_video(vid: str, entry: dict) -> dict | None:
    """Everything stage07 needs from one video, or None if it has no identity."""
    wd = WORK / vid
    ident = _load_json(wd / "identity.json")
    if not ident or not ident.get("tracks"):
        return None
    obs = _load_json(wd / "observations.json") or {}
    calib = _load_json(wd / "calib.json") or {}
    ball = _load_json(wd / "ballistics.json") or {}

    obs_by_track = {int(t["track"]): t for t in obs.get("tracks", [])
                    if t.get("track") is not None}
    ball_by_track = {int(t["track"]): t for t in ball.get("tracks", [])
                     if t.get("track") is not None}

    # frame spans: identity.json carries a frame *count*, not a range, so the
    # "cannot be in two places" constraint has to come from stage04.
    spans: dict[int, set[int]] = {}
    tz = wd / "tracks.npz"
    if tz.exists():
        try:
            with np.load(tz) as z:
                tr = np.asarray(z["track"]).astype(int)
                fr = np.asarray(z["frame"]).astype(int)
            for t in np.unique(tr):
                spans[int(t)] = set(fr[tr == t].tolist())
        except (OSError, ValueError, KeyError):
            spans = {}

    truth_path = None
    if entry.get("truth"):
        truth_path = ROOT / entry["truth"]
    elif (TRUTH_DIR / f"{vid}.json").exists():
        truth_path = TRUTH_DIR / f"{vid}.json"
    truth = _load_json(truth_path) if truth_path and truth_path.exists() else None
    truth_by_track = {int(o["track"]): o for o in (truth or {}).get("objects", [])
                      if o.get("track") is not None}

    an = entry.get("analysis") or {}
    seconds = obs.get("seconds")
    if not _finite(seconds):
        fps = an.get("fps") or FPS_ANALYSIS
        seconds = float(an.get("frames", 0)) / max(fps, 1e-6)

    return {
        "vid": vid, "entry": entry, "identity": ident, "obs_by_track": obs_by_track,
        "calib": calib, "truth_by_track": truth_by_track,
        "has_truth": truth is not None, "has_obs": bool(obs),
        "has_calib": bool(calib), "spans": spans, "seconds": float(seconds),
        "ball_by_track": ball_by_track, "ballistics": ball,
    }


def flatten_tracks(videos: list[dict], min_seconds: float,
                   include_refs: bool) -> list[dict]:
    """One flat record per person-track across every video."""
    out = []
    for V in videos:
        teams = V["identity"].get("teams") or {}
        for tr in V["identity"]["tracks"]:
            if tr.get("kind") not in (None, "player"):
                continue
            role = tr.get("role") or "player"
            if role == "referee" and not include_refs:
                continue
            if role not in ("player", "goalkeeper", "referee"):
                continue
            tid = int(tr["track"])
            secs = float(tr.get("seconds") or 0.0)
            if secs < min_seconds:
                continue
            ob = V["obs_by_track"].get(tid, {})
            if _finite(ob.get("seconds")):
                secs = float(ob["seconds"])
            kit = tr.get("kit") or {}
            team = tr.get("team")
            # Fall back to the team-level signature when the track's own kit
            # read failed; a lone dark crop is worse evidence than the team's.
            tk = (teams.get(team) or {}) if team else {}
            prim = kit.get("primary") or (tk.get("keeper_kit") if role == "goalkeeper"
                                          else tk.get("kit"))
            sec = kit.get("secondary")
            # OUR track id is a masklet/tracker id and has nothing to do with the
            # annotator's. stage05 already solved the correspondence by
            # trajectory IoU and wrote it as `truth.track`; going through that is
            # the only way to reach the right annotated object. Indexing
            # truth_by_track with our own id silently pairs each track with a
            # different person and corrupts the honesty score below.
            it = tr.get("truth")
            tobj = None
            if it and it.get("track") is not None:
                tobj = V["truth_by_track"].get(int(it["track"]))
            emb = tr.get("embed")
            e = None
            if isinstance(emb, list) and emb:
                e = np.asarray(emb, dtype=float)
                nrm = float(np.linalg.norm(e))
                e = e / nrm if nrm > 1e-9 else None
            # stage06b's flights arrive as five more metrics on the same track,
            # so pooling, z-scoring and the min_n gate apply to them exactly as
            # they do to everything else. A player whose flights were never
            # attributed simply has none of them.
            metrics = dict(ob.get("metrics") or {})
            ns = dict(ob.get("n") or {})
            bl = (V["ball_by_track"].get(tid) or {}).get("launch") or {}
            if bl:
                nl = int(bl.get("n") or 0)
                for key, src in (("launch_speed", "speed_ms"),
                                 ("launch_elevation", "elevation_deg"),
                                 ("aerial_share", "aerial_share"),
                                 ("launch_curve", "curve_ms2")):
                    if bl.get(src) is not None:
                        metrics[key] = float(bl[src])
                        ns[key] = nl
                if bl.get("sigma_rad") is not None:
                    metrics["release_sigma"] = float(bl["sigma_rad"])
                    ns["release_sigma"] = int(bl.get("sigma_n") or nl)
            out.append({
                "vid": V["vid"], "track": tid, "seconds": secs,
                "frames": int(tr.get("frames") or 0),
                "team": team, "role": role,
                "jersey": tr.get("jersey"),
                "jersey_conf": float(tr.get("jersey_conf") or 0.0),
                "kit": {"primary": prim, "secondary": sec},
                "lab_p": _lab(prim), "lab_s": _lab(sec),
                "embed": e,
                "metrics": metrics,
                "n": ns,
                "flights": bl,
                "arrivals": (V["ball_by_track"].get(tid) or {}).get("reception") or {},
                "series": (ob.get("series") or {}),
                "span": V["spans"].get(tid),
                "truth": tobj,
                "ident_truth": it,
            })
    return out


# ---------------------------------------------------------------------------
# pair distance


def gait_matrix(tracks: list[dict]) -> np.ndarray:
    """Robustly standardised gait signature, NaN where a metric is missing."""
    G = np.full((len(tracks), len(GAIT_KEYS)), np.nan)
    for i, t in enumerate(tracks):
        for j, k in enumerate(GAIT_KEYS):
            v = t["metrics"].get(k)
            if _finite(v):
                G[i, j] = float(v)
    for j in range(G.shape[1]):
        col = G[:, j]
        ok = np.isfinite(col)
        if ok.sum() < 3:
            G[:, j] = np.nan
            continue
        med = float(np.median(col[ok]))
        mad = float(np.median(np.abs(col[ok] - med))) * 1.4826
        if mad < 1e-9:
            mad = float(np.std(col[ok])) or 1.0
        G[:, j] = (col - med) / mad
    return G


def kit_distance(a: dict, b: dict) -> float | None:
    terms, weights = [], []
    for key, w in (("lab_p", 0.7), ("lab_s", 0.3)):
        la, lb = a[key], b[key]
        if la is None or lb is None:
            continue
        terms.append(min(1.0, float(np.linalg.norm(la - lb)) / DE_SCALE))
        weights.append(w)
    if not terms:
        return None
    return float(np.dot(terms, weights) / sum(weights))


def pair_distances(tracks: list[dict]) -> np.ndarray:
    n = len(tracks)
    D = np.ones((n, n), dtype=float)
    np.fill_diagonal(D, 0.0)
    if n < 2:
        return D
    G = gait_matrix(tracks)
    E = [t["embed"] for t in tracks]

    for i in range(n):
        ti = tracks[i]
        for j in range(i + 1, n):
            tj = tracks[j]
            parts, ws = [], []
            if E[i] is not None and E[j] is not None and len(E[i]) == len(E[j]):
                parts.append((1.0 - float(np.dot(E[i], E[j]))) / 2.0)
                ws.append(W_EMBED)
            dk = kit_distance(ti, tj)
            if dk is not None:
                parts.append(dk)
                ws.append(W_KIT)
            m = np.isfinite(G[i]) & np.isfinite(G[j])
            if m.sum() >= GAIT_MIN_DIMS:
                dz = G[i][m] - G[j][m]
                parts.append(1.0 - math.exp(-float(np.mean(dz ** 2)) / 2.0))
                ws.append(W_GAIT)
            d = float(np.dot(parts, ws) / sum(ws)) if parts else 1.0

            # Strongest evidence: the same kit and the same read number.
            if (dk is not None and dk < KIT_SAME
                    and ti["jersey"] is not None and tj["jersey"] is not None
                    and ti["jersey"] == tj["jersey"]
                    and min(ti["jersey_conf"], tj["jersey_conf"]) >= JERSEY_AGREE):
                d = min(d, 0.05 + 0.25 * d)

            # hard constraints
            bar = False
            if ti["vid"] == tj["vid"]:
                si, sj = ti["span"], tj["span"]
                # No spans on disk means we cannot prove they are disjoint, and
                # a wrong merge inside one video is worse than a missed rejoin.
                bar = True if (si is None or sj is None) else \
                    len(si & sj) >= OVERLAP_FRAMES
            if (ti["jersey"] is not None and tj["jersey"] is not None
                    and ti["jersey"] != tj["jersey"]
                    and min(ti["jersey_conf"], tj["jersey_conf"]) >= JERSEY_TRUST):
                bar = True
            if {ti["role"], tj["role"]} == {"goalkeeper", "player"}:
                bar = True
            if "referee" in (ti["role"], tj["role"]) and ti["role"] != tj["role"]:
                bar = True
            D[i, j] = D[j, i] = np.inf if bar else d
    return D


def agglomerate(D: np.ndarray, link_max: float) -> list[list[int]]:
    """Average linkage with cannot-link. Lance-Williams averages an infinity
    into every distance the merged cluster inherits, so the constraint
    propagates without a separate bookkeeping pass."""
    n = D.shape[0]
    if n == 0:
        return []
    CD = D.astype(float).copy()
    np.fill_diagonal(CD, np.inf)
    size = np.ones(n)
    alive = np.ones(n, bool)
    members = {i: [i] for i in range(n)}
    while alive.sum() > 1:
        idx = np.flatnonzero(alive)
        sub = CD[np.ix_(idx, idx)]
        p = int(np.argmin(sub))
        ai, bi = divmod(p, len(idx))
        if not np.isfinite(sub[ai, bi]) or sub[ai, bi] >= link_max:
            break
        a, b = int(idx[ai]), int(idx[bi])
        na, nb = size[a], size[b]
        new = (na * CD[a] + nb * CD[b]) / (na + nb)
        CD[a, :] = new
        CD[:, a] = new
        CD[a, a] = np.inf
        CD[b, :] = np.inf
        CD[:, b] = np.inf
        alive[b] = False
        size[a] = na + nb
        members[a].extend(members.pop(b))
    return [sorted(members[i]) for i in np.flatnonzero(alive)]


# ---------------------------------------------------------------------------
# ground-truth scoring of the clustering (reported, never used to cluster)


def truth_key(t: dict, per_video: bool):
    """The truth's notion of 'this person', or None if it has no opinion."""
    o = t["truth"]
    if not o:
        # stage05 may have matched a truth track without us holding the file.
        o = t["ident_truth"] or None
        if not o:
            return None
    pid = o.get("player")
    if pid:
        return ("P", int(pid))
    jersey = o.get("jersey")
    team = o.get("team")
    if jersey is None:
        return None
    return ("J", t["vid"] if per_video else "", team, int(jersey))


def score_clustering(tracks: list[dict], labels: np.ndarray,
                     n_videos: int) -> dict | None:
    any_pid = any((t["truth"] or t["ident_truth"] or {}).get("player")
                  for t in tracks)
    # team+jersey is only a person across videos if the videos are the same
    # match. Without player ids we therefore only score within-video pairs and
    # say so, rather than manufacturing a cross-video number we cannot defend.
    per_video = not any_pid and n_videos > 1
    keys = [truth_key(t, per_video) for t in tracks]
    lab = [k for k in keys if k is not None]
    if len(lab) < 2:
        return None
    tp = fp = fn = 0
    for i in range(len(tracks)):
        if keys[i] is None:
            continue
        for j in range(i + 1, len(tracks)):
            if keys[j] is None:
                continue
            if per_video and tracks[i]["vid"] != tracks[j]["vid"]:
                continue
            same_truth = keys[i] == keys[j]
            same_clust = labels[i] == labels[j]
            if same_truth and same_clust:
                tp += 1
            elif same_clust:
                fp += 1
            elif same_truth:
                fn += 1
    prec = tp / (tp + fp) if (tp + fp) else None
    rec = tp / (tp + fn) if (tp + fn) else None
    f1 = (2 * prec * rec / (prec + rec)) if (prec and rec) else None
    groups = defaultdict(set)
    clusters = defaultdict(set)
    for k, l in zip(keys, labels):
        if k is None:
            continue
        groups[k].add(int(l))
        clusters[int(l)].add(k)
    return {
        "scheme": ("player_id" if any_pid else
                   ("team+jersey (within-video only)" if per_video else "team+jersey")),
        "n_labelled": len(lab),
        "n_truth_groups": len(groups),
        "pairs": {"tp": tp, "fp": fp, "fn": fn},
        "precision": None if prec is None else round(prec, 4),
        "recall": None if rec is None else round(rec, 4),
        "f1": None if f1 is None else round(f1, 4),
        "groups_split": sum(1 for v in groups.values() if len(v) > 1),
        "clusters_merged": sum(1 for v in clusters.values() if len(v) > 1),
    }


# ---------------------------------------------------------------------------
# pooling


def pool_metrics(obs: list[dict]) -> dict[str, dict]:
    """Sample-count weighted pool of one player's per-video metric values."""
    pooled = {}
    for m in METRICS:
        vals, ns = [], []
        for t in obs:
            v = t["metrics"].get(m.key)
            if not _finite(v):
                continue
            if m.key in t["n"]:
                n = t["n"][m.key]
                if not _finite(n) or n <= 0:
                    continue          # an explicit zero means "no evidence"
                n = float(n)
            else:
                n = max(1.0, round(t["seconds"] * FPS_ANALYSIS))
            vals.append(float(v))
            ns.append(n)
        if not vals:
            continue
        vals = np.asarray(vals)
        ns = np.asarray(ns, float)
        v1 = float(ns.sum())
        mean = float(np.dot(vals, ns) / v1)
        sd = 0.0
        if len(vals) > 1:
            v2 = float((ns ** 2).sum())
            denom = v1 - v2 / v1
            if denom > 1e-9:
                sd = math.sqrt(float(np.dot(ns, (vals - mean) ** 2)) / denom)
        pooled[m.key] = {"v": mean, "n": v1, "sd": sd}
    return pooled


def confidence(seconds: float, n_videos: int) -> float:
    depth = 1.0 - math.exp(-max(seconds, 0.0) / CONF_TAU_S)
    breadth = CONF_VIDEO_FLOOR + (1.0 - CONF_VIDEO_FLOOR) * (
        1.0 - math.exp(-max(n_videos - 1, 0) / CONF_VIDEO_TAU))
    return float(min(1.0, depth * breadth))


def cohort_stats(players: list[dict]) -> dict[str, dict]:
    out = {}
    for m in METRICS:
        vals = np.asarray([p["_pool"][m.key]["v"] for p in players
                           if m.key in p["_pool"]], dtype=float)
        if vals.size == 0:
            continue
        out[m.key] = {
            "mean": float(vals.mean()),
            "sd": float(vals.std(ddof=0)),
            "n": int(vals.size),
            "p5": float(np.percentile(vals, 5)),
            "p50": float(np.percentile(vals, 50)),
            "p95": float(np.percentile(vals, 95)),
            "_vals": vals,
        }
    return out


def z_and_pct(v: float, stat: dict, direction: int) -> tuple[float, float]:
    vals = stat["_vals"]
    n = vals.size
    if n < 2 or stat["sd"] < 1e-12:
        z = 0.0
        pct = 0.5
    else:
        z = (v - stat["mean"]) / stat["sd"]
        # midrank empirical CDF: ties share their percentile.
        pct = float((np.sum(vals < v) + 0.5 * np.sum(vals == v)) / n)
    if direction < 0:
        z, pct = -z, 1.0 - pct
    elif direction == 0:
        z = 0.0               # a descriptor has no better side
    return float(z), float(min(1.0, max(0.0, pct)))


def pillars_and_ppi(metrics: dict) -> tuple[dict, dict, float | None]:
    scores, cover = {}, {}
    for pill, ws in PILLARS.items():
        num = den = 0.0
        nominal = sum(ws.values())
        for key, w in ws.items():
            m = METRIC_BY_KEY[key]
            if m.direction == 0 or key not in metrics:
                continue
            # a metric withheld for too few samples has z = None; it drops out
            # of the weighted mean and `cover` records that it did, so a pillar
            # built on half its inputs is visibly built on half its inputs
            z = metrics[key].get("z")
            if z is None:
                continue
            num += w * z
            den += w
        cover[pill] = round(den / nominal, 3) if nominal else 0.0
        scores[pill] = round(100.0 * _phi(num / den), 1) if den > 0 else 50.0
    num = sum(PILLAR_WEIGHTS[p] * scores[p] for p in scores if cover[p] > 0)
    den = sum(PILLAR_WEIGHTS[p] for p in scores if cover[p] > 0)
    ppi = round(num / den, 1) if den > 0 else None
    return scores, cover, ppi


def infer_position(role: str, metrics: dict) -> str:
    third = metrics.get("mean_third", {}).get("v")
    span = metrics.get("longitudinal_range", {}).get("v")
    if role == "goalkeeper":
        return "GK"
    if role == "referee":
        return "REF"
    if _finite(third) and third < POS_GK_THIRD and _finite(span) and span < POS_GK_RANGE:
        return "GK"          # a keeper the role classifier missed
    if not _finite(third):
        return "MF"          # the modal position; nothing else to go on
    pos = "DF" if third < POS_DF_MAX else ("MF" if third < POS_MF_MAX else "FW")
    if _finite(span) and span > POS_ROAM_RANGE and pos in ("DF", "FW"):
        pos = "MF"           # covering a third of the pitch is midfield work
    return pos


def _is_abstract(unit: str) -> bool:
    return unit.replace("–", "-").strip() == "0-1"


def sim_params(metrics: dict, cohort: dict) -> tuple[dict, list[str]]:
    sim, defaulted = {}, []
    for name, (key, unit, _src) in SIM_PARAMS.items():
        rec = metrics.get(key)
        # a metric withheld for too few samples is present but empty; for the
        # simulator that is the same as absent — fall back and record it as
        # defaulted, rather than dividing None by 100
        if rec is not None and rec.get("v") is None:
            rec = None
        if _is_abstract(unit):
            if name == "pass_acc":
                # a real probability beats a percentile for the ball model
                if rec is not None:
                    val = rec["v"] / 100.0
                else:
                    c = cohort.get(key)
                    val = (c["p50"] / 100.0) if c and c["n"] >= 3 else PASS_ACC_FALLBACK
                    defaulted.append(name)
                lo, hi = PASS_ACC_CLAMP
            else:
                if rec is not None:
                    val = rec["pct"]
                else:
                    val = 0.5
                    defaulted.append(name)
                lo, hi = ABSTRACT_CLAMP
            sim[name] = round(min(hi, max(lo, val)), 3)
        else:
            if rec is not None:
                val = rec["v"]
            else:
                c = cohort.get(key)
                val = c["p50"] if c and c["n"] >= 3 else SIM_FALLBACK.get(name, 1.0)
                defaulted.append(name)
            lo, hi = SIM_CLAMP.get(name, (-1e9, 1e9))
            sim[name] = round(min(hi, max(lo, float(val))), 2)
    return sim, defaulted


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def gated_median(players: list[dict], key: str) -> float | None:
    """Cohort median over players whose sample count clears the metric's min_n.

    `cohort_stats` pools the RAW values, because a z-score needs the whole
    distribution and a withheld value is still a value. But a cohort median used
    as a FALLBACK is different: it stands in for a measurement, and standing in
    with the median of exactly the samples the min_n gate rejected reintroduces
    the failure the gate exists to prevent. On this footage `pass_completion`
    clears min_n for nobody and its raw cohort median is 100% — a book-wide
    completion rate assembled from players who completed their only pass. That
    number was reaching the simulator's aim model.
    """
    m = METRIC_BY_KEY.get(key)
    if m is None:
        return None
    vals = [p["_pool"][key]["v"] for p in players
            if key in p["_pool"] and p["_pool"][key]["n"] >= m.min_n]
    if len(vals) < 3:
        return None
    return float(np.median(vals))


def pool_ballistics(videos: list[dict]) -> dict:
    """Every fitted flight in the book, as one population.

    Per-video populations are not averaged: a clip with one flight would count
    as much as a clip with twelve. The flights themselves are concatenated and
    the statistics recomputed, so the prior is weighted by evidence.
    """
    flights: list[dict] = []
    cams: list[dict] = []
    for V in videos:
        b = V.get("ballistics") or {}
        flights += b.get("flights") or []
        if b.get("camera"):
            cams.append({"vid": V["vid"], **b["camera"]})
    if not flights:
        return {"n": 0, "cameras": cams}

    def arr(key):
        return np.asarray([f[key] for f in flights], float)

    apex = arr("apex_m")
    named = [f for f in flights if f.get("to_track") is not None]
    out = {
        "n": len(flights),
        "attributed": int(sum(1 for f in flights if f.get("from_track") is not None)),
        "by_technique": {k: int(sum(1 for f in flights if f["technique"] == k))
                         for k in ("ground", "driven", "lofted")},
        "aerial_share": round(float(np.mean(apex >= 0.45)), 3),
        "lofted_share": round(float(np.mean(apex >= 1.80)), 3),
        "apex_m": {"median": round(float(np.median(apex)), 2),
                   "p90": round(float(np.percentile(apex, 90)), 2)},
        "speed_ms": {"median": round(float(np.median(arr("speed_ms"))), 2),
                     "p90": round(float(np.percentile(arr("speed_ms"), 90)), 2)},
        "elevation_deg": {"median": round(float(np.median(arr("elevation_deg"))), 1),
                          "p90": round(float(np.percentile(arr("elevation_deg"), 90)), 1)},
        "curve_ms2": {"median": round(float(np.median(np.abs(arr("curve_ms2")))), 2),
                      "p90": round(float(np.percentile(np.abs(arr("curve_ms2")), 90)), 2)},
        "distance_m": {"median": round(float(np.median(arr("distance_m"))), 1),
                       "min": round(float(arr("distance_m").min()), 1),
                       "max": round(float(arr("distance_m").max()), 1)},
        "reproj_rms_px": {"median": round(float(np.median(arr("reproj_rms_px"))), 1)},
        "cameras": cams,
    }
    if named:
        out["arrival"] = {
            "n": len(named),
            "controlled": int(sum(1 for f in named if f["completed"])),
            "speed_ms": round(float(np.median([f["end_speed_ms"] for f in named])), 2),
            "height_m": round(float(np.median([f["end_height_m"] for f in named])), 2),
        }
    perp = [f["miss"]["perp_m"] / max(f["distance_m"], 1.0) for f in flights
            if f.get("miss") and f.get("completed")]
    if perp:
        out["release_sigma_rad"] = {
            "value": round(float(np.sqrt(np.mean(np.square(perp)))), 4),
            "n": len(perp),
        }
    return out


def _erfinv(y: float) -> float:
    """Enough inverse error function for a scalar in (-1, 1)."""
    y = _clamp(y, -0.999999, 0.999999)
    a = 0.147
    ln = math.log(1 - y * y)
    t = 2 / (math.pi * a) + ln / 2
    return math.copysign(math.sqrt(max(0.0, math.sqrt(t * t - ln / a) - t)), y)


def _z_from_score(score: float | None) -> float:
    """A 0-100 pillar score back to the z it was built from."""
    if score is None:
        return 0.0
    p = _clamp(float(score) / 100.0, 0.001, 0.999)
    return math.sqrt(2.0) * _erfinv(2 * p - 1)


def technique_block(metrics: dict, sim: dict, cohort: dict, cohort_gate: dict,
                    population: dict, pillars: dict, cover: dict,
                    position: str) -> dict:
    """The four launch parameters, each a partial pool with its weight shown.

    `aim_sigma` is the interesting one. It is not averaged from the fitted
    flights — there are two of those in the whole book — but SOLVED from two
    metrics the pipeline measures far more often. If a player completes a
    fraction p of their passes at a typical range d, and a pass counts as
    completed when it lands within a receiver's reach r, then the angular
    scatter that produces exactly that completion rate is

        sigma = r / (d * sqrt(2) * erfinv(p))

    which is a derivation, not an assumption, once r is named. The flights
    stage06b did fit are then reported alongside as a cross-check, so the two
    routes to the same quantity can be compared on the artifact.

    On THIS footage no player clears pass_completion's min_n of six, so that
    route is open for nobody and the first version of this function handed all
    forty-seven players the identical number. That is honest and useless: the
    simulator then has no technical dimension at all. So there is a second
    route, taken when the first is unavailable — the cohort's completion rate,
    modulated by the player's technical pillar, which IS measured (progressive
    carry, touches, turnovers, pass length) and does vary. `route` on the
    artifact says which one produced the value, and a reader can see that
    almost every player took the second.
    """
    def val(key):
        rec = metrics.get(key)
        if rec is None or rec.get("v") is None:
            return None, int((rec or {}).get("n") or 0)
        return float(rec["v"]), int(rec.get("n") or 0)

    def pool(own, n, pop, fallback):
        base = pop if pop is not None else fallback
        if own is None or n <= 0:
            return base, 0.0
        w = n / (n + POOL_N0)
        return w * own + (1 - w) * base, w

    pop_loft = (population or {}).get("aerial_share")
    pop_curve = ((population or {}).get("curve_ms2") or {}).get("median")
    pop_elev = ((population or {}).get("elevation_deg") or {}).get("median")

    loft_own, loft_n = val("aerial_share")
    curve_own, curve_n = val("launch_curve")
    elev_own, elev_n = val("launch_elevation")
    sigma_own, sigma_n = val("release_sigma")

    loft, w_loft = pool(loft_own, loft_n, pop_loft, TECHNIQUE_FALLBACK["loft_share"])
    curve, w_curve = pool(curve_own, curve_n, pop_curve, TECHNIQUE_FALLBACK["curve_ms2"])
    elev, w_elev = pool(elev_own, elev_n, pop_elev, TECHNIQUE_FALLBACK["elevation_deg"])

    tech_z = _z_from_score(pillars.get("technical")) if cover.get("technical") else 0.0
    tech_z = _clamp(tech_z, -2.5, 2.5)

    def solve_sigma(p: float, d: float) -> float:
        denom = math.sqrt(2.0) * _erfinv(_clamp(p, 0.35, 0.97)) * d
        return CATCH_RADIUS_M / denom if denom > 1e-6 else AIM_SIGMA_CLAMP[1]

    d = float(sim.get("pass_range", NOMINAL_RANGE_M))
    d = _clamp(d if d > 1 else NOMINAL_RANGE_M, 5.0, 40.0)
    pc = metrics.get("pass_completion") or {}
    if pc.get("v") is not None:
        route = "measured completion"
        p = _clamp(float(pc["v"]) / 100.0, 0.35, 0.97)
        sigma = solve_sigma(p, d)
    else:
        gated = cohort_gate.get("pass_completion")
        if gated is not None:
            route = "cohort completion, modulated by the technical pillar"
            p = _clamp(gated / 100.0, 0.35, 0.97)
        else:
            route = ("stated completion (no player clears pass_completion's "
                     "min_n), modulated by the technical pillar")
            p = PASS_ACC_FALLBACK
        sigma = solve_sigma(p, d) * math.exp(-TECH_Z_TO_SIGMA * tech_z)
    # Quote it at the nominal range, because that is what the engine re-scales
    # from: sim/aiming.js widens the aim as sqrt(distance / NOMINAL_RANGE_M).
    # Handing it a sigma already specific to this player's own median pass
    # length would apply the distance term twice.
    sigma /= math.sqrt(max(6.0, d) / NOMINAL_RANGE_M)
    sigma = _clamp(sigma, *AIM_SIGMA_CLAMP)

    # Curve is a technique, so the better technician gets more of it. Loft is a
    # habit of the position more than of the person — a keeper and a centre
    # back put the ball in the air constantly and a playmaker almost never —
    # and the engine decides each individual ball on geometry anyway, so this
    # is only the prior it starts from.
    curve = curve * (1.0 + CURVE_Z_GAIN * tech_z)
    loft = loft * POSITION_LOFT.get(position, 1.0)

    # first touch: the same possession-time signal the engine already spends as
    # `control`, expressed as a probability so the reception model can use it
    receive = _clamp(0.34 + 0.58 * float(sim.get("control", 0.55)), *RECEIVE_CLAMP)

    return {
        "aim_sigma": round(sigma, 4),
        "loft_share": round(_clamp(loft, *LOFT_CLAMP), 3),
        "curve": round(_clamp(curve, *CURVE_CLAMP), 2),
        "receive": round(receive, 3),
        "elevation_deg": round(elev, 1),
        "n_flights": max(loft_n, curve_n, elev_n),
        "technical_z": round(tech_z, 2),
        "pooling": {"loft_share": round(w_loft, 3), "curve": round(w_curve, 3),
                    "elevation_deg": round(w_elev, 3), "n0": POOL_N0,
                    "position_loft_mult": POSITION_LOFT.get(position, 1.0)},
        "aim_sigma_from": {
            "route": route,
            "completion": round(p, 3), "pass_range_m": round(d, 1),
            "quoted_at_range_m": NOMINAL_RANGE_M,
            "catch_radius_m": CATCH_RADIUS_M,
            "measured_release_sigma": (round(sigma_own, 4)
                                       if sigma_own is not None else None),
            "measured_n": sigma_n,
        },
        "src": "derived",
    }


# ---------------------------------------------------------------------------
# assembly


def observation_entry(t: dict) -> dict:
    """One line of a player's `observations`.

    Carries the annotated identity when stage05 found one, under the names
    stage09_validate.score_identity reads (`truth_player`, then `truth_track`).
    Without them that scorer sees no labelled rows and silently reports nothing.
    """
    e = {"vid": t["vid"], "track": t["track"], "seconds": round(t["seconds"], 2)}
    it = t["ident_truth"] or {}
    if it.get("track") is not None:
        e["truth_track"] = int(it["track"])
    pid = (t["truth"] or {}).get("player")
    if pid is not None:
        e["truth_player"] = pid
    return e


def build_players(tracks: list[dict], clusters: list[list[int]]) -> list[dict]:
    prelim = []
    for members in clusters:
        obs = sorted((tracks[i] for i in members),
                     key=lambda t: (-t["seconds"], t["vid"], t["track"]))
        seconds = float(sum(t["seconds"] for t in obs))
        vids = sorted({t["vid"] for t in obs})
        prelim.append({"obs": obs, "seconds": seconds, "vids": vids})
    # stable ids: most-observed first, ties broken by the primary observation
    prelim.sort(key=lambda p: (-p["seconds"], p["obs"][0]["vid"], p["obs"][0]["track"]))

    players = []
    for k, p in enumerate(prelim, start=1):
        obs, primary = p["obs"], p["obs"][0]
        # jersey / role / kit: the seconds-weighted majority, jersey additionally
        # weighted by how much the reader believed itself.
        jvote: dict[int, float] = defaultdict(float)
        for t in obs:
            if t["jersey"] is not None and t["jersey_conf"] >= JERSEY_AGREE:
                jvote[int(t["jersey"])] += t["seconds"] * max(t["jersey_conf"], 1e-3)
        jersey = max(jvote, key=jvote.get) if jvote else None
        rvote: dict[str, float] = defaultdict(float)
        for t in obs:
            rvote[t["role"]] += t["seconds"]
        role = max(rvote, key=rvote.get)
        kit = {"primary": primary["kit"]["primary"],
               "secondary": primary["kit"]["secondary"]}
        club = f"{primary['vid']} · {primary['team'] or '?'}"
        if len(p["vids"]) > 1:
            club += f" +{len(p['vids']) - 1}"
        players.append({
            "id": f"KA-{k:04d}",
            "label": None,                      # needs the cohort for disambiguation
            "club": club,
            "jersey": jersey,
            "role": role,
            "position": None,
            "kit": kit,
            "observations": [observation_entry(t) for t in obs],
            "seconds": round(p["seconds"], 2),
            "confidence": round(confidence(p["seconds"], len(p["vids"])), 3),
            "series": primary["series"],
            "series_from": {"vid": primary["vid"], "track": primary["track"]},
            "_pool": pool_metrics(obs),
            "_colour": colour_name(kit["primary"]),
        })
    return players


def label_players(players: list[dict]) -> None:
    """'#7 Crimson' when the number was read; otherwise colour + position with a
    running ordinal, so two unnumbered players never share a label."""
    seen: dict[tuple, int] = defaultdict(int)
    for p in players:
        if p["jersey"] is not None:
            base = f"#{p['jersey']} {p['_colour']}"
        else:
            base = f"{p['_colour']} {p['position']}"
        seen[base] += 1
        p["label"] = base if seen[base] == 1 else f"{base} {seen[base]}"


def video_summaries(videos: list[dict], loaded: dict[str, dict],
                    players: list[dict], reg: dict) -> list[dict]:
    per_vid_players: dict[str, set[str]] = defaultdict(set)
    per_vid_seconds: dict[str, float] = defaultdict(float)
    for p in players:
        for o in p["observations"]:
            per_vid_players[o["vid"]].add(p["id"])
            per_vid_seconds[o["vid"]] += o["seconds"]
    out = []
    for entry in reg["videos"]:
        vid = entry["vid"]
        V = loaded.get(vid)
        cal = (V or {}).get("calib") or {}
        if V is not None:
            has_truth = V["has_truth"]
        else:                      # never opened it; fall back to the path
            has_truth = bool(entry.get("truth")) and (ROOT / entry["truth"]).exists()
        rec = dict(entry)          # the registry entry, truth path and all
        rec.update({
            "truth_available": has_truth,
            "n_tracks": len(((V or {}).get("identity") or {}).get("tracks", [])),
            "n_players": len(per_vid_players.get(vid, ())),
            "seconds": round(float((V or {}).get("seconds", 0.0)), 2),
            "player_seconds": round(per_vid_seconds.get(vid, 0.0), 1),
            "calib": {"method": cal.get("method"),
                      "rms_m": (round(float(cal["rms_m"]), 3)
                                if _finite(cal.get("rms_m")) else None)},
            "teams": ((V or {}).get("identity") or {}).get("teams"),
            "stages": {
                "identity": V is not None,
                "observations": bool((V or {}).get("has_obs")),
                "calib": bool((V or {}).get("has_calib")),
                "spans": bool((V or {}).get("spans")),
            },
            "pooled": vid in {v["vid"] for v in videos},
        })
        out.append(rec)
    return out


# ---------------------------------------------------------------------------
# freshness


def inputs_for(vids: list[str], reg_path: Path) -> list[Path]:
    ps = [reg_path, Path(__file__).resolve(), Path(__file__).parent / "schema.py"]
    for vid in vids:
        wd = WORK / vid
        ps += [wd / "identity.json", wd / "observations.json",
               wd / "calib.json", wd / "tracks.npz", TRUTH_DIR / f"{vid}.json"]
    return [p for p in ps if p.exists()]


def is_fresh(out: Path, extra_out: list[Path], ins: list[Path]) -> bool:
    if not out.exists() or any(not p.exists() for p in extra_out):
        return False
    newest = max((p.stat().st_mtime for p in ins), default=0.0)
    mine = min(p.stat().st_mtime for p in [out, *extra_out])
    return mine >= newest


# ---------------------------------------------------------------------------


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vids", nargs="*",
                    help="restrict the pool to these videos (default: all registered)")
    ap.add_argument("--redo", action="store_true", help="rebuild even if fresh")
    ap.add_argument("--link-max", type=float, default=LINK_MAX,
                    help=f"agglomeration cut distance (default {LINK_MAX})")
    ap.add_argument("--min-seconds", type=float, default=MIN_TRACK_SECONDS,
                    help="drop tracks observed for less than this")
    ap.add_argument("--include-referees", action="store_true",
                    help="profile referees too (they pollute the cohort)")
    args = ap.parse_args()

    reg = load_registry()
    known = [v["vid"] for v in reg["videos"]]
    if not known:
        raise SystemExit("[stage07] empty registry — run pipeline/stage00_ingest.py")
    want = args.vids or known
    unknown = [v for v in want if v not in known]
    if unknown:
        raise SystemExit(f"[stage07] not registered: {unknown}")
    if args.vids and len(want) < len(known):
        print(f"[stage07] WARNING pooling {len(want)} of {len(known)} registered "
              f"videos — the store will contain only these players")

    out = STORE / "players.json"
    web_players = WEB_DATA / "players.json"
    web_videos = WEB_DATA / "videos.json"
    ins = inputs_for(want, REGISTRY)
    if not args.redo and is_fresh(out, [web_players, web_videos], ins):
        print(f"[stage07] fresh: {out} (use --redo to rebuild)")
        return

    entries = {v["vid"]: v for v in reg["videos"]}
    loaded, videos = {}, []
    for vid in want:
        V = load_video(vid, entries[vid])
        if V is None:
            print(f"[stage07]   {vid}: no identity.json — skipped "
                  f"(run stage05 first)")
            continue
        loaded[vid] = V
        videos.append(V)
        cal = V["calib"]
        rms = f"{cal['rms_m']:.2f} m" if _finite(cal.get("rms_m")) else "n/a"
        print(f"[stage07]   {vid}: {len(V['identity']['tracks'])} tracks, "
              f"{V['seconds']:.1f} s, calib {cal.get('method') or 'none'} rms {rms}"
              f"{', truth' if V['has_truth'] else ''}"
              f"{'' if V['has_obs'] else ', NO observations'}")
    if not videos:
        raise SystemExit("[stage07] nothing to pool — no identity.json anywhere")

    tracks = flatten_tracks(videos, args.min_seconds, args.include_referees)
    if not tracks:
        raise SystemExit("[stage07] no person tracks survived --min-seconds")

    D = pair_distances(tracks)
    clusters = agglomerate(D, args.link_max)
    labels = np.empty(len(tracks), dtype=int)
    for c, members in enumerate(clusters):
        for i in members:
            labels[i] = c
    merged = sum(1 for m in clusters if len(m) > 1)
    print(f"[stage07] linked {len(tracks)} tracks from {len(videos)} videos -> "
          f"{len(clusters)} players ({merged} multi-track) at link-max "
          f"{args.link_max:.2f}")

    ev = score_clustering(tracks, labels, len(videos)) if any(
        V["has_truth"] for V in videos) else None
    if ev:
        fmt = lambda x: "n/a" if x is None else f"{x:.3f}"
        print(f"[stage07] truth check [{ev['scheme']}]: P {fmt(ev['precision'])} "
              f"R {fmt(ev['recall'])} F1 {fmt(ev['f1'])} over {ev['n_labelled']} "
              f"labelled tracks / {ev['n_truth_groups']} truth groups "
              f"({ev['groups_split']} split, {ev['clusters_merged']} over-merged)")

    players = build_players(tracks, clusters)
    cohort = cohort_stats(players)
    # Cohort medians restricted to players who actually cleared each metric's
    # min_n — used only where a cohort figure stands in for a measurement.
    cohort_gate = {k: v for k, v in
                   ((m.key, gated_median(players, m.key)) for m in METRICS)
                   if v is not None}
    ball_population = pool_ballistics(videos)
    if ball_population.get("n"):
        bt = ball_population.get("by_technique") or {}
        print(f"[stage07] ball flights: {ball_population['n']} fitted "
              f"({bt.get('ground', 0)} ground / {bt.get('driven', 0)} driven / "
              f"{bt.get('lofted', 0)} lofted), "
              f"{ball_population.get('attributed', 0)} attributable to a track "
              f"— every technique parameter is pooled toward this")
    else:
        print("[stage07] ball flights: none fitted — technique falls back to "
              "the values in TECHNIQUE_FALLBACK, and every one is flagged")

    for p in players:
        metrics = {}
        for key, rec in p["_pool"].items():
            m = METRIC_BY_KEY[key]
            # A rate needs a denominator. Below the metric's min_n the pooled
            # value is not evidence — one completed pass is not a 100% passer —
            # so it is published as null with its real n, and the UI shows
            # "not measurable from this footage" rather than a number.
            if int(round(rec["n"])) < m.min_n:
                metrics[key] = {"v": None, "n": int(round(rec["n"])),
                                "sd": None, "z": None, "pct": None,
                                "src": m.src, "below_min_n": m.min_n}
                continue
            z, pct = z_and_pct(rec["v"], cohort[key], m.direction)
            metrics[key] = {
                "v": round(rec["v"], 4),
                "n": int(round(rec["n"])),
                "sd": round(rec["sd"], 4),
                "z": round(z, 3),
                "pct": round(pct, 3),
                "src": m.src,
            }
        p["metrics"] = metrics
        p["position"] = infer_position(p["role"], p["_pool"])
        pill, cover, ppi = pillars_and_ppi(metrics)
        p["pillars"] = pill
        p["pillar_cover"] = cover
        p["ppi"] = ppi
        sim, defaulted = sim_params(metrics, cohort)
        tech = technique_block(metrics, sim, cohort, cohort_gate,
                               ball_population, pill, cover, p["position"])
        # The four technique parameters live in `sim` beside the other ten,
        # because the engine reads one block; `technique` carries the workings.
        for k in ("aim_sigma", "loft_share", "curve", "receive"):
            sim[k] = tech[k]
        if tech["n_flights"] == 0:
            defaulted = [*defaulted, "loft_share", "curve"]
        p["sim"] = sim
        p["sim_defaulted"] = defaulted
        p["technique"] = tech
    label_players(players)

    order = ["id", "label", "club", "jersey", "role", "position", "kit",
             "observations", "seconds", "confidence", "metrics", "pillars",
             "pillar_cover", "ppi", "sim", "sim_defaulted", "technique",
             "series", "series_from"]
    clean = [{k: p[k] for k in order} for p in players]

    doc = {
        "generated": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "pitch": [PITCH_LENGTH, PITCH_WIDTH],
        "videos": [V["vid"] for V in videos],
        "identity": {
            "method": "average-linkage agglomeration, cannot-link constrained",
            "link_max": args.link_max,
            "weights": {"embed": W_EMBED, "kit": W_KIT, "gait": W_GAIT},
            "min_seconds": args.min_seconds,
            "n_tracks": len(tracks),
            "n_players": len(clusters),
            "used_truth": False,
            "truth_eval": ev,
        },
        "confidence_model": ("(1 - exp(-seconds/%.0f)) * (%.2f + %.2f*(1 - "
                             "exp(-(videos-1)/%.1f)))"
                             % (CONF_TAU_S, CONF_VIDEO_FLOOR,
                                1 - CONF_VIDEO_FLOOR, CONF_VIDEO_TAU)),
        "cohort": {k: {kk: round(vv, 4) for kk, vv in v.items() if kk != "_vals"}
                   for k, v in cohort.items()},
        "ballistics": {
            **ball_population,
            "pool_n0": POOL_N0,
            "catch_radius_m": CATCH_RADIUS_M,
            "note": ("Every ball flight stage06b could fit, pooled. Each "
                     "player's technique parameters are shrunk toward this by "
                     "n/(n+%.0f), and `technique.pooling` on each player says "
                     "how much of their own evidence survived that." % POOL_N0),
        },
        "players": clean,
    }

    STORE.mkdir(parents=True, exist_ok=True)
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(doc, indent=1, ensure_ascii=False))
    shutil.copyfile(out, web_players)

    vdoc = {
        "generated": doc["generated"],
        "pitch": [PITCH_LENGTH, PITCH_WIDTH],
        "videos": video_summaries(videos, loaded, players, reg),
    }
    web_videos.write_text(json.dumps(vdoc, indent=1, ensure_ascii=False))

    print(f"[stage07] cohort: {len(cohort)}/{len(METRICS)} metrics with values, "
          f"median {int(np.median([c['n'] for c in cohort.values()])) if cohort else 0} "
          f"players per metric")
    print("[stage07] roster")
    for p in clean:
        ppi = "  n/a" if p["ppi"] is None else f"{p['ppi']:5.1f}"
        print(f"  {p['id']}  {p['label']:<20.20} {p['position']:<3} "
              f"{p['seconds']:7.1f}s  conf {p['confidence']:.2f}  ppi {ppi}"
              f"{'  *sim ' + ','.join(p['sim_defaulted']) if p['sim_defaulted'] else ''}")
    print(f"[stage07] wrote {out.relative_to(ROOT)} ({len(clean)} players), "
          f"{web_players.relative_to(ROOT)}, {web_videos.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
