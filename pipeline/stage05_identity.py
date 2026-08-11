#!/usr/bin/env python
"""Stage 05 — turn anonymous tracks into identified players.

Stage 04 hands us blobs that move. This stage is where a blob becomes an
asset: which team it plays for, whether it is a keeper or the referee, what
number is on its back, and — the part that pays for the rest of the pipeline —
a 32-float appearance vector that survives leaving this video, so stage 07 can
recognise the same human in next week's match.

Inputs   data/work/<vid>/tracks.npz        (stage04, required)
         data/work/<vid>/frames/*.jpg      (stage00, required)
         data/work/<vid>/masks/*.npz       (stage02, strongly preferred)
         data/work/<vid>/poses.npz         (stage03, optional)
         data/truth/<vid>.json             (optional, never required)
Output   data/work/<vid>/identity.json     (shape: docs/ARTIFACTS.md)

Method
  kit      Torso pixels — bounded by the shoulders and hips when a skeleton is
           available, otherwise the upper-middle of the bbox — intersected with
           the SAM3 mask, with pitch-coloured pixels dropped. Signature is the
           median CIELab plus an 8-bin chroma-angle histogram; both are far more
           stable under the exposure swings of a broadcast than mean RGB.
  teams    2-medians on the colour signature with iterative outlier rejection.
           Goalkeepers and referees fall out by construction: three or four
           people on the pitch wear a kit that matches neither team. An outlier
           that lives deep in one penalty area is the keeper; the rest are
           officials.
  jersey   A real OCR engine if one is installed (checked at run time);
           otherwise a template-free connected-component reader scored against
           seven-segment digit topology. The fallback is honest about itself —
           its confidences are scaled down and a weak vote emits `null` rather
           than a guess.
  embed    32 floats, documented slot by slot in EMBED_SLOTS below.

Truth is read last and only ever *attached*: every estimate above is computed
before `data/truth/<vid>.json` is opened, so the numbers stage09 scores are the
same numbers a customer's un-annotated video would produce.

    python pipeline/stage05_identity.py                 # every registered video
    python pipeline/stage05_identity.py SNGS-021 --redo
    python pipeline/stage05_identity.py --no-jersey     # skip the digit reader
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import (FPS_ANALYSIS, KP, KP_CONF_MIN, PENALTY_AREA_LEN,
                    PENALTY_AREA_WID, PITCH_LENGTH, PITCH_WIDTH, ROOT,
                    load_registry, work_dir)

# --------------------------------------------------------------------------
# colour sampling

KIT_FRAMES = 24           # torso samples per track
KIT_PX_PER_FRAME = 500    # pixels kept per sampled frame (bounds memory)
GRASS_FRAMES = 8          # frames used to estimate the background colour
GRASS_DE = 15.0           # Lab distance below which a pixel is "the pitch"
WHITE_L = 78.0            # near-white: bright and almost achromatic
WHITE_C = 11.0
WHITE_MAX_FRAC = 0.30     # ... discarded only when it is a minority (see below)
MIN_REGION_PX = 24        # fewer than this and the sample is noise
KIT_FRAME_DE = 20.0       # a frame further than this from the track's own
                          # median colour was looking at somebody else
KIT_HOLE = (0.28, 0.10, 0.72, 0.90)   # x0,y0,x1,y1 of the torso skipped as
                                      # number/badge/sponsor, in rect fractions
HOLE_MIN_PX = (14, 18)    # ... only on a torso this big; on a distant player
                          # the surviving ring would be nothing but edge pixels
HIST_BINS = 8

# --------------------------------------------------------------------------
# team clustering

W_L = 0.45                # lightness weight: shadow moves L, not hue
W_HIST = 22.0             # puts the (0..1) histogram on the ±60 a/b scale
OUTLIER_K = 2.1           # outlier if further than K x the median inlier radius
OUTLIER_FLOOR = 13.0      # ... but never inside this absolute Lab radius
OUTLIER_MAX_FRAC = 0.28   # at most this share of tracks may be outliers
OUTLIER_MIN_PX = 400      # torso pixels needed before "referee" is on the table
MIN_TEAM_SEP = 11.0       # centres closer than this are not two kits
MIN_TEAM_TRACKS = 3
MIN_CLUSTER_TRACKS = 6    # below this there is nothing to cluster

# goalkeeper test: share of frames spent deep in a penalty area
KEEPER_FRAC_OUTLIER = 0.60
KEEPER_FRAC_ANY = 0.85    # so extreme that cluster membership is overruled
PEN_HALF_WID = PENALTY_AREA_WID / 2.0 + 2.0

# --------------------------------------------------------------------------
# jersey reader

JERSEY_FRAMES = 12        # attempts per track
JERSEY_MIN_BOX_H = 58.0   # px; below this the digits are simply not there
JERSEY_CROP_H = 96        # upscale the back patch to this height
JERSEY_MIN_VOTES = 3
JERSEY_MIN_PURITY = 0.60  # the frames must agree, not merely out-vote
JERSEY_MIN_CONF = 0.20    # with a real OCR engine behind the vote
# Without one, 0.40 against a trust ceiling of 0.55 demands purity x quality
# >= 0.73: every sampled frame agreeing AND a strong shape match. Measured on
# synthetic footage the shape reader is right about a quarter of the time at
# 0.30 and reliably at 0.45, so it is set to speak rarely and mean it.
JERSEY_MIN_CONF_SHAPE = 0.40
FALLBACK_TRUST = 0.55     # the shape reader is not OCR and must not pretend
FACE_HIDDEN_CONF = 0.35   # nose/eye score below this reads as "facing away"
DIGIT_H_LO, DIGIT_H_HI = 0.32, 0.96   # digit height as a share of the crop

# seven-segment occupancy grid, and the segment boxes on it (a b c d e f g)
SEG_H, SEG_W = 21, 13
SEG_BOXES = [
    (0, 4, 3, 10),    # a  top
    (3, 9, 9, 13),    # b  upper right
    (12, 18, 9, 13),  # c  lower right
    (17, 21, 3, 10),  # d  bottom
    (12, 18, 0, 4),   # e  lower left
    (3, 9, 0, 4),     # f  upper left
    (8, 13, 3, 10),   # g  middle
]
SEVEN_SEG = {
    0: (1, 1, 1, 1, 1, 1, 0), 1: (0, 1, 1, 0, 0, 0, 0),
    2: (1, 1, 0, 1, 1, 0, 1), 3: (1, 1, 1, 1, 0, 0, 1),
    4: (0, 1, 1, 0, 0, 1, 1), 5: (1, 0, 1, 1, 0, 1, 1),
    6: (1, 0, 1, 1, 1, 1, 1), 7: (1, 1, 1, 0, 0, 0, 0),
    8: (1, 1, 1, 1, 1, 1, 1), 9: (1, 1, 1, 1, 0, 1, 1),
}
DIGIT_HOLES = {0: 1, 1: 0, 2: 0, 3: 0, 4: 1, 5: 0, 6: 1, 7: 0, 8: 2, 9: 1}

# --------------------------------------------------------------------------
# appearance embedding
#
# Every slot is a quantity defined identically in every video and scaled to
# roughly 0..1, then centred on the neutral value below, weighted, and the
# whole vector L2-normalised. Cosine similarity between two vectors from
# different matches therefore means something. Slots 20-29 are kit-independent
# — they are what still matches when a team plays in its away strip. The second
# number in each pair is the neutral value used both as the centre and as the
# fill for a slot this video could not measure.

EMBED_DIM = 32
EMBED_SLOTS = [
    ("kit_primary_L", 0.5), ("kit_primary_a", 0.0), ("kit_primary_b", 0.0),
    ("kit_secondary_L", 0.5), ("kit_secondary_a", 0.0), ("kit_secondary_b", 0.0),
    ("torso_hue_0", 0.125), ("torso_hue_1", 0.125), ("torso_hue_2", 0.125),
    ("torso_hue_3", 0.125), ("torso_hue_4", 0.125), ("torso_hue_5", 0.125),
    ("torso_hue_6", 0.125), ("torso_hue_7", 0.125),
    ("hair_L", 0.35), ("hair_a", 0.0), ("hair_b", 0.0),
    ("skin_L", 0.55), ("skin_a", 0.08), ("skin_b", 0.12),
    ("bbox_aspect", 0.65),          # median box h/w, /4
    ("shoulder_over_torso", 0.75),
    ("thigh_over_torso", 1.05),
    ("shank_over_torso", 1.00),
    ("upperarm_over_torso", 0.72),
    ("forearm_over_torso", 0.66),
    ("head_over_torso", 0.45),
    ("leg_over_stature", 0.52),
    ("stride_hz", 0.45),            # dominant ankle-separation frequency, /5
    ("stride_conf", 0.0),
    ("jersey", 0.0),                # number/99 — a weak ordinal hint only
    ("jersey_conf", 0.0),
]
assert len(EMBED_SLOTS) == EMBED_DIM
EMBED_NEUTRAL = np.array([d for _, d in EMBED_SLOTS], np.float32)
# Kit colour is the loudest signal inside one video and the least trustworthy
# across videos; skeleton proportions are the reverse. Weight accordingly.
EMBED_W = np.array(
    [1.0] * 6 + [0.8] * 8 + [0.7] * 3 + [0.7] * 3 +
    [1.3] * 8 + [0.9, 0.6] + [1.4, 1.4], np.float32)
assert EMBED_W.shape == (EMBED_DIM,)

GAIT_BAND = (0.9, 4.0)    # Hz; step/stride content for a running footballer
GAIT_MIN_SPEED = 3.0      # m/s — walking gait is not a signature
GAIT_MIN_SAMPLES = 16

TRUTH_MIN_IOU = 0.15      # below this the trajectories are different people


# ==========================================================================
# small colour helpers


def to_lab(bgr: np.ndarray) -> np.ndarray:
    """BGR uint8 -> float32 Lab with L in 0..100 and a,b centred on 0."""
    lab = cv2.cvtColor(bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    lab[..., 0] *= 100.0 / 255.0
    lab[..., 1] -= 128.0
    lab[..., 2] -= 128.0
    return lab


def lab_to_hex(lab) -> str:
    px = np.array([[[float(lab[0]) * 255.0 / 100.0,
                     float(lab[1]) + 128.0, float(lab[2]) + 128.0]]], np.float32)
    b, g, r = cv2.cvtColor(np.clip(px, 0, 255).astype(np.uint8),
                           cv2.COLOR_LAB2BGR)[0, 0].tolist()
    return "#%02x%02x%02x" % (int(r), int(g), int(b))


def chroma_hist(px: np.ndarray, bins: int = HIST_BINS) -> np.ndarray:
    """Chroma-weighted hue histogram in the a*b* plane.

    Weighting by chroma stops the grey pixels of a shadowed shirt from voting;
    only pixels that carry colour say anything about which kit this is.
    """
    a, b = px[:, 1], px[:, 2]
    c = np.hypot(a, b)
    idx = np.clip(((np.arctan2(b, a) + np.pi) / (2 * np.pi) * bins).astype(int),
                  0, bins - 1)
    h = np.bincount(idx, weights=c, minlength=bins).astype(np.float32)
    s = float(h.sum())
    return h / s if s > 1e-6 else np.full(bins, 1.0 / bins, np.float32)


def drop_grass(px: np.ndarray, grass: np.ndarray) -> np.ndarray:
    """Remove pitch-coloured pixels — mask bleed and the gaps between limbs."""
    if len(px) == 0:
        return px
    d = np.sqrt(0.25 * (px[:, 0] - grass[0]) ** 2
                + (px[:, 1] - grass[1]) ** 2 + (px[:, 2] - grass[2]) ** 2)
    return px[d > GRASS_DE]


def strip_lines(px: np.ndarray) -> np.ndarray:
    """Drop near-white pixels — but only if white is not the kit.

    Painted lines are white and so is half the kits in world football, so the
    call is made once per track over its whole pooled sample. Made per frame it
    oscillates: a white shirt whose sample happens to fall just under the
    threshold has its shirt deleted and is left with its shorts, which is
    enough to throw the track out of its own team.
    """
    if len(px) == 0:
        return px
    white = (px[:, 0] > WHITE_L) & (np.hypot(px[:, 1], px[:, 2]) < WHITE_C)
    f = float(white.mean())
    if 0.0 < f < WHITE_MAX_FRAC and (~white).sum() >= MIN_REGION_PX:
        return px[~white]
    return px


def consensus_torso(per_frame: list) -> np.ndarray | None:
    """Pool the torso samples of the frames that agree with each other.

    A pooled median over every frame at once is not robust enough: half a dozen
    frames where a teammate crossed in front are enough to drag a crimson shirt
    to pink. Voting frame by frame first, then pooling only the frames near the
    consensus, throws the occluded looks away instead of averaging them in.
    """
    if not per_frame:
        return None
    meds = np.stack([np.median(p, axis=0) for p in per_frame])
    m = np.median(meds, axis=0)
    d = np.linalg.norm(meds - m[None, :], axis=1)
    keep = d <= KIT_FRAME_DE
    floor = max(3, int(0.4 * len(per_frame)))
    if keep.sum() < min(floor, len(per_frame)):
        keep = np.zeros(len(per_frame), bool)
        keep[np.argsort(d)[:min(floor, len(per_frame))]] = True
    px = np.concatenate([p for p, k in zip(per_frame, keep) if k], 0)
    return strip_lines(px)


def two_tone(px: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Split torso pixels into a dominant and a secondary colour.

    Hoops, sashes and sleeve trims are identity evidence, so a shirt gets two
    colours rather than one blended average.
    """
    med = np.median(px, axis=0).astype(np.float32)
    if len(px) < 60:
        return med, med
    f = px.astype(np.float32).copy()
    f[:, 0] *= W_L
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.5)
    try:
        _, lbl, _ = cv2.kmeans(f, 2, None, crit, 4, cv2.KMEANS_PP_CENTERS)
    except cv2.error:
        return med, med
    lbl = lbl.ravel()
    n0, n1 = int((lbl == 0).sum()), int((lbl == 1).sum())
    if min(n0, n1) < 0.18 * len(px):
        return med, med
    big, small = (0, 1) if n0 >= n1 else (1, 0)
    c_big = np.median(px[lbl == big], axis=0).astype(np.float32)
    c_small = np.median(px[lbl == small], axis=0).astype(np.float32)
    if np.linalg.norm(c_big - c_small) < 12.0:
        return med, med
    return med, c_small


# ==========================================================================
# jersey number reading


def load_ocr():
    """Return (name, fn) for the best OCR available, or ("shape-score", None).

    The pipeline must run on a plain checkout with no OCR installed, so the
    engines are optional and probed rather than imported at module level.
    """
    try:
        from shutil import which

        import pytesseract
        if which("tesseract"):
            def run(gray):
                cfg = "--psm 8 -c tessedit_char_whitelist=0123456789"
                d = pytesseract.image_to_data(
                    gray, config=cfg, output_type=pytesseract.Output.DICT)
                out = []
                for txt, cf in zip(d["text"], d["conf"]):
                    t = "".join(c for c in str(txt) if c.isdigit())
                    try:
                        c = float(cf)
                    except (TypeError, ValueError):
                        c = -1.0
                    if t and c >= 0:
                        out.append((t, c / 100.0))
                return out
            return "ocr:pytesseract", run
    except Exception:
        pass
    try:
        import easyocr
        rd = easyocr.Reader(["en"], gpu=False, verbose=False)

        def run(gray):
            out = []
            for _, txt, cf in rd.readtext(gray, allowlist="0123456789", detail=1):
                t = "".join(c for c in str(txt) if c.isdigit())
                if t:
                    out.append((t, float(cf)))
            return out
        return "ocr:easyocr", run
    except Exception:
        pass
    try:
        from paddleocr import PaddleOCR
        po = PaddleOCR(use_angle_cls=False, lang="en", show_log=False)

        def run(gray):
            res = po.ocr(cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR), cls=False) or []
            out = []
            for line in res or []:
                for item in line or []:
                    try:
                        txt, cf = item[1]
                    except (TypeError, IndexError, ValueError):
                        continue
                    t = "".join(c for c in str(txt) if c.isdigit())
                    if t:
                        out.append((t, float(cf)))
            return out
        return "ocr:paddleocr", run
    except Exception:
        pass
    return "shape-score", None


def count_holes(patch: np.ndarray) -> int:
    """Enclosed background regions — 8 has two, 0/4/6/9 have one, 1/2/3/5/7 none."""
    pad = np.pad(patch.astype(np.uint8), 1)
    n, lab = cv2.connectedComponents((1 - pad).astype(np.uint8), connectivity=4)
    border = set(lab[0].tolist()) | set(lab[-1].tolist())
    border |= set(lab[:, 0].tolist()) | set(lab[:, -1].tolist())
    floor = max(2, int(patch.size * 0.01))
    return sum(1 for i in range(1, n)
               if i not in border and int((lab == i).sum()) >= floor)


def score_digit(patch: np.ndarray):
    """Best digit for a tight binary component, plus a 0..1 confidence.

    No trained classifier and no font templates: the component is resampled to
    a seven-segment grid and its segment occupancies are compared against the
    ten digit topologies, with the hole count as a second, independent vote.
    """
    h, w = patch.shape
    if h < 6 or w < 2:
        return None
    g = cv2.resize(patch.astype(np.float32), (SEG_W, SEG_H),
                   interpolation=cv2.INTER_AREA)
    occ = np.array([g[r0:r1, c0:c1].mean() for r0, r1, c0, c1 in SEG_BOXES],
                   np.float32)
    # a lit segment is a stroke crossing its box, never a filled box
    occ = np.clip((occ - 0.10) / 0.45, 0.0, 1.0)
    holes = count_holes(patch)
    aspect = h / float(max(w, 1))
    best, best_s = None, -1.0
    for d, tpl in SEVEN_SEG.items():
        s = 1.0 - float(np.mean(np.abs(occ - np.asarray(tpl, np.float32))))
        s *= (1.0, 0.72, 0.45)[min(abs(holes - DIGIT_HOLES[d]), 2)]
        if d == 1:
            s *= 1.0 if aspect > 1.9 else 0.55
        elif aspect > 3.2:
            s *= 0.55           # nothing but a 1 is that thin
        if s > best_s:
            best, best_s = d, s
    return best, float(np.clip((best_s - 0.55) / 0.40, 0.0, 1.0))


def read_number_shape(gray: np.ndarray):
    """Top (number, conf) hypothesis for an upscaled back-torso patch."""
    H, W = gray.shape[:2]
    if H < 24 or W < 12:
        return None
    g = cv2.GaussianBlur(gray, (3, 3), 0)
    _, ot = cv2.threshold(g, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    pairs, singles = [], []
    for bw in (ot, 255 - ot):   # digits may be light-on-dark or dark-on-light
        n, lab, stats, _ = cv2.connectedComponentsWithStats(
            (bw > 0).astype(np.uint8), 8)
        cands = []
        for i in range(1, n):
            x, y, w, h, area = (int(v) for v in stats[i])
            if not (DIGIT_H_LO * H <= h <= DIGIT_H_HI * H):
                continue
            if w < 2 or w > 0.62 * W:
                continue
            asp = h / float(w)
            if not (0.9 <= asp <= 6.5):
                continue
            fill = area / float(max(w * h, 1))
            if not (0.15 <= fill <= 0.92):
                continue
            sc = score_digit((lab[y:y + h, x:x + w] == i).astype(np.uint8))
            if sc is None or sc[1] <= 0.0:
                continue
            cands.append((x, y, w, h, sc[0], sc[1]))
        if not cands:
            continue
        cands.sort(key=lambda c: c[0])
        for i in range(len(cands)):            # two digits sharing a baseline
            for j in range(i + 1, len(cands)):
                a, b = cands[i], cands[j]
                if abs((a[1] + a[3] / 2) - (b[1] + b[3] / 2)) > 0.28 * H:
                    continue
                if abs(a[3] - b[3]) > 0.42 * max(a[3], b[3]):
                    continue
                gap = b[0] - (a[0] + a[2])
                if not (-0.05 * W <= gap <= 0.45 * W):
                    continue
                # In every typeface a 1 is far narrower than its neighbours, and
                # segment scoring alone keeps reading the flag-and-base of a
                # serifed 1 as a 5. Relative width settles it without a font.
                da, db = a[4], b[4]
                if a[2] < 0.62 * b[2] and a[3] / max(a[2], 1) > 1.8:
                    da = 1
                elif b[2] < 0.62 * a[2] and b[3] / max(b[2], 1) > 1.8:
                    db = 1
                num = da * 10 + db
                if 0 < num <= 99:
                    pairs.append((num, min(a[5], b[5])))
        # a lone digit is only credible when nothing else digit-shaped is in
        # the crop; otherwise we are reading half of a two-digit number, which
        # is the single most common way this reader produces a confident lie
        pen = 0.90 if len(cands) == 1 else 0.45
        for c in cands:
            if c[4] != 0:
                singles.append((c[4], c[5] * pen))
    pool = pairs or singles
    if not pool:
        return None
    best = max(pool, key=lambda c: c[1])
    return int(best[0]), float(min(best[1], 1.0))


# ==========================================================================
# geometry on a track


def rect_from_box(box, fx0, fy0, fx1, fy1):
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    return (x0 + fx0 * w, y0 + fy0 * h, x0 + fx1 * w, y0 + fy1 * h)


def torso_rect(box, kp, ks):
    """Torso in image px. Skeleton when it is trustworthy, bbox fractions else.

    The bbox of a sprinting player is dominated by the legs, so a fixed
    fraction of it drifts off the shirt; shoulders and hips do not.
    """
    if kp is not None:
        i = (KP["l_shoulder"], KP["r_shoulder"], KP["l_hip"], KP["r_hip"])
        if min(ks[j] for j in i) >= KP_CONF_MIN:
            sy = 0.5 * (kp[i[0]][1] + kp[i[1]][1])
            hy = 0.5 * (kp[i[2]][1] + kp[i[3]][1])
            xs = [kp[i[0]][0], kp[i[1]][0]]
            sx0, sx1 = min(xs), max(xs)
            if hy - sy > 4.0 and sx1 - sx0 > 4.0:
                m = 0.16 * (sx1 - sx0)
                return (sx0 + m, sy + 0.12 * (hy - sy),
                        sx1 - m, sy + 0.92 * (hy - sy))
    return rect_from_box(box, 0.20, 0.16, 0.80, 0.52)


def number_rect(box, kp, ks):
    """Where a shirt number lives: the upper back, wider than the kit sample."""
    if kp is not None:
        i = (KP["l_shoulder"], KP["r_shoulder"], KP["l_hip"], KP["r_hip"])
        if min(ks[j] for j in i) >= KP_CONF_MIN:
            sy = 0.5 * (kp[i[0]][1] + kp[i[1]][1])
            hy = 0.5 * (kp[i[2]][1] + kp[i[3]][1])
            xs = [kp[i[0]][0], kp[i[1]][0]]
            sx0, sx1 = min(xs), max(xs)
            if hy - sy > 4.0 and sx1 - sx0 > 4.0:
                m = 0.08 * (sx1 - sx0)
                return (sx0 + m, sy + 0.04 * (hy - sy),
                        sx1 - m, sy + 0.86 * (hy - sy))
    return rect_from_box(box, 0.14, 0.14, 0.86, 0.56)


def head_rect(box, kp, ks):
    if kp is not None:
        h, nk = KP["head"], KP["neck"]
        if ks[h] >= KP_CONF_MIN and ks[nk] >= KP_CONF_MIN:
            hy, ny = kp[h][1], kp[nk][1]
            hh = max(abs(ny - hy), 4.0)
            cx = kp[h][0]
            return (cx - 0.55 * hh, hy - 0.35 * hh, cx + 0.55 * hh, hy + 0.70 * hh)
    return rect_from_box(box, 0.25, 0.00, 0.75, 0.18)


def facing_away(kp, ks) -> float:
    """0..1 belief that we are looking at the player's back.

    Facing the camera puts the subject's LEFT shoulder on the image right, so
    the reverse ordering is a back view; a hidden face corroborates it.
    """
    if kp is None:
        return 0.5                       # no skeleton: no opinion
    ls, rs = KP["l_shoulder"], KP["r_shoulder"]
    if ks[ls] < KP_CONF_MIN or ks[rs] < KP_CONF_MIN:
        return 0.3
    if kp[ls][0] >= kp[rs][0]:
        return 0.05
    face = max(ks[KP["nose"]], ks[KP["l_eye"]], ks[KP["r_eye"]])
    return 1.0 if face < FACE_HIDDEN_CONF else 0.6


def region_pixels(lab, mask, rect, grass, cap, rng, hole=None):
    """Lab pixels inside `rect`, on the person, and not the pitch.

    `hole` punches a rectangle (as fractions of `rect`) out of the sample. The
    kit sample uses it to skip the middle of the shirt: that is where the
    number, the badge and the sponsor live, and on a close-up player they can
    cover more than half the torso and take the median with them.
    """
    H, W = lab.shape[:2]
    x0 = max(int(round(rect[0])), 0)
    y0 = max(int(round(rect[1])), 0)
    x1 = min(int(round(rect[2])), W)
    y1 = min(int(round(rect[3])), H)
    if x1 - x0 < 2 or y1 - y0 < 2:
        return None
    win = lab[y0:y1, x0:x1]
    sel = (mask[y0:y1, x0:x1].astype(bool) if mask is not None
           else np.ones(win.shape[:2], bool))
    if sel.sum() < MIN_REGION_PX:
        return None
    if mask is not None and min(sel.shape) >= 8:
        # the outer pixel ring of any mask is half background by antialiasing
        er = cv2.erode(sel.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
        if er.sum() >= MIN_REGION_PX:
            sel = er
    hh, ww = sel.shape
    if hole is not None and ww >= HOLE_MIN_PX[0] and hh >= HOLE_MIN_PX[1]:
        a0, a1 = int(hole[1] * hh), int(np.ceil(hole[3] * hh))
        b0, b1 = int(hole[0] * ww), int(np.ceil(hole[2] * ww))
        if a1 > a0 and b1 > b0:
            cut = sel.copy()
            cut[a0:a1, b0:b1] = False
            if cut.sum() >= MIN_REGION_PX:
                sel = cut
    px = drop_grass(win[sel], grass)
    if len(px) < MIN_REGION_PX:
        return None
    if len(px) > cap:
        px = px[rng.choice(len(px), cap, replace=False)]
    return px


# ==========================================================================
# per-video I/O


def frame_path(wd: Path, i: int) -> Path:
    return wd / "frames" / f"f_{i + 1:05d}.jpg"      # frames are 1-based


def mask_path(wd: Path, i: int) -> Path:
    return wd / "masks" / f"frame_{i:05d}.npz"       # masks are 0-based


def load_mask_frame(wd: Path, i: int):
    p = mask_path(wd, i)
    if not p.exists():
        return None
    try:
        d = np.load(p)
    except (OSError, ValueError):
        return None
    ids = d["ids"].astype(np.int64) if "ids" in d.files else np.zeros(0, np.int64)
    # has_mask==0 marks stage02_detect's inscribed-ellipse stand-in. ARTIFACTS.md
    # requires a consumer that needs a true silhouette to check it and fall back
    # to the rectangle rather than sample inside a synthetic shape.
    hm = (d["has_mask"].astype(np.int8) if "has_mask" in d.files
          else np.ones(len(ids), np.int8))
    return {"ids": ids, "mrects": d["mrects"] if "mrects" in d.files else None,
            "boxes": (d["boxes"].astype(np.float64) if "boxes" in d.files
                      else None),
            "has_mask": hm, "npz": d}


def paste_mask(buf: np.ndarray, md: dict, k: int) -> tuple | None:
    """Write masklet k into the shared scratch buffer; return the pasted rect."""
    key = f"mask_{k}"
    if md["mrects"] is None or key not in md["npz"].files:
        return None
    ox0, oy0, ox1, oy1 = (int(v) for v in md["mrects"][k])
    if ox1 <= ox0 or oy1 <= oy0:
        return None
    ow, oh = ox1 - ox0, oy1 - oy0
    bits = np.unpackbits(md["npz"][key])
    if bits.size < ow * oh:
        return None
    sub = bits[: ow * oh].reshape(oh, ow)
    H, W = buf.shape
    x0, y0 = max(ox0, 0), max(oy0, 0)
    x1, y1 = min(ox1, W), min(oy1, H)
    if x1 <= x0 or y1 <= y0:
        return None
    # the crop may hang off the frame edge; slice the unpacked mask, never the
    # packed bits, or the reshape silently shears the mask
    buf[y0:y1, x0:x1] = sub[y0 - oy0: y1 - oy0, x0 - ox0: x1 - ox0]
    return (x0, y0, x1, y1)


def estimate_grass(wd: Path, frames: list[int], boxes_by_frame: dict,
                   rng) -> np.ndarray:
    """Median Lab of everything that is not a tracked object.

    Called "grass" because it usually is, but the estimate is whatever the
    dominant background of this footage happens to be — that is what has to be
    excluded from a torso sample, green or not.
    """
    pick = frames[:: max(1, len(frames) // GRASS_FRAMES)][:GRASS_FRAMES]
    acc = []
    for i in pick:
        p = frame_path(wd, i)
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        lab = to_lab(img)
        H, W = lab.shape[:2]
        keep = np.ones((H, W), bool)
        for b in boxes_by_frame.get(i, ()):
            x0 = max(int(b[0]) - 4, 0)
            y0 = max(int(b[1]) - 4, 0)
            x1 = min(int(b[2]) + 4, W)
            y1 = min(int(b[3]) + 4, H)
            if x1 > x0 and y1 > y0:
                keep[y0:y1, x0:x1] = False
        px = lab[keep]
        if len(px) > 20000:
            px = px[rng.choice(len(px), 20000, replace=False)]
        if len(px):
            acc.append(px)
    if not acc:
        return np.array([55.0, -18.0, 22.0], np.float32)   # a generic pitch
    return np.median(np.concatenate(acc, 0), axis=0).astype(np.float32)


# ==========================================================================
# gait and skeleton proportions


def limb_ratios(kp: np.ndarray, ks: np.ndarray) -> dict:
    """Scale-invariant limb proportions, medianed over frames by the caller.

    2D pose foreshortens every segment, but foreshortening is symmetric noise
    around the true ratio, so the median over a few hundred frames is a usable
    anthropometric fingerprint.
    """
    out = {}
    n = len(kp)
    if n == 0:
        return out

    def d(i, j):
        ok = (ks[:, i] >= KP_CONF_MIN) & (ks[:, j] >= KP_CONF_MIN)
        if ok.sum() < 4:
            return None, None
        v = np.linalg.norm(kp[ok, i] - kp[ok, j], axis=1)
        return v, ok

    torso, t_ok = d(KP["neck"], KP["hip"])
    if torso is None:
        return out
    scale = float(np.median(torso))
    if scale < 4.0:
        return out

    def ratio(pairs):
        vals = []
        for i, j in pairs:
            v, _ = d(i, j)
            if v is not None:
                vals.append(float(np.median(v)))
        return (float(np.mean(vals)) / scale) if vals else None

    out["thigh_over_torso"] = ratio([(KP["l_hip"], KP["l_knee"]),
                                     (KP["r_hip"], KP["r_knee"])])
    out["shank_over_torso"] = ratio([(KP["l_knee"], KP["l_ankle"]),
                                     (KP["r_knee"], KP["r_ankle"])])
    out["upperarm_over_torso"] = ratio([(KP["l_shoulder"], KP["l_elbow"]),
                                        (KP["r_shoulder"], KP["r_elbow"])])
    out["forearm_over_torso"] = ratio([(KP["l_elbow"], KP["l_wrist"]),
                                       (KP["r_elbow"], KP["r_wrist"])])
    out["shoulder_over_torso"] = ratio([(KP["l_shoulder"], KP["r_shoulder"])])
    out["head_over_torso"] = ratio([(KP["head"], KP["neck"])])

    leg = ratio([(KP["l_hip"], KP["l_ankle"]), (KP["r_hip"], KP["r_ankle"])])
    stat = ratio([(KP["head"], KP["l_ankle"]), (KP["head"], KP["r_ankle"])])
    if leg and stat and stat > 1e-3:
        out["leg_over_stature"] = leg / stat
    return {k: v for k, v in out.items() if v is not None and np.isfinite(v)}


def stride_signature(kp, ks, frames, speed) -> tuple[float, float]:
    """(Hz, confidence) of the dominant ankle-separation oscillation.

    Ankle separation normalised by torso length is dimensionless, so the
    frequency is a property of the runner and not of the camera — which is what
    makes it usable as cross-video identity evidence.
    """
    if kp is None or len(frames) < GAIT_MIN_SAMPLES:
        return 0.0, 0.0
    la, ra, nk, hp = KP["l_ankle"], KP["r_ankle"], KP["neck"], KP["hip"]
    ok = ((ks[:, la] >= KP_CONF_MIN) & (ks[:, ra] >= KP_CONF_MIN)
          & (ks[:, nk] >= KP_CONF_MIN) & (ks[:, hp] >= KP_CONF_MIN)
          & (speed >= GAIT_MIN_SPEED))
    if ok.sum() < GAIT_MIN_SAMPLES:
        return 0.0, 0.0
    # longest run of consecutive analysis frames, so the FFT sees even sampling
    idx = np.where(ok)[0]
    f = frames[idx]
    breaks = np.where(np.diff(f) != 1)[0]
    starts = np.r_[0, breaks + 1]
    ends = np.r_[breaks + 1, len(f)]
    k = int(np.argmax(ends - starts))
    seg = idx[starts[k]:ends[k]]
    if len(seg) < GAIT_MIN_SAMPLES:
        return 0.0, 0.0
    torso = np.linalg.norm(kp[seg, nk] - kp[seg, hp], axis=1)
    torso[torso < 1e-3] = np.nan
    sig = np.abs(kp[seg, la, 0] - kp[seg, ra, 0]) / torso
    if not np.isfinite(sig).all():
        m = np.isfinite(sig)
        if m.sum() < GAIT_MIN_SAMPLES:
            return 0.0, 0.0
        sig = np.interp(np.arange(len(sig)), np.where(m)[0], sig[m])
    sig = sig - sig.mean()
    win = np.hanning(len(sig))
    p = np.abs(np.fft.rfft(sig * win)) ** 2
    fr = np.fft.rfftfreq(len(sig), d=1.0 / FPS_ANALYSIS)
    band = (fr >= GAIT_BAND[0]) & (fr <= GAIT_BAND[1])
    if not band.any() or p[band].sum() <= 0:
        return 0.0, 0.0
    j = int(np.argmax(np.where(band, p, 0.0)))
    tot = float(p[1:].sum())
    conf = float(p[j] / tot) if tot > 0 else 0.0
    return float(fr[j]), float(np.clip(conf, 0.0, 1.0))


# ==========================================================================
# team clustering


def cluster_teams(feat: np.ndarray, solid: np.ndarray):
    """2-medians with iterative outlier rejection.

    k-means centres are dragged around by the very tracks we are trying to
    isolate (keepers, officials), so the centres are medians and the outlier
    set is recomputed each pass. `solid` marks the tracks with enough torso
    evidence to be *allowed* to be an outlier — calling someone a referee is a
    strong claim and a thin sample is not grounds for it.
    """
    n = len(feat)
    if n < MIN_CLUSTER_TRACKS:
        return None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 60, 0.4)
    _, lbl, _ = cv2.kmeans(feat.astype(np.float32), 2, None, crit, 12,
                           cv2.KMEANS_PP_CENTERS)
    lbl = lbl.ravel().astype(int)
    inlier = np.ones(n, bool)
    centres = np.zeros((2, feat.shape[1]), np.float32)
    for _ in range(6):
        for c in (0, 1):
            sel = inlier & (lbl == c)
            if sel.sum() == 0:
                sel = (lbl == c)
            if sel.sum() == 0:
                return None
            centres[c] = np.median(feat[sel], axis=0)
        dist = np.linalg.norm(feat[:, None, :] - centres[None, :, :], axis=2)
        lbl = np.argmin(dist, axis=1)
        r = dist[np.arange(n), lbl]
        med = float(np.median(r[inlier])) if inlier.any() else float(np.median(r))
        thr = max(OUTLIER_FLOOR, OUTLIER_K * med)
        new = (r <= thr) | ~solid
        # never call more than a quarter of the pitch an outlier: keep the
        # closest tracks even if the threshold would reject them
        cap = int(np.floor(OUTLIER_MAX_FRAC * n))
        if (~new).sum() > cap:
            rank = np.where(solid, r, -1.0)
            new = np.ones(n, bool)
            new[np.argsort(-rank)[:cap]] = False
        if (new == inlier).all():
            inlier = new
            break
        inlier = new
    if np.linalg.norm(centres[0] - centres[1]) < MIN_TEAM_SEP:
        return None
    for c in (0, 1):
        if int((inlier & (lbl == c)).sum()) < MIN_TEAM_TRACKS:
            return None
    return lbl, inlier, centres


# ==========================================================================
# truth


def truth_alignment(truth: dict, entry: dict, n_frames: int):
    """Map truth records onto our analysis-frame grid. Returns per-object dicts."""
    tw, th = truth.get("size", [1920, 1080])
    aw = entry["analysis"]["width"]
    ah = entry["analysis"]["height"]
    sx, sy = aw / float(tw), ah / float(th)
    tfps = float(truth.get("fps", 25.0))
    afps = float(entry["analysis"]["fps"])
    win = entry["analysis"].get("window")
    t0 = float(win[0]) if win else 0.0

    out = []
    for o in truth.get("objects", []):
        for tol in (0.25, 0.5):
            at = {}
            for nf, pt in zip(o["frames"], o["img"]):
                af_f = (nf / tfps - t0) * afps
                af = int(round(af_f))
                if abs(af_f - af) > tol or not (0 <= af < n_frames):
                    continue
                at.setdefault(af, (pt[0] * sx, pt[1] * sy))
            if len(at) >= 10:
                break
        out.append({"obj": o, "at": at})
    return out


def trajectory_iou(ours: dict, theirs: dict) -> float:
    """Frame-set IoU where a frame counts only if the two agree in the image.

    The truth gives a bbox bottom-centre, not a box, so containment within our
    own box (scaled by its size) stands in for area overlap. Matching on
    geometry rather than id is the point: their track ids are not ours.
    """
    if not ours or not theirs:
        return 0.0
    common = ours.keys() & theirs.keys()
    if not common:
        return 0.0
    hit = 0
    for f in common:
        cx, yb, w, h = ours[f]
        tx, ty = theirs[f]
        if abs(tx - cx) <= max(0.60 * w, 6.0) and abs(ty - yb) <= max(0.45 * h, 8.0):
            hit += 1
    union = len(ours.keys() | theirs.keys())
    return hit / float(union) if union else 0.0


def attach_truth(records, ours_traj, truth, entry, n_frames) -> int:
    """Fill each record's "truth" field by optimal trajectory assignment."""
    from scipy.optimize import linear_sum_assignment

    theirs = truth_alignment(truth, entry, n_frames)
    if not theirs or not records:
        return 0
    S = np.zeros((len(records), len(theirs)), np.float32)
    for i, r in enumerate(records):
        traj = ours_traj.get(r["track"], {})
        for j, t in enumerate(theirs):
            is_ball_t = t["obj"].get("role") == "ball"
            if is_ball_t != (r["kind"] == "ball"):
                continue        # a ball is never a person, whatever the overlap
            S[i, j] = trajectory_iou(traj, t["at"])
    ri, ci = linear_sum_assignment(-S)
    n = 0
    for i, j in zip(ri, ci):
        if S[i, j] < TRUTH_MIN_IOU:
            continue
        o = theirs[j]["obj"]
        records[i]["truth"] = {"track": int(o["track"]), "team": o.get("team"),
                               "jersey": o.get("jersey"), "role": o.get("role")}
        n += 1
    return n


# ==========================================================================
# the stage


def newest(paths) -> float:
    t = 0.0
    for p in paths:
        if p and Path(p).exists():
            t = max(t, Path(p).stat().st_mtime)
    return t


def process(entry: dict, args, ocr_name: str, ocr_fn) -> dict | None:
    vid = entry["vid"]
    wd = work_dir(vid)
    out_path = wd / "identity.json"
    tracks_npz = wd / "tracks.npz"
    poses_npz = wd / "poses.npz"
    masks_dir = wd / "masks"
    truth_path = (ROOT / entry["truth"]) if entry.get("truth") else None

    if not tracks_npz.exists():
        print(f"[identity] {vid}: no tracks.npz — run stage04 first")
        return None
    inputs = [tracks_npz, poses_npz, masks_dir, masks_dir / "tracks.json",
              wd / "frames", truth_path]
    if out_path.exists() and not args.redo:
        if out_path.stat().st_mtime >= newest(inputs):
            print(f"[identity] {vid}: up to date ({out_path.name})")
            return json.loads(out_path.read_text())

    t_start = time.time()
    rng = np.random.default_rng(7)
    z = np.load(tracks_npz)
    trk = z["track"].astype(np.int64)
    frm = z["frame"].astype(np.int64)
    tsec = z["t"].astype(np.float64)
    xy = z["xy"].astype(np.float64)
    box = z["box"].astype(np.float64)
    spd = z["speed"].astype(np.float64)
    kind = z["kind"].astype(np.int64) if "kind" in z.files else np.zeros(len(trk), np.int64)
    ids = (z["track_ids"].astype(np.int64) if "track_ids" in z.files
           else np.unique(trk))
    n_frames = int(entry["analysis"].get("frames") or (frm.max() + 1))
    afps = float(entry["analysis"].get("fps") or FPS_ANALYSIS)

    order = np.argsort(trk, kind="stable")
    rows: dict[int, np.ndarray] = {}
    for tid in ids:
        R = order[trk[order] == tid]
        if len(R):        # track_ids is a separate array and may name a track
            rows[int(tid)] = R    # that carries no rows; it is not a player
    ids = np.array(sorted(rows), np.int64)
    if not len(ids):
        print(f"[identity] {vid}: tracks.npz holds no rows")
        return None
    print(f"[identity] {vid}: {len(ids)} tracks, {n_frames} frames, ocr={ocr_name}")

    # -- poses ------------------------------------------------------------
    pose_at: dict[tuple, int] = {}
    kp2d = kp2s = None
    if poses_npz.exists():
        pz = np.load(poses_npz)
        kp2d = pz["kp2d"].astype(np.float32)
        kp2s = pz["kp2d_s"].astype(np.float32)
        for r, (f, o) in enumerate(zip(pz["frame_idx"].tolist(),
                                       pz["obj_id"].tolist())):
            pose_at[(int(f), int(o))] = r
        print(f"[identity]   poses: {len(pose_at)} boxes")
    else:
        print("[identity]   poses.npz missing — skeleton slots fall back to neutral")

    def pose_of(f: int, tid: int):
        r = pose_at.get((f, tid))
        if r is None or kp2d is None:
            return None, None
        return kp2d[r], kp2s[r]

    # -- pick the frames we will open -------------------------------------
    # A coarse global grid keeps the kit samples of different tracks on the
    # same frames, so one decode serves the whole squad.
    grid_step = max(1, n_frames // 40)
    jobs: dict[int, list] = {}
    boxes_by_frame: dict[int, list] = {}
    per_track_meta = {}
    for tid in ids:
        R = rows[int(tid)]
        f_t = frm[R]
        uf, first = np.unique(f_t, return_index=True)
        b_t = box[R][first]
        hgt = b_t[:, 3] - b_t[:, 1]
        on_grid = np.where(uf % grid_step == 0)[0]
        if len(on_grid) < 6:
            on_grid = np.arange(len(uf))
        # prefer the frames where the player is biggest: more torso pixels
        pick = on_grid[np.argsort(-hgt[on_grid])][:args.samples]
        kit_frames = sorted(int(uf[k]) for k in pick)

        jf: list[int] = []
        if not args.no_jersey:
            away = np.zeros(len(uf))
            for k in range(len(uf)):
                if hgt[k] < JERSEY_MIN_BOX_H:
                    continue
                kp, ks = pose_of(int(uf[k]), int(tid))
                away[k] = facing_away(kp, ks)
            # only frames we believe show the back; big ones first
            cand = np.where(away >= 0.5)[0]
            if len(cand):
                rank = away[cand] * np.sqrt(hgt[cand])
                jf = [int(uf[k]) for k in cand[np.argsort(-rank)]
                      [:args.jersey_frames]]
        per_track_meta[int(tid)] = {"kit_frames": kit_frames, "jersey_frames": jf}
        for f in set(kit_frames) | set(jf):
            jobs.setdefault(f, []).append(int(tid))
        for f, b in zip(uf.tolist(), b_t.tolist()):
            boxes_by_frame.setdefault(int(f), []).append(b)

    grass = estimate_grass(wd, sorted(boxes_by_frame), boxes_by_frame, rng)
    print(f"[identity]   background Lab {grass.round(1).tolist()} "
          f"({lab_to_hex(grass)})")

    # -- one sweep over the sampled frames --------------------------------
    have_masks = masks_dir.exists()
    acc = {int(t): {"torso": [], "hair": [], "skin": [], "votes": {}} for t in ids}
    buf = None
    n_open = 0
    n_real_mask = n_stand_in = n_by_box = 0
    for f in sorted(jobs):
        p = frame_path(wd, f)
        if not p.exists():
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        n_open += 1
        lab = to_lab(img)
        gray_full = None
        if buf is None:
            buf = np.zeros(lab.shape[:2], np.uint8)
        md = load_mask_frame(wd, f) if have_masks else None
        mask_index = ({int(v): k for k, v in enumerate(md["ids"].tolist())}
                      if md else {})
        for tid in jobs[f]:
            R = rows[tid]
            sel = np.where(frm[R] == f)[0]
            if not len(sel):
                continue
            b = box[R][sel[0]]
            kp, ks = pose_of(f, tid)
            rect = None
            k = mask_index.get(tid)
            if k is None and md is not None and md["boxes"] is not None \
                    and len(md["boxes"]):
                # A stage04 track id is not always a masklet id on this frame:
                # bridging keeps the EARLIEST fragment's id (so the absorbed
                # fragments' frames carry a different one) and an identity-switch
                # split mints an id no mask ever had. `box` is copied verbatim
                # out of this npz, so the row is recoverable exactly.
                dd = np.abs(md["boxes"] - b[None, :]).max(axis=1)
                kk = int(np.argmin(dd))
                if dd[kk] <= 0.5:
                    k = kk
                    n_by_box += 1
            if k is not None and md is not None and not md["has_mask"][k]:
                # an inscribed ellipse is not a silhouette; sample the rectangle
                k = None
                n_stand_in += 1
            elif k is not None:
                n_real_mask += 1
            if md is not None and k is not None:
                rect = paste_mask(buf, md, k)
            mask = buf if rect is not None else None
            meta = per_track_meta[tid]

            if f in meta["kit_frames"]:
                px = region_pixels(lab, mask, torso_rect(b, kp, ks), grass,
                                   KIT_PX_PER_FRAME, rng, hole=KIT_HOLE)
                if px is not None:
                    acc[tid]["torso"].append(px)
                hb = head_rect(b, kp, ks)
                hh = hb[3] - hb[1]
                hair = region_pixels(lab, mask,
                                     (hb[0], hb[1], hb[2], hb[1] + 0.45 * hh),
                                     grass, 200, rng)
                skin = region_pixels(lab, mask,
                                     (hb[0], hb[1] + 0.45 * hh, hb[2], hb[3]),
                                     grass, 200, rng)
                if hair is not None:
                    acc[tid]["hair"].append(np.median(hair, axis=0))
                if skin is not None:
                    acc[tid]["skin"].append(np.median(skin, axis=0))

            if f in meta["jersey_frames"]:
                if gray_full is None:
                    gray_full = np.clip(lab[..., 0] * 2.55, 0, 255).astype(np.uint8)
                v = read_jersey_patch(gray_full, mask, number_rect(b, kp, ks),
                                      ocr_fn)
                if v is not None:
                    num, conf = v
                    acc[tid]["votes"].setdefault(num, []).append(conf)

            if rect is not None:
                buf[rect[1]:rect[3], rect[0]:rect[2]] = 0
        if md is not None:
            md["npz"].close()
    if not have_masks:
        print("[identity]   WARNING no masks/ — torso samples are bbox-only")
    elif n_stand_in and not n_real_mask:
        print(f"[identity]   masks are stage02_detect stand-ins (has_mask=0) on "
              f"all {n_stand_in} looks — torso samples are bbox-only")
    if n_by_box:
        print(f"[identity]   {n_by_box} look(s) matched to a masklet by box "
              f"(stage04 bridged or split the track id)")
    print(f"[identity]   sampled {n_open} frames in {time.time() - t_start:.1f}s")

    # -- per-track signatures ---------------------------------------------
    sig, records = {}, []
    for tid in ids:
        tid = int(tid)
        R = rows[tid]
        a = acc[tid]
        px = consensus_torso(a["torso"])
        if px is not None and len(px) >= MIN_REGION_PX:
            primary, secondary = two_tone(px)
            hist = chroma_hist(px)
        else:
            primary = secondary = np.array([50.0, 0.0, 0.0], np.float32)
            hist = np.full(HIST_BINS, 1.0 / HIST_BINS, np.float32)
        hair = (np.median(np.stack(a["hair"]), axis=0) if a["hair"] else None)
        skin = (np.median(np.stack(a["skin"]), axis=0) if a["skin"] else None)

        b = box[R]
        aspect = float(np.median((b[:, 3] - b[:, 1])
                                 / np.maximum(b[:, 2] - b[:, 0], 1e-3)))
        kp = ksc = pf = ps = None
        if kp2d is not None:
            idx = [pose_at.get((int(f), tid)) for f in frm[R].tolist()]
            keep = [(i, r) for i, r in enumerate(idx) if r is not None]
            if len(keep) >= 8:
                kp = kp2d[[r for _, r in keep]]
                ksc = kp2s[[r for _, r in keep]]
                pf = frm[R][[i for i, _ in keep]]
                ps = spd[R][[i for i, _ in keep]]
        ratios = limb_ratios(kp, ksc) if kp is not None else {}
        gait = stride_signature(kp, ksc, pf, ps) if kp is not None else (0.0, 0.0)

        sig[tid] = {
            "primary": primary, "secondary": secondary, "hist": hist,
            "hair": hair, "skin": skin, "aspect": aspect,
            "ratios": ratios, "gait": gait, "px": 0 if px is None else len(px),
        }
        records.append({
            "track": tid,
            "kind": "ball" if int(kind[R][0]) == 1 else "player",
            "team": None, "role": "player", "jersey": None, "jersey_conf": None,
            "kit": {"primary": lab_to_hex(primary),
                    "secondary": lab_to_hex(secondary)},
            "embed": None,
            "frames": int(len(R)),
            "seconds": round(float(tsec[R].max() - tsec[R].min() + 1.0 / afps), 2),
            "truth": None,
        })
    by_track = {r["track"]: r for r in records}

    # -- jersey votes ------------------------------------------------------
    trust = 1.0 if ocr_fn is not None else FALLBACK_TRUST
    min_conf = JERSEY_MIN_CONF if ocr_fn is not None else JERSEY_MIN_CONF_SHAPE
    for tid in ids:
        tid = int(tid)
        votes = acc[tid]["votes"]
        if not votes or by_track[tid]["kind"] == "ball":
            continue
        weight = {k: float(np.sum(v)) for k, v in votes.items()}
        best = max(weight, key=weight.get)
        total = sum(weight.values())
        purity = weight[best] / total if total > 0 else 0.0
        quality = float(np.mean(votes[best]))
        conf = purity * quality * trust
        # A wrong number is worse than no number — it merges two people into one
        # asset in stage07 — so a weak vote leaves both fields null.
        if (len(votes[best]) >= JERSEY_MIN_VOTES and conf >= min_conf
                and purity >= JERSEY_MIN_PURITY):
            by_track[tid]["jersey"] = int(best)
            by_track[tid]["jersey_conf"] = round(float(conf), 3)

    # -- teams -------------------------------------------------------------
    players = [int(t) for t in ids if by_track[int(t)]["kind"] == "player"]

    # W_L downweights lightness on the theory that shadow moves L and not hue.
    # That holds right up until the two kits differ mainly IN lightness, which
    # is the commonest contrast in football: white against a dark colour.
    # Measured on SNGS-021 the two kits sit at Lab L=94 and L=203 while a and b
    # differ by under 30 — separation 113 against a within-team spread of 11.6,
    # a 9.8:1 feature — and a fixed W_L of 0.45 threw away most of it, splitting
    # 38/6 instead of roughly 11/11. So take the weight from the data: if
    # lightness varies across tracks far more than chroma does, it is kit, not
    # shadow, and it should carry full weight.
    w_l = W_L
    if len(players) >= MIN_CLUSTER_TRACKS:
        prim = np.array([sig[t]["primary"] for t in players], np.float32)
        spread_l = float(np.subtract(*np.percentile(prim[:, 0], [75, 25])))
        spread_ab = float(np.mean([
            np.subtract(*np.percentile(prim[:, 1], [75, 25])),
            np.subtract(*np.percentile(prim[:, 2], [75, 25]))]))
        if spread_l > 1.5 * max(spread_ab, 1e-3):
            w_l = 1.0
    feat = np.array([np.concatenate([
        [sig[t]["primary"][0] * w_l, sig[t]["primary"][1], sig[t]["primary"][2]],
        sig[t]["hist"] * W_HIST]) for t in players], np.float32)
    solid = np.array([sig[t]["px"] >= OUTLIER_MIN_PX for t in players], bool)
    res = (cluster_teams(feat, solid) if len(players) >= MIN_CLUSTER_TRACKS
           else None)

    t_lo = float(tsec.min())
    t_third = t_lo + (float(tsec.max()) - t_lo) / 3.0
    team_of: dict[int, str | None] = {t: None for t in players}
    cluster_of: dict[int, int] = {}
    outliers: list[int] = []
    label_for = {}
    if res is not None:
        lbl, inlier, centres = res
        for t, c, ok in zip(players, lbl.tolist(), inlier.tolist()):
            cluster_of[t] = int(c)
            if not ok:
                outliers.append(t)
        # "left"/"right" by mean pitch x early in the clip — the convention the
        # SoccerNet truth files use, so stage09 can compare labels directly.
        mx = {}
        for c in (0, 1):
            members = [t for t in players if cluster_of[t] == c and t not in outliers]
            vals = []
            for t in members:
                R = rows[t]
                early = tsec[R] <= t_third
                vals.append(float(np.mean(xy[R][early, 0] if early.any()
                                          else xy[R][:, 0])))
            mx[c] = float(np.mean(vals)) if vals else 0.0
        left_c = 0 if mx[0] <= mx[1] else 1
        label_for = {left_c: "left", 1 - left_c: "right"}
        for t in players:
            if t not in outliers:
                team_of[t] = label_for[cluster_of[t]]
        print(f"[identity]   teams: left x̄={mx[left_c]:.1f}m "
              f"right x̄={mx[1 - left_c]:.1f}m, {len(outliers)} outliers")
    else:
        # No two-team split means we know nothing about *anyone's* affiliation.
        # It does not mean everyone is an official: marking the whole squad an
        # outlier makes every track a referee below, and stage06 then excludes
        # them from pressure, Voronoi and possession while stage07 drops them
        # from the book entirely (referees are excluded unless asked for). Team
        # stays null, which is the honest claim; role stays "player".
        outliers = []
        print("[identity]   WARNING kit colours did not separate into two teams "
              "— team left null, roles not inferred from cluster membership")

    # -- roles -------------------------------------------------------------
    keeper_frac = {}
    for t in players:
        R = rows[t]
        x, y = xy[R][:, 0], xy[R][:, 1]
        deep = (((x < PENALTY_AREA_LEN) | (x > PITCH_LENGTH - PENALTY_AREA_LEN))
                & (np.abs(y - PITCH_WIDTH / 2.0) < PEN_HALF_WID))
        keeper_frac[t] = float(deep.mean())
    for t in players:
        rec = by_track[t]
        is_out = t in outliers
        keeper = (keeper_frac[t] >= KEEPER_FRAC_ANY
                  or (is_out and keeper_frac[t] >= KEEPER_FRAC_OUTLIER))
        if keeper:
            rec["role"] = "goalkeeper"
            # A keeper belongs to the team defending the end he stands in, and
            # that team is the one whose outfielders started on that side.
            side = "left" if float(np.median(xy[rows[t]][:, 0])) < PITCH_LENGTH / 2 else "right"
            rec["team"] = side if label_for else None
        elif is_out:
            rec["role"] = "referee"
            rec["team"] = None
        else:
            rec["role"] = "player"
            rec["team"] = team_of[t]
    for r in records:
        if r["kind"] == "ball":
            # Not in the player role vocabulary, but it is in the truth's, and
            # every consumer keys off `kind` anyway.
            r["role"] = "ball"
            r["team"] = None

    teams = {}
    for side in ("left", "right"):
        members = [r for r in records if r["team"] == side]
        outfield = [r for r in members if r["role"] == "player"]
        gk = [r for r in members if r["role"] == "goalkeeper"]
        kit = None
        if outfield:
            lab_med = np.median(np.stack(
                [sig[r["track"]]["primary"] for r in outfield]), axis=0)
            kit = lab_to_hex(lab_med)
        teams[side] = {
            "kit": kit,
            "keeper_kit": lab_to_hex(sig[gk[0]["track"]]["primary"]) if gk else None,
            "n": len(members),
        }

    # -- appearance embedding ---------------------------------------------
    for r in records:
        r["embed"] = [round(float(v), 5)
                      for v in build_embed(sig[r["track"]], r)]

    # -- truth, attached only after every estimate is final ---------------
    n_matched = 0
    truth_used = None
    if truth_path and truth_path.exists():
        ours_traj = {}
        for tid in ids:
            R = rows[int(tid)]
            traj = {}
            for f, b in zip(frm[R].tolist(), box[R]):
                traj.setdefault(int(f), (0.5 * (b[0] + b[2]), b[3],
                                         b[2] - b[0], b[3] - b[1]))
            ours_traj[int(tid)] = traj
        truth = json.loads(truth_path.read_text())
        n_matched = attach_truth(records, ours_traj, truth, entry, n_frames)
        truth_used = str(truth_path.relative_to(ROOT))
        print(f"[identity]   truth: {n_matched}/{len(records)} tracks matched "
              f"by trajectory IoU")

    out = {
        "vid": vid,
        "teams": teams,
        "tracks": sorted(records, key=lambda r: r["track"]),
        "method": {
            "kit": ("lab-median+chroma-hist, sam3-masked" if n_real_mask
                    else "lab-median+chroma-hist, bbox-only"),
            "mask_looks": {"segmented": n_real_mask, "stand_in": n_stand_in,
                           "matched_by_box": n_by_box},
            "teams": "2-medians + outlier rejection" if res is not None
                     else "unresolved",
            "jersey": "disabled" if args.no_jersey else ocr_name,
            "truth": truth_used,
        },
    }
    out_path.write_text(json.dumps(out, indent=1))
    print(f"[identity]   wrote {out_path} in {time.time() - t_start:.1f}s")
    return out


def read_jersey_patch(gray_full, mask, rect, ocr_fn):
    """Crop, clean and read the back-torso patch. Returns (number, conf) or None."""
    H, W = gray_full.shape[:2]
    x0 = max(int(round(rect[0])), 0)
    y0 = max(int(round(rect[1])), 0)
    x1 = min(int(round(rect[2])), W)
    y1 = min(int(round(rect[3])), H)
    if x1 - x0 < 8 or y1 - y0 < 12:
        return None
    patch = gray_full[y0:y1, x0:x1]
    if mask is not None:
        m = mask[y0:y1, x0:x1].astype(bool)
        if m.sum() < 40:
            return None
        # Flatten everything off the player to the shirt's own level, so the
        # background cannot survive binarisation as a digit-shaped blob.
        patch = np.where(m, patch, np.uint8(np.median(patch[m])))
    scale = JERSEY_CROP_H / float(patch.shape[0])
    if scale > 1.0:
        patch = cv2.resize(patch, None, fx=scale, fy=scale,
                           interpolation=cv2.INTER_CUBIC)
    patch = cv2.normalize(patch, None, 0, 255, cv2.NORM_MINMAX)
    if ocr_fn is None:
        return read_number_shape(patch)
    best = None
    for txt, conf in ocr_fn(patch):
        try:
            v = int(txt[:2])
        except ValueError:
            continue
        if 0 < v <= 99 and (best is None or conf > best[1]):
            best = (v, float(conf))
    return best


def build_embed(s: dict, rec: dict) -> np.ndarray:
    """Fill the 32 documented slots, weight them, L2-normalise."""
    v = EMBED_NEUTRAL.copy()
    if s["px"] >= MIN_REGION_PX:
        v[0:3] = (s["primary"][0] / 100.0, s["primary"][1] / 64.0,
                  s["primary"][2] / 64.0)
        v[3:6] = (s["secondary"][0] / 100.0, s["secondary"][1] / 64.0,
                  s["secondary"][2] / 64.0)
        v[6:14] = s["hist"]
    if s["hair"] is not None:
        v[14:17] = (s["hair"][0] / 100.0, s["hair"][1] / 64.0, s["hair"][2] / 64.0)
    if s["skin"] is not None:
        v[17:20] = (s["skin"][0] / 100.0, s["skin"][1] / 64.0, s["skin"][2] / 64.0)
    if np.isfinite(s["aspect"]):
        v[20] = float(np.clip(s["aspect"] / 4.0, 0.0, 1.5))
    names = ["shoulder_over_torso", "thigh_over_torso", "shank_over_torso",
             "upperarm_over_torso", "forearm_over_torso", "head_over_torso",
             "leg_over_stature"]
    for k, name in enumerate(names):
        if name in s["ratios"]:
            v[21 + k] = float(np.clip(s["ratios"][name], 0.0, 3.0))
    hz, gc = s["gait"]
    if gc > 0:
        v[28] = float(np.clip(hz / 5.0, 0.0, 1.0))
        v[29] = float(gc)
    if rec["jersey"] is not None:
        v[30] = rec["jersey"] / 99.0
        v[31] = float(rec["jersey_conf"] or 0.0)
    # Centre on the hard-coded neutral player before normalising. The vector
    # then encodes *deviation from a typical footballer*, which (a) gives the
    # cosine in stage07 real dynamic range instead of the 0.8 floor every
    # all-positive vector has, and (b) makes a slot we could not measure
    # contribute exactly nothing, since it was filled with the neutral value.
    # EMBED_NEUTRAL is a constant, not a cohort mean, so this stays comparable
    # between videos. A track with no evidence at all embeds as zeros.
    v = (v - EMBED_NEUTRAL) * EMBED_W
    n = float(np.linalg.norm(v))
    return v / n if n > 1e-9 else v


# ==========================================================================
# summary


def summarise(out: dict) -> None:
    recs = [r for r in out["tracks"] if r["kind"] == "player"]
    print(f"\n  {out['vid']}  {len(recs)} player tracks"
          f"   kit method: {out['method']['kit']}"
          f"   jersey: {out['method']['jersey']}")
    print(f"  {'team':<10} {'kit':<9} {'n':>3} {'gk':>3} {'jerseys read'}")
    for side in ("left", "right"):
        t = out["teams"][side]
        members = [r for r in recs if r["team"] == side]
        gk = sum(1 for r in members if r["role"] == "goalkeeper")
        js = sorted(r["jersey"] for r in members if r["jersey"] is not None)
        print(f"  {side:<10} {str(t['kit'] or '-'):<9} {t['n']:>3} {gk:>3} "
              f"{', '.join(str(j) for j in js) if js else '-'}")
    refs = [r for r in recs if r["role"] == "referee"]
    unk = [r for r in recs if r["team"] is None and r["role"] == "player"]
    print(f"  {'referee':<10} {'-':<9} {len(refs):>3} {'-':>3} -")
    if unk:
        print(f"  {'unassigned':<10} {'-':<9} {len(unk):>3}")

    have = [r for r in recs if r["truth"]]
    if not have:
        return
    team_n = [r for r in have if r["truth"]["team"] and r["team"]]
    ok = sum(1 for r in team_n if r["team"] == r["truth"]["team"])
    flip = len(team_n) - ok
    jt = [r for r in have if r["truth"]["jersey"] is not None]
    jr = [r for r in jt if r["jersey"] is not None]
    jok = sum(1 for r in jr if r["jersey"] == r["truth"]["jersey"])
    role_n = [r for r in have if r["truth"]["role"] in
              ("player", "goalkeeper", "referee")]
    rok = sum(1 for r in role_n if r["role"] == r["truth"]["role"])
    print(f"  truth: {len(have)}/{len(recs)} matched | "
          f"team {ok}/{len(team_n)}"
          f"{' (flipped would score %d)' % flip if flip > ok else ''} | "
          f"role {rok}/{len(role_n)} | "
          f"jersey {jok}/{len(jr)} read of {len(jt)} annotated")


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vids", nargs="*", help="video ids; default every registered")
    ap.add_argument("--redo", action="store_true",
                    help="rebuild even when identity.json is up to date")
    ap.add_argument("--samples", type=int, default=KIT_FRAMES,
                    help="torso sample frames per track")
    ap.add_argument("--jersey-frames", type=int, default=JERSEY_FRAMES,
                    help="frames per track offered to the number reader")
    ap.add_argument("--no-jersey", action="store_true",
                    help="skip number reading entirely")
    args = ap.parse_args()

    reg = load_registry()
    entries = {v["vid"]: v for v in reg["videos"]}
    want = args.vids or list(entries)
    missing = [v for v in want if v not in entries]
    if missing:
        raise SystemExit(f"not registered: {missing} — run stage00_ingest.py")
    if not want:
        raise SystemExit("registry is empty — run stage00_ingest.py")

    ocr_name, ocr_fn = ("disabled", None) if args.no_jersey else load_ocr()
    if not args.no_jersey and ocr_fn is None:
        print("[identity] no OCR engine importable; using the shape-score "
              f"reader (confidences scaled by {FALLBACK_TRUST})")

    failed = []
    for vid in want:
        try:
            out = process(entries[vid], args, ocr_name, ocr_fn)
        except Exception as exc:              # one bad video must not sink the batch
            print(f"[identity] {vid} FAILED: {type(exc).__name__}: {exc}", flush=True)
            out = None
        if out is None:
            failed.append(vid)
            continue
        summarise(out)
    if failed:
        # identity.json is required by stage07; a silent success here is a
        # missing-file cascade three stages later.
        print(f"[identity] FAILED on {len(failed)} video(s): {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
