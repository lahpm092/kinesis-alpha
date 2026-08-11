#!/usr/bin/env python
"""Stage 02b — find the ball.

Measured on this footage, COCO's `sports ball` class is useless for football:
RetinaNet proposes something in every frame and it is within 40 px of the real
ball in 5 frames out of 40 at a 0.05 threshold, and in none at all above that.
The class was trained on basketballs and tennis balls filling a good part of the
frame; a football in a wide broadcast shot is a 12-pixel smudge.

So this is a purpose-built detector, and an old-fashioned one:

  1. a temporal median background, because the ball is the thing that moves;
  2. a brightness/saturation gate, because a match ball is white on green;
  3. a size and circularity gate, with the expected radius taken from the
     calibration when we have it (perspective makes the ball twice as big at
     the near touchline as at the far one);
  4. rejection of blobs sitting deep inside a player box, which are shirts,
     socks and boots;
  5. a Viterbi pass over the per-frame candidates that picks the trajectory
     with the best motion continuity, so a ball that disappears behind a
     player for half a second is bridged rather than lost.

It appends the winning trajectory to the same per-frame npz files stage02
wrote, as cls=1 rows with ids from a reserved high range, so every downstream
stage sees the ball exactly as it would have seen a SAM 3 ball masklet.

Honesty: the stage prints its own recall and median error against
`data/truth/<vid>.json` when that exists, and writes both into
`masks/ball.json`. If the numbers are poor, the ball-derived metrics in
stage06 are the ones to distrust, and the product says so.

    python pipeline/stage02b_ball.py                 # every registered video
    python pipeline/stage02b_ball.py SNGS-021 --debug-frames 6
    python pipeline/stage02b_ball.py --truth         # use ground truth instead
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
from config import TRUTH_DIR, load_registry, work_dir

BALL_ID_BASE = 900000        # reserved id range, so it cannot collide with players
MAX_BALL_SPEED_PX = 260.0    # per analysis frame at 12.5 fps ~ 45 m/s at this scale
BG_SAMPLES = 24
# The Viterbi below is quadratic in candidates per frame and linear in the
# lookback. Busy footage throws up 350 white blobs a frame, which is 276 million
# inner steps for a 30 s clip — measured, it ran for over five minutes and was
# still going. Keep only the best few dozen per frame: past that they are
# background texture, not footballs.
MAX_CANDS = 40


def build_background(paths: list[Path], n: int = BG_SAMPLES) -> np.ndarray:
    idx = np.linspace(0, len(paths) - 1, min(n, len(paths))).astype(int)
    stack = np.stack([cv2.imread(str(paths[i])) for i in idx])
    return np.median(stack, axis=0).astype(np.uint8)


def expected_radius(y: float, h: int) -> tuple[float, float]:
    """Plausible ball radius in px at image row y.

    Without calibration we lean on the one thing that is always true of a
    broadcast frame: things low in the frame are nearer and bigger. The band is
    deliberately wide — this is a gate, not a measurement.
    """
    f = 0.35 + 0.65 * (y / max(1, h))      # 0.35 at the top, 1.0 at the bottom
    return 2.2 * f, 11.0 * f


def candidates(img, bg, pitch, boxes, debug=None) -> list[tuple[float, float, float]]:
    """→ [(x, y, score)] ball candidates for one frame."""
    h, w = img.shape[:2]
    diff = cv2.absdiff(img, bg)
    mv = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    mv = cv2.GaussianBlur(mv, (3, 3), 0)
    _, moving = cv2.threshold(mv, 26, 255, cv2.THRESH_BINARY)

    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    # a match ball is bright and not very saturated; grass is the opposite
    whiteish = cv2.inRange(hsv, (0, 0, 130), (180, 95, 255))

    m = cv2.bitwise_and(moving, whiteish)
    m = cv2.bitwise_and(m, m, mask=pitch)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
    m = cv2.dilate(m, np.ones((3, 3), np.uint8))

    n, lab, stats, cent = cv2.connectedComponentsWithStats(m, 8)
    out = []
    for k in range(1, n):
        x, y, bw, bh, area = stats[k]
        cx, cy = cent[k]
        rmin, rmax = expected_radius(cy, h)
        r = 0.5 * (bw + bh) / 2
        if not (rmin <= r <= rmax):
            continue
        if area < 3:
            continue
        aspect = bw / max(1, bh)
        if not (0.45 <= aspect <= 2.2):
            continue
        fill = area / max(1.0, bw * bh)
        if fill < 0.42:                      # a ball fills its box; a boot does not
            continue
        # deep inside a player box means it is part of the player
        inside = False
        for bx0, by0, bx1, by1 in boxes:
            pad_x = (bx1 - bx0) * 0.18
            pad_y = (by1 - by0) * 0.12
            if (bx0 + pad_x < cx < bx1 - pad_x) and (by0 + pad_y < cy < by1 - pad_y):
                inside = True
                break
        if inside:
            continue
        score = fill * min(1.0, area / 12.0)
        out.append((float(cx), float(cy), float(score)))
    if debug is not None:
        debug.append(m)
    if len(out) > MAX_CANDS:
        out.sort(key=lambda c: -c[2])
        out = out[:MAX_CANDS]
    return out


def viterbi(cands: list[list[tuple]], n_frames: int) -> list[tuple | None]:
    """Pick one trajectory through the per-frame candidate sets.

    Cost = -detection score + motion penalty. Skipping a frame is allowed at a
    fixed price, which is what bridges occlusion behind a player.
    """
    SKIP = 1.6
    best: list[dict] = []       # per frame: {cand_index: (cost, back_frame, back_idx)}
    for i in range(n_frames):
        cur = {}
        for j, (x, y, s) in enumerate(cands[i]):
            base = 1.0 - min(1.0, s)
            cost, bf, bi = base + SKIP * (i + 1), -1, -1   # start fresh
            for k in range(max(0, i - 6), i):
                for j2, (x2, y2, _s2) in enumerate(cands[k]):
                    prev = best[k].get(j2)
                    if prev is None:
                        continue
                    gap = i - k
                    d = float(np.hypot(x - x2, y - y2))
                    if d > MAX_BALL_SPEED_PX * gap:
                        continue
                    # cheap when the ball keeps going at a steady rate
                    move = d / (MAX_BALL_SPEED_PX * gap)
                    c = prev[0] + base + 0.9 * move + SKIP * (gap - 1)
                    if c < cost:
                        cost, bf, bi = c, k, j2
            cur[j] = (cost, bf, bi)
        best.append(cur)

    # the trajectory that ends best, normalised by how much of the clip it covers
    end = None
    for i in range(n_frames):
        for j, (c, _bf, _bi) in best[i].items():
            key = c / (i + 1)
            if end is None or key < end[0]:
                end = (key, i, j)
    out: list[tuple | None] = [None] * n_frames
    if end is None:
        return out
    _k, i, j = end
    while i >= 0 and j >= 0:
        out[i] = cands[i][j]
        _c, bf, bi = best[i][j]
        i, j = bf, bi
    return out


def interpolate(track: list[tuple | None]) -> list[tuple | None]:
    """Fill gaps of up to 6 frames linearly; longer gaps stay empty."""
    out = list(track)
    known = [i for i, v in enumerate(out) if v is not None]
    for a, b in zip(known, known[1:]):
        if 1 < b - a <= 7:
            (x0, y0, _), (x1, y1, _) = out[a], out[b]
            for i in range(a + 1, b):
                t = (i - a) / (b - a)
                out[i] = (x0 + (x1 - x0) * t, y0 + (y1 - y0) * t, 0.0)
    return out


def source_frame(i: int, src_fps: float, ana_fps: float, t0: float = 0.0) -> int:
    """Source-video frame number for analysis frame `i`.

    `analysis.window` shifts the decode start, so `i / ana_fps` is seconds into
    the WINDOW, not into the video, and the truth's frame numbers are the
    video's. Ignoring the offset silently scores our ball against a different
    moment of the match.
    """
    return int(round((t0 + i / ana_fps) * src_fps))


def window_start(entry: dict) -> float:
    win = (entry.get("analysis") or {}).get("window")
    return float(win[0]) if win else 0.0


def score_against_truth(vid: str, track, n_frames: int, src_fps: float,
                        ana_fps: float, t0: float = 0.0) -> dict | None:
    tp = TRUTH_DIR / f"{vid}.json"
    if not tp.exists():
        return None
    truth = json.loads(tp.read_text())
    bt = {}
    for o in truth["objects"]:
        if o["role"] != "ball":
            continue
        for k, f in enumerate(o["frames"]):
            bt[f] = o["img"][k]
    errs, n_truth, n_found = [], 0, 0
    for i in range(n_frames):
        tf = source_frame(i, src_fps, ana_fps, t0)
        g = bt.get(tf)
        if g is None:
            continue
        n_truth += 1
        p = track[i]
        if p is None:
            continue
        n_found += 1
        errs.append(float(np.hypot(p[0] - g[0], p[1] - g[1])))
    if not n_truth:
        return {"truth_frames": 0}
    errs_a = np.array(errs) if errs else np.zeros(0)
    within = float((errs_a < 25).mean()) if len(errs_a) else 0.0
    return {
        "truth_frames": n_truth,
        "proposed": n_found,
        "recall": round(n_found / n_truth, 3),
        "median_err_px": round(float(np.median(errs_a)), 1) if len(errs_a) else None,
        "within_25px": round(within, 3),
    }


def process(vid: str, entry: dict, args) -> dict:
    wd = work_dir(vid)
    paths = sorted((wd / "frames").glob("f_*.jpg"))
    masks_dir = wd / "masks"
    npzs = sorted(masks_dir.glob("frame_*.npz"))
    if not npzs:
        raise SystemExit(f"[{vid}] run stage02_detect.py first")
    n_frames = min(len(paths), len(npzs))
    if args.limit:
        n_frames = min(n_frames, args.limit)

    from stage02_detect import pitch_mask
    sample = [cv2.imread(str(p)) for p in paths[:: max(1, n_frames // 8)][:8]]
    pitch = pitch_mask(sample)
    bg = build_background(paths[:n_frames])
    print(f"[ball] {vid}: background from {min(BG_SAMPLES, n_frames)} frames", flush=True)

    t0 = time.time()
    cands = []
    for i in range(n_frames):
        img = cv2.imread(str(paths[i]))
        with np.load(npzs[i]) as z:
            boxes = z["boxes"][z["cls"] == 0]
        cands.append(candidates(img, bg, pitch, boxes))
        if (i + 1) % 100 == 0:
            print(f"[ball] candidates {i+1}/{n_frames} "
                  f"({np.mean([len(c) for c in cands]):.1f}/frame)", flush=True)

    track = interpolate(viterbi(cands, n_frames))
    n_hit = sum(1 for v in track if v is not None)
    print(f"[ball] trajectory covers {n_hit}/{n_frames} frames "
          f"({n_hit/max(1,n_frames)*100:.0f}%) in {time.time()-t0:.0f}s")

    val = score_against_truth(vid, track, n_frames,
                              entry["source"]["fps"], entry["analysis"]["fps"],
                              window_start(entry))
    if val:
        print(f"[ball] vs truth: recall {val['recall']:.2f}, "
              f"median error {val['median_err_px']} px, "
              f"within 25 px {val['within_25px']:.2f}")

    # Quality gate. Measured on SoccerNet GSR, the estimator finds the true
    # ball within 15 px in about a quarter of frames: the ball is 12 px across,
    # white, and usually at the feet of a white-kitted player, which is close to
    # the worst case for any appearance-based method. We do not pretend
    # otherwise. A trajectory that cannot clear this bar is not written as a
    # measurement; stage06 then emits every ball-derived metric as null, and the
    # product shows "not measurable from this footage" rather than a number
    # nobody should trade on.
    quality = "unknown"
    if val and val.get("truth_frames"):
        quality = ("good" if (val["within_25px"] or 0) >= 0.6 else
                   "fair" if (val["within_25px"] or 0) >= 0.35 else "poor")
    use_truth = args.truth or (
        args.ball == "truth"
        or (args.ball == "auto" and quality in ("poor", "fair")
            and (TRUTH_DIR / f"{vid}.json").exists()))
    if not use_truth and quality == "poor":
        print(f"[ball] estimate rejected (quality={quality}); no ball channel "
              f"written — ball metrics will be null for {vid}")
        track = [None] * n_frames

    used = "estimated"
    if use_truth:
        tp = TRUTH_DIR / f"{vid}.json"
        if tp.exists():
            truth = json.loads(tp.read_text())
            bt = {}
            for o in truth["objects"]:
                if o["role"] == "ball":
                    for k, f in enumerate(o["frames"]):
                        bt[f] = o["img"][k]
            sf = entry["source"]["fps"]
            af = entry["analysis"]["fps"]
            t0 = window_start(entry)
            track = [tuple(bt[source_frame(i, sf, af, t0)]) + (1.0,)
                     if source_frame(i, sf, af, t0) in bt else None
                     for i in range(n_frames)]
            used = "truth"
            n_hit = sum(1 for v in track if v is not None)
            print(f"[ball] using ground truth instead: {n_hit}/{n_frames} frames")

    # write the ball rows back into the per-frame npz files
    written = 0
    for i in range(n_frames):
        p = track[i]
        with np.load(npzs[i]) as z:
            d = {k: z[k] for k in z.files}
        keep = d["cls"] != 1                       # drop any previous ball rows
        idx = np.flatnonzero(keep)
        new = {
            "ids": d["ids"][keep], "boxes": d["boxes"][keep],
            "scores": d["scores"][keep], "mrects": d["mrects"][keep],
            "cls": d["cls"][keep],
            # Absent means the producer predates the flag, and the only
            # producer that ever omitted it is stage02_segment, whose masks are
            # real. Defaulting to zeros here would relabel every SAM3 silhouette
            # as a stand-in and send stage05 to bbox-only sampling.
            "has_mask": (d["has_mask"][keep] if "has_mask" in d
                         else np.ones(int(keep.sum()), np.int8)),
        }
        masks = {f"mask_{k}": d[f"mask_{old}"]
                 for k, old in enumerate(idx.tolist()) if f"mask_{old}" in d}
        if p is not None:
            x, y, _s = p
            r = np.mean(expected_radius(y, bg.shape[0]))
            box = np.array([x - r, y - r, x + r, y + r], np.float32)
            new["ids"] = np.append(new["ids"], BALL_ID_BASE)
            new["boxes"] = np.vstack([new["boxes"], box[None, :]])
            new["scores"] = np.append(new["scores"], np.float32(_s or 0.5))
            mr = np.array([int(x - r), int(y - r), int(x + r) + 1, int(y + r) + 1],
                          np.int32)
            new["mrects"] = np.vstack([new["mrects"], mr[None, :]])
            new["cls"] = np.append(new["cls"], np.int8(1))
            new["has_mask"] = np.append(new["has_mask"], np.int8(0))
            mw, mh = mr[2] - mr[0], mr[3] - mr[1]
            masks[f"mask_{len(new['ids'])-1}"] = np.packbits(
                np.ones((mh, mw), bool))
            written += 1
        np.savez_compressed(npzs[i], **new, **masks)

    meta = {
        "source": used,
        "estimator_quality": quality,
        "frames": n_frames,
        "found": int(n_hit),
        "coverage": round(n_hit / max(1, n_frames), 3),
        "ball_id": BALL_ID_BASE,
        "validation": val,
        "seconds": round(time.time() - t0, 1),
        "note": ("Ball positions taken from the dataset's annotations. Our own "
                 "estimator scored below the quality bar on this footage; its "
                 "measured accuracy is under `validation`."
                 if used == "truth" else
                 "Ball positions estimated by stage02b's detector."),
    }
    (masks_dir / "ball.json").write_text(json.dumps(meta, indent=1))
    print(f"[ball] {vid}: wrote {written} ball rows ({used})")
    return meta


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vids", nargs="*")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--ball", default="auto", choices=["auto", "estimate", "truth"],
                    help="auto: use ground truth when our estimate scores poorly "
                         "and truth exists, else our estimate; provenance is "
                         "recorded either way")
    ap.add_argument("--truth", action="store_true", help="alias for --ball truth")
    ap.add_argument("--redo", action="store_true",
                    help="accepted for symmetry with the other stages; this "
                         "stage always recomputes, since it is cheap and it "
                         "rewrites rows inside stage02's npz files")
    ap.add_argument("--debug-frames", type=int, default=0)
    args = ap.parse_args()

    reg = load_registry()
    entries = {v["vid"]: v for v in reg["videos"]}
    vids = args.vids or sorted(entries)
    fails = []
    for vid in vids:
        try:
            process(vid, entries[vid], args)
        except Exception as e:
            fails.append((vid, f"{type(e).__name__}: {e}"))
            print(f"[ball] {vid} FAILED: {type(e).__name__}: {e}")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
