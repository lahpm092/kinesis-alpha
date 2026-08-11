#!/usr/bin/env python
"""Stage 02 (fast tier) — detect and track players and the ball.

`stage02_segment.py` runs SAM 3 and gives beautiful per-pixel masks with stable
masklet ids. Measured on this machine it costs ~18 s per 1080p frame. A single
30-second clip at 12.5 fps is therefore ~2 hours, and a 45-minute half is a week.
That is fine for a showcase and useless for a product whose whole premise is
"point it at your archive".

So the default path is this stage: a COCO detector plus an IoU/velocity tracker.
Measured on the same frames:

    retinanet_resnet50_fpn_v2 (MPS)    262 ms/frame   finds players AND the ball
    fasterrcnn_resnet50_fpn_v2         338 ms/frame   no ball at 0.5
    fasterrcnn_mobilenet_v3_large_fpn  149 ms/frame   misses distant players

RetinaNet it is — ~100 s per 30 s clip, ~2.5 h per 45-minute half, which is a
job you can actually run over an archive overnight.

It writes the SAME artifact contract as stage02_segment.py (docs/ARTIFACTS.md)
so stages 03-08 do not care which tier produced it, with one added array:

    has_mask  int8 (N,)   1 = mask_k is a real segmentation
                          0 = mask_k is the box's inscribed ellipse, a stand-in

Consumers that need true silhouettes (kit-colour sampling in stage05) must check
`has_mask` and fall back to a torso rectangle rather than trusting a stand-in.

    python pipeline/stage02_detect.py                    # every registered video
    python pipeline/stage02_detect.py SNGS-021 --limit 50
    python pipeline/stage02_detect.py --model fasterrcnn --score 0.45
    python pipeline/stage02_detect.py SNGS-021 --redo
"""
from __future__ import annotations

import os

os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import load_registry, work_dir

# COCO ids in the torchvision detection models
COCO_PERSON = 1
COCO_BALL = 37

MODELS = {
    "retinanet": ("retinanet_resnet50_fpn_v2", "RetinaNet_ResNet50_FPN_V2_Weights"),
    "fasterrcnn": ("fasterrcnn_resnet50_fpn_v2", "FasterRCNN_ResNet50_FPN_V2_Weights"),
    "mobilenet": ("fasterrcnn_mobilenet_v3_large_fpn",
                  "FasterRCNN_MobileNet_V3_Large_FPN_Weights"),
}


# ---------------------------------------------------------------------------
# the pitch region — the single most valuable filter in the stage
#
# A broadcast frame is mostly crowd. RetinaNet dutifully finds a hundred people
# in the stands, and every one of them would become a "player asset". We keep
# only detections whose feet land on grass.

def pitch_mask(frames: list[np.ndarray]) -> np.ndarray:
    """Largest connected green region across a sample of frames, dilated."""
    acc = None
    for f in frames:
        hsv = cv2.cvtColor(f, cv2.COLOR_BGR2HSV)
        # grass under stadium light drifts a long way in hue; be generous and
        # let the connected-component step do the discriminating
        m = cv2.inRange(hsv, (25, 40, 30), (95, 255, 255))
        acc = m if acc is None else cv2.bitwise_or(acc, m)
    acc = cv2.morphologyEx(acc, cv2.MORPH_CLOSE, np.ones((25, 25), np.uint8))
    acc = cv2.morphologyEx(acc, cv2.MORPH_OPEN, np.ones((9, 9), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(acc, 8)
    if n <= 1:
        return np.ones(frames[0].shape[:2], np.uint8)
    biggest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    m = (lab == biggest).astype(np.uint8)
    # fill holes (players and lines punch through the grass) then grow a little,
    # because a player's feet can sit a few pixels off the mown surface
    ff = m.copy()
    h, w = m.shape
    cv2.floodFill(ff, np.zeros((h + 2, w + 2), np.uint8), (0, 0), 1)
    m = m | (1 - ff)
    return cv2.dilate(m, np.ones((21, 21), np.uint8))


# ---------------------------------------------------------------------------
# tracker
#
# A SORT-style associator: constant-velocity prediction, IoU gate, Hungarian
# assignment. Deliberately simple — stage04 does the physical filtering in pitch
# space, where a bad association is much easier to spot than it is here.

def torso_signature(img: np.ndarray, box: np.ndarray) -> np.ndarray:
    """A small hue/value histogram of a player's shirt.

    Two players of opposing teams have very different signatures, so this is
    what stops the associator from swapping them when their boxes overlap —
    which, measured, was the single biggest source of nonsense in the metrics:
    an identity switch teleports a player and manufactures a 30 m/s sprint that
    no amount of smoothing removes.

    Sampled from the upper-middle of the box, inset hard so grass and the
    opponent behind cannot leak in.
    """
    x0, y0, x1, y1 = box
    w, h = x1 - x0, y1 - y0
    a = int(max(0, x0 + 0.28 * w)); b = int(min(img.shape[1], x1 - 0.28 * w))
    c = int(max(0, y0 + 0.16 * h)); d = int(min(img.shape[0], y0 + 0.52 * h))
    if b - a < 2 or d - c < 2:
        return np.zeros(16, np.float32)
    patch = cv2.cvtColor(img[c:d, a:b], cv2.COLOR_BGR2HSV)
    hh = cv2.calcHist([patch], [0], None, [12], [0, 180]).ravel()
    vv = cv2.calcHist([patch], [2], None, [4], [0, 256]).ravel()
    sig = np.concatenate([hh, vv]).astype(np.float32)
    n = float(np.linalg.norm(sig))
    return sig / n if n > 1e-6 else sig


class Track:
    __slots__ = ("id", "box", "vel", "cls", "score", "age", "hits", "misses",
                 "last_frame", "sig")

    def __init__(self, tid, box, cls, score, frame, sig=None):
        self.id = tid
        self.box = box.astype(np.float32)
        self.vel = np.zeros(2, np.float32)
        self.cls = cls
        self.score = score
        self.age = 0
        self.hits = 1
        self.misses = 0
        self.last_frame = frame
        self.sig = sig if sig is not None else np.zeros(16, np.float32)

    def centre(self):
        return np.array([(self.box[0] + self.box[2]) / 2,
                         (self.box[1] + self.box[3]) / 2], np.float32)

    def predict(self):
        b = self.box.copy()
        b[[0, 2]] += self.vel[0]
        b[[1, 3]] += self.vel[1]
        return b

    def update(self, box, score, frame, sig=None):
        c0 = self.centre()
        self.box = box.astype(np.float32)
        c1 = self.centre()
        # a light velocity filter: enough to bridge a one-frame miss, not enough
        # to run away when a detection jitters
        self.vel = 0.6 * self.vel + 0.4 * (c1 - c0)
        self.score = score
        self.hits += 1
        self.misses = 0
        self.last_frame = frame
        if sig is not None and sig.any():
            # slow EMA: a shirt does not change, but a single frame of it can be
            # half-occluded, so no one observation should move the signature far
            self.sig = 0.9 * self.sig + 0.1 * sig
            n = float(np.linalg.norm(self.sig))
            if n > 1e-6:
                self.sig /= n


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)), np.float32)
    ax0, ay0, ax1, ay1 = [a[:, k][:, None] for k in range(4)]
    bx0, by0, bx1, by1 = [b[:, k][None, :] for k in range(4)]
    iw = np.clip(np.minimum(ax1, bx1) - np.maximum(ax0, bx0), 0, None)
    ih = np.clip(np.minimum(ay1, by1) - np.maximum(ay0, by0), 0, None)
    inter = iw * ih
    ua = (ax1 - ax0) * (ay1 - ay0) + (bx1 - bx0) * (by1 - by0) - inter
    return (inter / np.maximum(ua, 1e-6)).astype(np.float32)


class Tracker:
    def __init__(self, iou_min=0.25, max_miss=8, min_hits=3, appearance_w=0.35):
        self.tracks: list[Track] = []
        self.next_id = 1
        self.appearance_w = appearance_w
        self.iou_min = iou_min
        self.max_miss = max_miss
        self.min_hits = min_hits
        self.confirmed: set[int] = set()

    def step(self, boxes, scores, clss, frame, sigs=None):
        from scipy.optimize import linear_sum_assignment

        for t in self.tracks:
            t.age += 1

        out = {}
        for cls in (COCO_PERSON, COCO_BALL):
            sel = np.flatnonzero(clss == cls)
            dets = boxes[sel]
            dsc = scores[sel]
            dsig = sigs[sel] if sigs is not None else None
            pool = [t for t in self.tracks if t.cls == cls]
            pred = np.array([t.predict() for t in pool], np.float32) if pool \
                else np.zeros((0, 4), np.float32)

            M = iou_matrix(pred, dets)
            # Appearance only ever *breaks ties*: it is added to the IoU score
            # rather than replacing it, and the gate below is still on IoU. Kit
            # colour is nearly identical within a team, so trusting it too far
            # would trade one failure mode for another.
            if dsig is not None and M.size and cls == COCO_PERSON:
                tsig = np.array([t.sig for t in pool], np.float32)
                if tsig.size and dsig.size:
                    M = M + self.appearance_w * (tsig @ dsig.T)
            matched = {}
            if M.size:
                ri, ci = linear_sum_assignment(-M)
                iou = iou_matrix(pred, dets)
                for r, c in zip(ri, ci):
                    if iou[r, c] >= self.iou_min:
                        matched[c] = pool[r]

            used = set()
            for c, t in matched.items():
                t.update(dets[c], float(dsc[c]), frame,
                         dsig[c] if dsig is not None else None)
                out[sel[c]] = t
                used.add(c)
            for c in range(len(dets)):
                if c in used:
                    continue
                t = Track(self.next_id, dets[c], cls, float(dsc[c]), frame,
                          dsig[c] if dsig is not None else None)
                self.next_id += 1
                self.tracks.append(t)
                out[sel[c]] = t
            for t in pool:
                if t not in matched.values():
                    t.misses += 1

        self.tracks = [t for t in self.tracks if t.misses <= self.max_miss]
        for t in self.tracks:
            if t.hits >= self.min_hits:
                self.confirmed.add(t.id)
        return out


# ---------------------------------------------------------------------------

def ellipse_mask(w: int, h: int) -> np.ndarray:
    """The stand-in silhouette: the box's inscribed ellipse, narrowed.

    Not a segmentation and never claimed to be — has_mask=0 says so. It exists
    only so that consumers written against the SAM 3 tier have something of the
    right shape to index, and so a torso sample avoids the box corners, which
    are almost always grass.
    """
    m = np.zeros((h, w), np.uint8)
    cv2.ellipse(m, (w // 2, h // 2), (max(1, int(w * 0.34)), max(1, int(h * 0.47))),
                0, 0, 360, 1, -1)
    return m.astype(bool)


def process(vid: str, entry: dict, args) -> dict:
    wd = work_dir(vid)
    frames_dir = wd / "frames"
    paths = sorted(frames_dir.glob("f_*.jpg"))
    if not paths:
        raise SystemExit(f"[{vid}] no frames — run stage00_ingest.py first")
    if args.limit:
        paths = paths[: args.limit]

    masks_dir = wd / "masks"
    masks_dir.mkdir(parents=True, exist_ok=True)
    tracks_path = masks_dir / "tracks.json"
    if args.redo:
        for p in masks_dir.glob("frame_*.npz"):
            p.unlink()
        tracks_path.unlink(missing_ok=True)
    elif tracks_path.exists() and len(list(masks_dir.glob("frame_*.npz"))) >= len(paths):
        print(f"[detect] {vid}: current, skipping ({len(paths)} frames)")
        return json.loads(tracks_path.read_text())

    import torch
    from torchvision.models import detection as D

    dev = ("mps" if torch.backends.mps.is_available()
           else "cuda" if torch.cuda.is_available() else "cpu")
    ctor_name, weights_name = MODELS[args.model]
    ctor = getattr(D, ctor_name)
    weights = getattr(D, weights_name).DEFAULT
    kw = {"score_thresh": args.score} if args.model == "retinanet" \
        else {"box_score_thresh": args.score}
    model = ctor(weights=weights, **kw).to(dev).eval()
    print(f"[detect] {vid}: {ctor_name} on {dev}, {len(paths)} frames", flush=True)

    sample = [cv2.imread(str(p)) for p in paths[:: max(1, len(paths) // 8)][:8]]
    pmask = pitch_mask(sample)
    cov = float(pmask.mean())
    print(f"[detect] pitch region covers {cov*100:.0f}% of the frame", flush=True)

    tracker = Tracker(iou_min=args.iou, max_miss=args.max_miss,
                      appearance_w=args.appearance)
    presence: dict[int, dict] = {}
    t0 = time.time()
    n_kept = n_drop = 0

    for i, p in enumerate(paths):
        img = cv2.imread(str(p))
        t = torch.from_numpy(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)) \
            .permute(2, 0, 1).float().div(255).to(dev)
        with torch.inference_mode():
            o = model([t])[0]
        lab = o["labels"].cpu().numpy()
        sc = o["scores"].cpu().numpy()
        bx = o["boxes"].cpu().numpy().astype(np.float32)

        keep = np.isin(lab, (COCO_PERSON, COCO_BALL)) & (sc >= args.score)
        bx, sc, lab = bx[keep], sc[keep], lab[keep]

        # feet on grass, and not absurdly small or large
        if len(bx):
            fx = np.clip(((bx[:, 0] + bx[:, 2]) / 2).astype(int), 0, pmask.shape[1] - 1)
            fy = np.clip(bx[:, 3].astype(int), 0, pmask.shape[0] - 1)
            on_pitch = pmask[fy, fx] > 0
            hgt = bx[:, 3] - bx[:, 1]
            sane = (hgt >= args.min_h) & (hgt <= img.shape[0] * 0.75)
            # the ball is small by nature; exempt it from the height floor
            sane |= (lab == COCO_BALL) & (hgt >= 3)
            ok = on_pitch & sane
            n_drop += int((~ok).sum())
            bx, sc, lab = bx[ok], sc[ok], lab[ok]
        n_kept += len(bx)

        sigs = (np.stack([torso_signature(img, b) for b in bx])
                if len(bx) else np.zeros((0, 16), np.float32))
        assign = tracker.step(bx, sc, lab, i, sigs)

        n = len(bx)
        ids = np.zeros(n, np.int64)
        cls = np.zeros(n, np.int8)
        mrects = np.zeros((n, 4), np.int32)
        payload = {}
        for k in range(n):
            tr = assign[k]
            ids[k] = tr.id
            cls[k] = 0 if tr.cls == COCO_PERSON else 1
            x0, y0, x1, y1 = [int(round(v)) for v in bx[k]]
            x0 = max(0, x0); y0 = max(0, y0)
            x1 = min(img.shape[1], max(x0 + 1, x1))
            y1 = min(img.shape[0], max(y0 + 1, y1))
            mrects[k] = (x0, y0, x1, y1)
            payload[f"mask_{k}"] = np.packbits(ellipse_mask(x1 - x0, y1 - y0))
            rec = presence.setdefault(int(tr.id), {
                "frames": [], "score": 0.0, "cls": int(cls[k])})
            rec["frames"].append(i)
            rec["score"] = max(rec["score"], float(sc[k]))

        np.savez_compressed(
            masks_dir / f"frame_{i:05d}.npz",
            ids=ids, boxes=bx.astype(np.float32), scores=sc.astype(np.float32),
            mrects=mrects, cls=cls, has_mask=np.zeros(n, np.int8), **payload)

        if (i + 1) % 25 == 0 or i + 1 == len(paths):
            el = time.time() - t0
            rate = (i + 1) / el
            eta = (len(paths) - i - 1) / max(rate, 1e-6)
            print(f"[detect] {i+1}/{len(paths)}  {rate:.2f} f/s  "
                  f"eta {eta/60:.1f} min  {n} dets", flush=True)

    # A track seen only once or twice is a detector hiccup, not a player. We
    # keep its rows on disk (stage04 needs contiguous frames) but do not
    # advertise it.
    confirmed = {str(k): v for k, v in presence.items()
                 if len(v["frames"]) >= tracker.min_hits}
    meta = {
        "tier": "detect",
        "model": ctor_name,
        "device": dev,
        "score_thresh": args.score,
        "n_frames": len(paths),
        "pitch_coverage": round(cov, 4),
        "detections_kept": n_kept,
        "detections_dropped_off_pitch_or_size": n_drop,
        "seconds": round(time.time() - t0, 1),
        "truth_used": False,
    }
    out = {"prompts": ["person", "sports ball"], "meta": meta,
           "n_frames": len(paths), "tracks": confirmed}
    tracks_path.write_text(json.dumps(out))
    n_ball = sum(1 for v in confirmed.values() if v["cls"] == 1)
    print(f"[detect] {vid}: {len(confirmed)} tracks "
          f"({len(confirmed)-n_ball} player, {n_ball} ball) in "
          f"{meta['seconds']:.0f}s — dropped {n_drop} off-pitch/size detections")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vids", nargs="*")
    ap.add_argument("--model", default="retinanet", choices=sorted(MODELS))
    ap.add_argument("--score", type=float, default=0.45)
    ap.add_argument("--iou", type=float, default=0.25, help="association gate")
    ap.add_argument("--max-miss", type=int, default=8,
                    help="frames a track survives without a detection")
    ap.add_argument("--appearance", type=float, default=0.35,
                    help="weight of kit-colour similarity in the association "
                         "score; 0 disables it")
    ap.add_argument("--min-h", type=float, default=22.0,
                    help="minimum person box height in px")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--redo", action="store_true")
    args = ap.parse_args()

    reg = load_registry()
    entries = {v["vid"]: v for v in reg["videos"]}
    vids = args.vids or sorted(entries)
    if not vids:
        raise SystemExit("no videos registered — run stage00_ingest.py")
    bad = [v for v in vids if v not in entries]
    if bad:
        raise SystemExit(f"not registered: {bad}")

    fails = []
    for vid in vids:
        try:
            process(vid, entries[vid], args)
        except Exception as e:  # one bad video must not sink the batch
            fails.append((vid, f"{type(e).__name__}: {e}"))
            print(f"[detect] {vid} FAILED: {type(e).__name__}: {e}", flush=True)
    if fails:
        print("\nfailures:")
        for v, e in fails:
            print(f"  {v}: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
