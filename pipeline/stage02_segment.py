#!/usr/bin/env python
"""Stage 02 — SAM3 video segmentation of the analysis frames, in chunks.

Two text prompts run in one session: "person" gives us the players and the
officials, "ball" gives us the object every possession, pass and turnover
metric downstream is defined against. Each detection carries `cls` — 0 person,
1 ball — so stage04 never has to guess which masklet is the ball.

The KINESIS study loaded a 30 s clip into RAM and segmented it in a single SAM3
session. A 45-minute half at 12.5 fps is 33 750 frames; the frames alone are
~200 GB decoded, and SAM3's per-session memory bank grows with the video. So we
walk the video in overlapping CHUNKS (default 150 frames, 24 of them shared
with the previous chunk) and run one session per chunk.

Masklet ids are only stable *within* a session, so the chunk seam is the whole
problem. The rule, in one sentence: two masklets are the same object when their
space-time tubes over the shared frames agree,

    IoU = sum_f |A_f AND B_f| / (sum_f |A_f| + sum_f |B_f| - sum_f |A_f AND B_f|)

computed only between masklets of the same class, matched greedily from the
highest IoU down, one-to-one, with anything under --min-iou left unmatched. The
older id wins; unmatched incoming masklets get a fresh globally unique id.
Summing areas over the whole window before dividing — rather than averaging
per-frame IoUs — is what makes the rule reject a masklet that only overlaps for
two frames of the twenty-four.

Each frame is written exactly once, by the chunk that has the most temporal
context at that point: chunk k owns frames [start_k + overlap, end_k), so a
frame is always emitted from a session that has already watched at least
`overlap` frames of run-up. The shared frames are re-segmented purely to be
matched against, then thrown away.

A caveat measured on SNGS-021, not a guess: SAM3 resizes every frame to
1008x1008, which turns a 1080p broadcast ball into ~6 px. Its peak score at the
annotated ball position is 0.015 against a 0.5 detection floor, so the "ball"
prompt legitimately returns nothing on wide broadcast footage. The channel is
wired and tagged regardless — tighter framing, or a small-object detector in
front of it, is what makes it fire — and the run prints a WARNING for any prompt
that produced no tracks so stage06 is never quietly starved.

Ground truth is deliberately not consulted here. Segmentation is the one place
the product must report what the model actually saw; stage09 scores it against
`data/truth/<vid>.json` afterwards. `tracks.json` records that under
`meta.truth_used`.

    python pipeline/stage02_segment.py                     # every registered video
    python pipeline/stage02_segment.py SNGS-021 --limit 24
    python pipeline/stage02_segment.py --chunk 200 --overlap 32 --device cuda
    python pipeline/stage02_segment.py SNGS-021 --redo
"""
from __future__ import annotations

import os

# MPS still lacks a few ops SAM3 reaches for; the CPU fallback is cheaper than
# refusing to run. Must be set before torch is imported.
os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")

import argparse
import gc
import json
import sys
import time
from collections import defaultdict, deque
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import MODEL_DIR, load_registry, video_entry, work_dir

DEFAULT_PROMPTS = ("person", "ball")
DEFAULT_CHUNK = 150
DEFAULT_OVERLAP = 24
DEFAULT_MIN_IOU = 0.30
PROGRESS_EVERY = 25          # frames between progress lines, on a long run
STATE_VERSION = 1


# ---------------------------------------------------------------------------
# class tagging
#
# ARTIFACTS.md fixes cls 0 = person, 1 = ball. Deriving it from the *position*
# of the prompt in --prompts would silently invert the contract for anyone who
# passes them the other way round, so it is derived from the prompt text.

def prompt_cls(text: str) -> int:
    return 1 if "ball" in text.lower() else 0


# ---------------------------------------------------------------------------
# a detection, stored the way it lands on disk


class Det:
    """One masklet on one frame: box, score, class, and the mask as a packed crop.

    The crop representation is what makes seam matching cheap — an exact mask
    IoU between two detections only touches the intersection of their bounding
    rectangles, so a full 1080p frame is never allocated during stitching.
    """

    __slots__ = ("oid", "cls", "score", "box", "rect", "bits", "_m", "_area")

    def __init__(self, oid: int, cls: int, score: float,
                 box: np.ndarray, rect: np.ndarray, bits: np.ndarray,
                 mask: np.ndarray | None = None):
        self.oid = int(oid)
        self.cls = int(cls)
        self.score = float(score)
        self.box = box
        self.rect = rect
        self.bits = bits
        self._m = mask
        self._area: int | None = None

    @property
    def mask(self) -> np.ndarray:
        if self._m is None:
            x0, y0, x1, y1 = (int(v) for v in self.rect)
            h, w = y1 - y0, x1 - x0
            self._m = np.unpackbits(self.bits, count=h * w).astype(bool).reshape(h, w)
        return self._m

    @property
    def area(self) -> int:
        if self._area is None:
            self._area = int(np.count_nonzero(self.mask))
        return self._area


def _tight_rect(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """x0,y0,x1,y1 of the True region, or None when the mask is empty."""
    rows = mask.any(1)
    if not rows.any():
        return None
    cols = mask.any(0)
    y0 = int(rows.argmax())
    y1 = int(rows.size - rows[::-1].argmax())
    x0 = int(cols.argmax())
    x1 = int(cols.size - cols[::-1].argmax())
    return x0, y0, x1, y1


def mask_inter(a: Det, b: Det) -> int:
    """Exact pixel intersection of two detections' masks."""
    ax0, ay0, ax1, ay1 = (int(v) for v in a.rect)
    bx0, by0, bx1, by1 = (int(v) for v in b.rect)
    x0, y0 = max(ax0, bx0), max(ay0, by0)
    x1, y1 = min(ax1, bx1), min(ay1, by1)
    if x1 <= x0 or y1 <= y0:
        return 0
    ma = a.mask[y0 - ay0:y1 - ay0, x0 - ax0:x1 - ax0]
    mb = b.mask[y0 - by0:y1 - by0, x0 - bx0:x1 - bx0]
    return int(np.count_nonzero(ma & mb))


# ---------------------------------------------------------------------------
# npz io


def write_frame(masks_dir: Path, gidx: int, dets: list[Det]) -> None:
    n = len(dets)
    ids = np.array([d.oid for d in dets], np.int64)
    cls = np.array([d.cls for d in dets], np.int8)
    scores = np.array([d.score for d in dets], np.float32)
    boxes = (np.stack([d.box for d in dets]).astype(np.float32) if n
             else np.zeros((0, 4), np.float32))
    mrects = (np.stack([d.rect for d in dets]).astype(np.int32) if n
              else np.zeros((0, 4), np.int32))
    payload = {f"mask_{k}": d.bits for k, d in enumerate(dets)}
    # ARTIFACTS.md: has_mask==1 means mask_k is a real segmentation. Every mask
    # here came out of SAM3, so it is; stage02_detect writes 0 for its ellipse
    # stand-ins. Consumers that need a true silhouette key off this.
    np.savez_compressed(masks_dir / f"frame_{gidx:05d}.npz",
                        ids=ids, boxes=boxes, scores=scores, mrects=mrects,
                        cls=cls, has_mask=np.ones(n, np.int8), **payload)


def read_frame(path: Path) -> list[Det]:
    with np.load(path) as z:
        ids, cls = z["ids"], z["cls"]
        boxes, scores, mrects = z["boxes"], z["scores"], z["mrects"]
        return [Det(int(ids[k]), int(cls[k]), float(scores[k]),
                    boxes[k].astype(np.float32), mrects[k].astype(np.int32),
                    z[f"mask_{k}"])
                for k in range(len(ids))]


# ---------------------------------------------------------------------------
# the seam


def stitch(prev: list[list[Det]], new: list[list[Det]],
           min_iou: float) -> tuple[dict[int, int], list[tuple[float, int, int]]]:
    """Map incoming masklet ids to outgoing ones over the shared frames.

    `prev` and `new` are per-frame detection lists for the *same* global frames,
    `prev` carrying already-final global ids and `new` carrying this session's
    local ids. Returns {local id: global id} for the pairs that matched, plus
    the ranked candidate list for logging.
    """
    area_g: dict[int, int] = defaultdict(int)
    area_l: dict[int, int] = defaultdict(int)
    inter: dict[tuple[int, int], int] = defaultdict(int)

    for old, cur in zip(prev, new):
        for d in old:
            area_g[d.oid] += d.area
        for d in cur:
            area_l[d.oid] += d.area
        for a in old:
            for b in cur:
                # A person masklet must never inherit the ball's id, however
                # well the pixels happen to line up when a striker shields it.
                if a.cls != b.cls:
                    continue
                i = mask_inter(a, b)
                if i:
                    inter[(a.oid, b.oid)] += i

    cands: list[tuple[float, int, int]] = []
    for (g, l), i in inter.items():
        u = area_g[g] + area_l[l] - i
        if u > 0:
            cands.append((i / u, g, l))
    cands.sort(reverse=True)

    used_g: set[int] = set()
    used_l: set[int] = set()
    out: dict[int, int] = {}
    for iou, g, l in cands:
        if iou < min_iou or g in used_g or l in used_l:
            continue
        used_g.add(g)
        used_l.add(l)
        out[l] = g
    return out, cands


# ---------------------------------------------------------------------------
# chunk planning


def chunk_plan(n: int, chunk: int, overlap: int) -> list[tuple[int, int]]:
    """[start, end) analysis-frame ranges, each sharing `overlap` with the last."""
    plan: list[list[int]] = []
    s = 0
    while s < n:
        e = min(s + chunk, n)
        plan.append([s, e])
        if e >= n:
            break
        s = e - overlap
    # A trailing chunk that is nothing but overlap would write no frames at all;
    # absorb it into its predecessor (at most `overlap - 1` extra frames of RAM).
    if len(plan) > 1 and plan[-1][1] - plan[-1][0] <= overlap:
        plan[-2][1] = plan[-1][1]
        plan.pop()
    return [(a, b) for a, b in plan]


def _hms(sec: float) -> str:
    sec = max(0, int(sec))
    h, rem = divmod(sec, 3600)
    m, s = divmod(rem, 60)
    return f"{h}h{m:02d}m" if h else (f"{m}m{s:02d}s" if m else f"{s}s")


# ---------------------------------------------------------------------------
# one video


def segment_video(vid: str, model, processor, *, device: str, dtype,
                  prompts: list[str], chunk: int, overlap: int,
                  min_iou: float, limit: int, redo: bool) -> bool:
    wd = work_dir(vid)
    frames_dir = wd / "frames"
    masks_dir = wd / "masks"
    paths = sorted(frames_dir.glob("f_*.jpg"))
    if not paths:
        print(f"[stage02] {vid}: no frames in {frames_dir} — run stage00_ingest.py")
        return False
    if limit:
        paths = paths[:limit]
    n = len(paths)
    overlap = min(overlap, chunk // 2)
    plan = chunk_plan(n, chunk, overlap)
    fp = {"chunk": chunk, "overlap": overlap, "prompts": prompts, "n_frames": n,
          "version": STATE_VERSION}

    masks_dir.mkdir(parents=True, exist_ok=True)
    state_path = masks_dir / "_state.json"
    tracks_path = masks_dir / "tracks.json"

    def wipe():
        for p in masks_dir.glob("frame_*.npz"):
            p.unlink()
        state_path.unlink(missing_ok=True)
        tracks_path.unlink(missing_ok=True)

    if redo:
        wipe()

    state = None
    if state_path.exists():
        try:
            state = json.loads(state_path.read_text())
        except json.JSONDecodeError:
            state = None

    start_chunk = 0
    tracks: dict[str, dict] = {}
    next_gid = 0
    if state is not None and state.get("fingerprint") != fp:
        # Different chunking means different seams, so ids from the old run
        # cannot be continued. Start over rather than emit a corrupt id space.
        print(f"[stage02] {vid}: chunking changed since the last run — restarting")
        wipe()
    elif state is not None and not tracks_path.exists():
        print(f"[stage02] {vid}: tracks.json is missing — restarting")
        wipe()
    elif state is not None:
        if state.get("frames_done") == n:
            # ffmpeg writes analysis frames in order, so the last one is the
            # newest; no need to stat 30 000 files to decide staleness.
            if tracks_path.stat().st_mtime >= paths[-1].stat().st_mtime:
                print(f"[stage02] {vid}: up to date ({n} frames) — skip")
                return True
            print(f"[stage02] {vid}: frames are newer than masks — redoing")
            wipe()
        else:
            start_chunk = min(int(state.get("chunks_done", 0)), len(plan))
            next_gid = int(state.get("next_gid", 0))
            tracks = json.loads(tracks_path.read_text()).get("tracks", {})
            if start_chunk >= len(plan):     # plan finished but frames_done lied
                print(f"[stage02] {vid}: resume state is inconsistent — restarting")
                wipe()
                start_chunk, next_gid, tracks = 0, 0, {}

    # The frames the next chunk must match against are the last `overlap` frames
    # its predecessor wrote — already on disk, with final global ids.
    carry: deque[tuple[int, list[Det]]] = deque(maxlen=max(1, overlap))
    if start_chunk > 0:
        s0 = plan[start_chunk][0]
        for g in range(s0, s0 + overlap):
            p = masks_dir / f"frame_{g:05d}.npz"
            if not p.exists():
                print(f"[stage02] {vid}: resume state is missing {p.name} — restarting")
                wipe()
                start_chunk, next_gid, tracks = 0, 0, {}
                carry.clear()
                break
            carry.append((g, read_frame(p)))

    if start_chunk == 0:
        # `stage02_detect.py` writes the same filenames. Starting from scratch
        # means clearing whatever is there, or a short run would leave this
        # video's masks half ours and half another producer's.
        wipe()
        tracks, next_gid = {}, 0

    proc_total = sum(e - s for s, e in plan[start_chunk:])
    proc_done = 0
    # A 45-minute half wants a line every 25 frames; a 24-frame smoke test still
    # needs to show a rate, so tighten the interval on short runs.
    every = max(1, min(PROGRESS_EVERY, proc_total // 6))
    t0 = time.time()
    print(f"[stage02] {vid}: {n} frames, {len(plan)} chunks of {chunk} "
          f"(overlap {overlap}), resuming at chunk {start_chunk + 1}")

    import torch

    for ci in range(start_chunk, len(plan)):
        s, e = plan[ci]
        ov = 0 if ci == 0 else overlap
        tc = time.time()
        frames = [cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
                  for p in paths[s:e]]
        session = processor.init_video_session(
            video=frames,
            inference_device=device,
            inference_state_device="cpu",
            processing_device="cpu",
            video_storage_device="cpu",
            dtype=dtype,
        )
        # The session keeps its own resized copy; the decoded RGB is ~6 MB a
        # frame and we are about to hold a second chunk's worth of masks.
        del frames
        session = processor.add_text_prompt(session, list(prompts))

        head: list[list[Det]] = []
        lid2gid: dict[int, int] = {}
        lid_cls: dict[int, int] = {}
        stitched = False
        n_obj = 0
        n_written = 0

        with torch.inference_mode():
            for out in model.propagate_in_video_iterator(session):
                res = processor.postprocess_outputs(session, out)
                li = int(out.frame_idx)
                g = s + li

                ids = res["object_ids"].cpu().numpy().astype(np.int64)
                boxes = res["boxes"].float().cpu().numpy().astype(np.float32)
                scores = res["scores"].float().cpu().numpy().astype(np.float32)
                masks = res["masks"].cpu().numpy()
                for text, oids in (res.get("prompt_to_obj_ids") or {}).items():
                    c = prompt_cls(text)
                    for o in oids:
                        lid_cls[int(o)] = c

                dets: list[Det] = []
                for k in range(len(ids)):
                    m = masks[k]
                    if m.ndim == 3:
                        m = m[0]
                    m = m.astype(bool, copy=False)
                    r = _tight_rect(m)
                    if r is None:            # postprocess already drops these
                        continue
                    x0, y0, x1, y1 = r
                    crop = m[y0:y1, x0:x1]
                    dets.append(Det(
                        int(ids[k]), lid_cls.get(int(ids[k]), 0), float(scores[k]),
                        boxes[k], np.array(r, np.int32), np.packbits(crop),
                        mask=crop))

                proc_done += 1

                if li < ov:
                    head.append(dets)
                    continue

                if ov and not stitched:
                    prev = [d for _, d in carry]
                    if len(prev) != len(head):
                        raise RuntimeError(
                            f"{vid}: seam misaligned at chunk {ci} "
                            f"({len(prev)} carried vs {len(head)} incoming)")
                    lid2gid, cands = stitch(prev, head, min_iou)
                    kept = sum(1 for iou, _, _ in cands if iou >= min_iou)
                    print(f"[stage02] {vid}: seam {ci} — {len(lid2gid)} ids carried "
                          f"forward of {len({d.oid for f in head for d in f})} "
                          f"({kept} candidate pairs above {min_iou:g})", flush=True)
                    head = []
                    stitched = True

                for d in dets:
                    gid = lid2gid.get(d.oid)
                    if gid is None:
                        gid = next_gid
                        next_gid += 1
                        lid2gid[d.oid] = gid
                    d.oid = gid
                    rec = tracks.setdefault(str(gid),
                                            {"frames": [], "score": 0.0, "cls": d.cls})
                    rec["frames"].append(g)
                    rec["score"] = max(rec["score"], d.score)
                    rec["cls"] = d.cls

                write_frame(masks_dir, g, dets)
                carry.append((g, dets))
                n_obj = len(dets)
                n_written += 1

                if proc_done % every == 0:
                    el = time.time() - t0
                    rate = proc_done / max(el, 1e-6)
                    eta = (proc_total - proc_done) / max(rate, 1e-6)
                    print(f"[stage02] {vid} chunk {ci + 1}/{len(plan)} · "
                          f"frame {g + 1}/{n} · {rate:.2f} fr/s · "
                          f"ETA {_hms(eta)} · {n_obj} obj", flush=True)

        want = e - (s + ov)
        if n_written != want:
            raise RuntimeError(f"{vid}: chunk {ci} wrote {n_written} frames, "
                               f"expected {want} — the seam would be broken")

        del session
        gc.collect()
        if device == "mps" and hasattr(torch, "mps"):
            torch.mps.empty_cache()
        elif device == "cuda":
            torch.cuda.empty_cache()

        frames_done = plan[ci][1]
        _save(tracks_path, state_path, vid, prompts, n, tracks, fp,
              ci + 1, next_gid, frames_done, device, dtype, chunk, overlap, min_iou)
        print(f"[stage02] {vid}: chunk {ci + 1}/{len(plan)} done "
              f"[{s}:{e}] in {_hms(time.time() - tc)} · "
              f"{len(tracks)} tracks so far", flush=True)

    el = time.time() - t0
    per_cls: dict[int, int] = defaultdict(int)
    for r in tracks.values():
        per_cls[int(r["cls"])] += 1
    # Several prompts can share a class ("person", "goalkeeper"), so report by
    # class rather than by prompt and name each class after its first prompt.
    label: dict[int, str] = {}
    for p in prompts:
        label.setdefault(prompt_cls(p), p)
    counts = " / ".join(f"{per_cls[c]} {label[c]}" for c in sorted(label))
    print(f"[stage02] {vid}: DONE {n} frames, {len(tracks)} tracks "
          f"({counts}) in {_hms(el)} ({proc_done / max(el, 1e-6):.2f} fr/s)")
    for c, p in sorted(label.items()):
        if per_cls[c] == 0:
            # Worth shouting about: SAM3 resizes to 1008x1008, so a broadcast
            # ball (~12 px at 1080p) lands below its detection floor and the
            # possession metrics in stage06 will have nothing to chew on.
            print(f"[stage02] {vid}: WARNING prompt {p!r} (cls {c}) produced no tracks")
    return True


def _save(tracks_path: Path, state_path: Path, vid: str, prompts: list[str],
          n: int, tracks: dict, fp: dict, chunks_done: int, next_gid: int,
          frames_done: int, device: str, dtype, chunk: int, overlap: int,
          min_iou: float) -> None:
    tracks_path.write_text(json.dumps({
        "prompts": list(prompts),
        "n_frames": n,
        "tracks": tracks,
        "meta": {
            "vid": vid,
            "stage": "stage02_segment",
            "model": str(MODEL_DIR),
            "device": device,
            "dtype": str(dtype).replace("torch.", ""),
            "chunk": chunk,
            "overlap": overlap,
            "min_iou": min_iou,
            "prompt_cls": {p: prompt_cls(p) for p in prompts},
            "frames_done": frames_done,
            # Segmentation reports what the model saw; truth is scored against
            # it in stage09, never folded into it here.
            "truth_used": False,
        },
    }))
    state_path.write_text(json.dumps({
        "fingerprint": fp, "chunks_done": chunks_done,
        "next_gid": next_gid, "frames_done": frames_done,
    }))


# ---------------------------------------------------------------------------


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vids", nargs="*", help="video ids; default every registered video")
    ap.add_argument("--prompts", nargs="+", default=list(DEFAULT_PROMPTS),
                    help='text prompts; cls 1 is any prompt containing "ball"')
    ap.add_argument("--chunk", type=int, default=DEFAULT_CHUNK,
                    help="analysis frames per SAM3 session")
    ap.add_argument("--overlap", type=int, default=DEFAULT_OVERLAP,
                    help="frames shared between consecutive chunks, for id stitching")
    ap.add_argument("--min-iou", type=float, default=DEFAULT_MIN_IOU,
                    help="space-time IoU needed to carry a masklet id across a seam")
    ap.add_argument("--dtype", default=None, choices=["bf16", "f32"])
    ap.add_argument("--device", default=None, choices=["mps", "cuda", "cpu"])
    ap.add_argument("--limit", type=int, default=0,
                    help="only the first N analysis frames (debug)")
    ap.add_argument("--redo", action="store_true", help="ignore existing masks")
    args = ap.parse_args()

    if args.chunk < 4:
        raise SystemExit("--chunk must be at least 4")
    if args.overlap < 1:
        raise SystemExit("--overlap must be at least 1")

    import torch

    if args.device:
        device = args.device
    elif torch.backends.mps.is_available():
        device = "mps"
    elif torch.cuda.is_available():
        device = "cuda"
    else:
        device = "cpu"
    # bf16 on CPU falls back to slow reference kernels for most convolutions.
    name = args.dtype or ("f32" if device == "cpu" else "bf16")
    dtype = torch.bfloat16 if name == "bf16" else torch.float32

    reg = load_registry()
    vids = args.vids or [v["vid"] for v in reg["videos"]]
    if not vids:
        raise SystemExit("registry is empty — run pipeline/stage00_ingest.py")
    for v in vids:
        video_entry(v)   # raises with a useful message if unregistered

    if not Path(MODEL_DIR).exists():
        raise SystemExit(f"SAM3 weights not found at {MODEL_DIR} — see config.MODEL_DIR")

    from transformers import Sam3VideoModel, Sam3VideoProcessor

    t0 = time.time()
    print(f"[stage02] device={device} dtype={name} prompts={args.prompts} "
          f"chunk={args.chunk} overlap={args.overlap}")
    model = Sam3VideoModel.from_pretrained(str(MODEL_DIR), dtype=dtype).to(device).eval()
    processor = Sam3VideoProcessor.from_pretrained(str(MODEL_DIR))
    print(f"[stage02] model loaded in {time.time() - t0:.1f}s")

    ok = 0
    for v in vids:
        ok += bool(segment_video(
            v, model, processor, device=device, dtype=dtype,
            prompts=args.prompts, chunk=args.chunk, overlap=args.overlap,
            min_iou=args.min_iou, limit=args.limit, redo=args.redo))
    print(f"[stage02] {ok}/{len(vids)} videos segmented in {_hms(time.time() - t0)}")
    return 0 if ok == len(vids) else 1


if __name__ == "__main__":
    sys.exit(main())
