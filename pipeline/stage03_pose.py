#!/usr/bin/env python
"""Stage 03 — RTMPose halpe26 2D keypoints on every person box.

Reads the masklets stage02 wrote (`masks/frame_%05d.npz`) and runs RTMPose-x
top-down on each box, one decoded frame serving every box in that frame.
Writes `data/work/<vid>/poses.npz` in the shape ARTIFACTS.md fixes:

    frame_idx (M,) int32   0-based analysis frame index (= the masks filename)
    obj_id    (M,) int64   SAM3 masklet id, so a pose row joins straight onto
                           a stage04 track without a matching step
    kp2d      (M,26,2) f32 halpe26, analysis-frame px
    kp2d_s    (M,26)   f32 per-keypoint confidence

2D only. KINESIS also ran RTMW3D (133 3D keypoints) on every box; it roughly
doubles the cost and nothing downstream of here consumes it — the biomech
stage works from halpe26 angles in the image plane plus the homography.

Ground truth carries boxes and pitch positions but no keypoints, so there is
no truth path to prefer here: every row is measured off the footage.

Resumability. A full match is hours of inference, so results are flushed to
`poses/part_%04d.npz` shards of `--shard` frames each. A shard records which
frames it covers; a rerun recomputes only the frames no shard has, then
concatenates. A kill therefore costs at most one shard of work, not the run.

    python pipeline/stage03_pose.py                     # every registered video
    python pipeline/stage03_pose.py SNGS-021 --limit 20 # first 20 frames
    python pipeline/stage03_pose.py --device mps        # try CoreML, fall back

onnxruntime on CPU is the default because it is the reference: it reproduces
the KINESIS numbers to 0.000 px. CoreML is ~9x faster on Apple silicon and
agrees on every keypoint the pipeline trusts, but its fp16 arithmetic lets the
SimCC argmax jump between modes on weak keypoints — measured on 22 players,
92% of keypoints agree within 2 px and the ones that do not have a median
confidence of 0.24, below KP_CONF_MIN. Mixing devices within a video is
therefore fine; mixing them within a study you intend to publish is not.
"""
from __future__ import annotations

import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import MIN_BOX_PX, ROOT, video_entry, video_ids, work_dir

# The same checkpoint KINESIS used. rtmlib resolves this to
# ~/.cache/rtmlib/hub/checkpoints/<stem>.onnx and only hits the network when
# that file is absent, so repeat runs are offline.
_OMM = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/onnx_sdk/")

# Three sizes of the same halpe26 model. Measured on this footage (1080p, ~22
# boxes/frame, onnxruntime CPU) with mean torso+leg keypoint confidence, which
# is the part biomechanics actually reads:
#
#   m 256x192    34 ms/box    0.65 – 0.76 by box height
#   l 384x288   101 ms/box
#   x 384x288   146 ms/box
#
# 'x' is four times the cost of 'm' for keypoints that feed the same angle
# calculation. At 375 frames a clip that is 20 minutes against 5. Default 'm',
# and let anyone who wants the extra fidelity ask for it.
POSE_MODELS = {
    "m": (_OMM + "rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192-"
                 "4d3e73dd_20230605.zip", (192, 256)),
    "l": (_OMM + "rtmpose-l_simcc-body7_pt-body7-halpe26_700e-384x288-"
                 "734182ce_20230605.zip", (288, 384)),
    "x": (_OMM + "rtmpose-x_simcc-body7_pt-body7-halpe26_700e-384x288-"
                 "7fb6e239_20230606.zip", (288, 384)),
}
RTMPOSE_X_HALPE26, MODEL_INPUT = POSE_MODELS["x"]   # kept for compatibility
N_KP = 26

# rtmlib's device vocabulary, and the onnxruntime provider each one asks for.
DEVICES = {
    "cpu": ("cpu", "CPUExecutionProvider"),
    "mps": ("mps", "CoreMLExecutionProvider"),
    "coreml": ("mps", "CoreMLExecutionProvider"),
    "cuda": ("cuda", "CUDAExecutionProvider"),
    "rocm": ("rocm", "ROCMExecutionProvider"),
}


# ---------------------------------------------------------------------------
# model


class PoseRunner:
    """RTMPose with a single, permanent fallback to CPU.

    A provider can be listed by onnxruntime and still fail — at session build,
    or on the first inference, when it cannot partition the graph (CoreML is
    the usual offender). Rebuilding on CPU once beats dying forty minutes into
    a video, so the fallback is caught in both places and is one-way.
    """

    def __init__(self, device: str = "cpu", size: str = "m"):
        self.want = device.lower()
        self.size = size
        self.url, self.input_size = POSE_MODELS[size]
        self.device = self._resolve(self.want)
        self.model = self._build(self.device)
        self.checked = self.device == "cpu"     # cpu needs no first-call probe

    def _resolve(self, want: str) -> str:
        key = want.split(":")[0]
        if key not in DEVICES:
            raise SystemExit(f"--device must be one of {sorted(DEVICES)}")
        rtm_dev, provider = DEVICES[key]
        if key == "cuda" and ":" in want:
            rtm_dev = want                      # rtmlib understands 'cuda:1'
        import onnxruntime as ort
        if provider not in ort.get_available_providers():
            print(f"[pose] {want}: {provider} not in onnxruntime "
                  f"({', '.join(ort.get_available_providers())}) — using cpu")
            return "cpu"
        return rtm_dev

    def _build(self, device: str):
        from rtmlib import RTMPose
        try:
            return RTMPose(onnx_model=self.url,
                           model_input_size=self.input_size,
                           backend="onnxruntime", device=device)
        except Exception as exc:
            if device == "cpu":
                raise
            print(f"[pose] {device} session failed ({type(exc).__name__}: {exc}) "
                  f"— using cpu")
            self.device = "cpu"
            return self._build("cpu")

    def __call__(self, img: np.ndarray, boxes: np.ndarray):
        try:
            kp, sc = self.model(img, bboxes=boxes.tolist())
        except Exception as exc:
            if self.checked or self.device == "cpu":
                raise
            print(f"[pose] {self.device} inference failed "
                  f"({type(exc).__name__}: {exc}) — falling back to cpu")
            self.device = "cpu"
            self.model = self._build("cpu")
            self.checked = True
            kp, sc = self.model(img, bboxes=boxes.tolist())
        self.checked = True
        if kp.shape[1] != N_KP:
            raise SystemExit(f"model returned {kp.shape[1]} keypoints, "
                             f"poses.npz is defined as halpe26")
        return kp.astype(np.float32), sc.astype(np.float32)


# ---------------------------------------------------------------------------
# inputs


def frame_path(frames: list[Path], idx: int) -> Path | None:
    """Analysis frame for 0-based mask index `idx`.

    stage00 numbers jpgs from 1, stage02 numbers mask files from 0. Prefer the
    name that convention implies and fall back to positional order so a
    differently zero-padded decode still lines up.
    """
    if not frames:
        return None
    named = frames[0].with_name(f"f_{idx + 1:05d}.jpg")
    if named.exists():
        return named
    return frames[idx] if 0 <= idx < len(frames) else None


def usable_boxes(path: Path, min_box: float, w: int, h: int):
    """ids, boxes for the person detections in one mask file, in mask order."""
    with np.load(path) as d:
        ids = d["ids"].astype(np.int64)
        boxes = d["boxes"].astype(np.float32)
        if ids.size == 0:
            return ids, boxes.reshape(0, 4)
        # A ball box is a 12 px blob; a 26-point human model asked to explain
        # it invents a skeleton. Masks without `cls` are all person.
        cls = (d["cls"].astype(np.int8) if "cls" in d.files
               else np.zeros(ids.shape, np.int8))
    keep = (cls == 0) & np.isfinite(boxes).all(axis=1)
    boxes = boxes.copy()
    boxes[:, 0::2] = np.clip(boxes[:, 0::2], 0, w)
    boxes[:, 1::2] = np.clip(boxes[:, 1::2], 0, h)
    # Height after clipping: RTMPose's affine crop is unreliable below
    # MIN_BOX_PX, and a box hanging off the frame edge is shorter than it looks.
    keep &= (boxes[:, 3] - boxes[:, 1]) >= min_box
    keep &= (boxes[:, 2] - boxes[:, 0]) >= 1.0
    return ids[keep], boxes[keep]


# ---------------------------------------------------------------------------
# shards


def shard_frames(path: Path, shard: int, min_box: float,
                 fresh_after: float) -> np.ndarray | None:
    """Frames a still-valid shard already holds, else None.

    Cheap on purpose: npz members decompress on access, so the keypoints stay
    on disk until something actually wants them. A shard written under a
    different grid or box filter is not valid — those settings change what the
    rows mean, and the file will be overwritten.
    """
    if not path.exists() or path.stat().st_mtime < fresh_after:
        return None
    try:
        with np.load(path) as d:
            if int(d["shard"]) != shard or not np.isclose(float(d["min_box"]), min_box):
                return None
            return d["frames_done"]
    except Exception:
        return None                              # truncated by a kill mid-write


def shard_rows(path: Path) -> dict:
    with np.load(path) as d:
        return {k: d[k] for k in ("frame_idx", "obj_id", "kp2d", "kp2d_s")}


def write_shard(path: Path, part: dict, shard: int, min_box: float) -> None:
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, shard=np.int32(shard), min_box=np.float32(min_box),
                        **part)
    tmp.replace(path)                            # never leave a half-written shard


# ---------------------------------------------------------------------------
# per video


def run_video(vid: str, args, runner_box: list) -> tuple[int, float] | None:
    """(new boxes, seconds), or None when this video could not be posed."""
    wd = work_dir(vid)
    mask_dir, pose_dir = wd / "masks", wd / "poses"
    out = wd / "poses.npz"

    masks = sorted(mask_dir.glob("frame_*.npz"))
    if not masks:
        print(f"[pose] {vid}: no masks — run stage02_segment.py first")
        return None
    frames = sorted((wd / "frames").glob("f_*.jpg"))
    if not frames:
        print(f"[pose] {vid}: no analysis frames — run stage00_ingest.py first")
        return None

    idx_of = {int(p.stem.split("_")[1]): p for p in masks}
    wanted = sorted(idx_of)
    if args.limit:
        wanted = wanted[: args.limit]
    mtime = {i: p.stat().st_mtime for i, p in idx_of.items()}
    newest = max(mtime[i] for i in wanted)

    if args.redo:
        shutil.rmtree(pose_dir, ignore_errors=True)

    groups: dict[int, list[int]] = {}
    for i in wanted:
        groups.setdefault(i // args.shard, []).append(i)
    fresh_after = {k: max(mtime[i] for i in fr) for k, fr in groups.items()}

    if not args.redo and out.exists() and out.stat().st_mtime >= newest:
        # Fresh output is not automatically sufficient output: a previous run
        # may have stopped at a smaller --limit. The shards say what was
        # really covered; with no shards at all, trust the file.
        covered: set[int] = set()
        for k in groups:
            d = shard_frames(pose_dir / f"part_{k:04d}.npz", args.shard,
                             args.min_box, fresh_after[k])
            if d is not None:
                covered.update(d.tolist())
        any_shard = pose_dir.exists() and any(pose_dir.glob("part_*.npz"))
        if not any_shard or set(wanted) <= covered:
            with np.load(out) as d:
                n = int(d["frame_idx"].shape[0])
            print(f"[pose] {vid}: cached ({n} rows) — --redo to rebuild")
            return 0, 0.0
        print(f"[pose] {vid}: extending — {len(set(wanted) - covered)} frames "
              f"not in the existing output")
    pose_dir.mkdir(parents=True, exist_ok=True)

    try:
        a = video_entry(vid)["analysis"]
        w, h = int(a["width"]), int(a["height"])
    except (KeyError, TypeError):
        h, w = cv2.imread(str(frames[0])).shape[:2]

    parts: list[dict] = []
    n_new = 0
    t0 = time.time()
    for k in sorted(groups):
        path = pose_dir / f"part_{k:04d}.npz"
        done_arr = shard_frames(path, args.shard, args.min_box, fresh_after[k])
        done = set(done_arr.tolist()) if done_arr is not None else set()
        todo = [i for i in groups[k] if i not in done]
        if not todo:
            parts.append(shard_rows(path))
            continue

        rows = {"frame_idx": [], "obj_id": [], "kp2d": [], "kp2d_s": []}
        for i in todo:
            ids, boxes = usable_boxes(idx_of[i], args.min_box, w, h)
            done.add(i)                          # an empty frame is still done
            if ids.size == 0:
                continue
            fp = frame_path(frames, i)
            if fp is None or not fp.exists():
                print(f"[pose] {vid}: frame {i} missing on disk, skipped")
                continue
            img = cv2.imread(str(fp))            # BGR, as rtmlib expects
            if img is None:
                print(f"[pose] {vid}: frame {i} unreadable, skipped")
                continue
            if runner_box[0] is None:
                runner_box[0] = PoseRunner(args.device, args.model)
                print(f"[pose] RTMPose-x halpe26 on {runner_box[0].device}")
                t0 = time.time()                 # don't bill model load to throughput
            kp, sc = runner_box[0](img, boxes)
            rows["frame_idx"].append(np.full(ids.shape, i, np.int32))
            rows["obj_id"].append(ids)
            rows["kp2d"].append(kp)
            rows["kp2d_s"].append(sc)
            n_new += int(ids.size)
            if n_new and (i % 25 == 0):
                el = max(time.time() - t0, 1e-6)
                print(f"[pose] {vid} frame {i}/{wanted[-1]} | {n_new} boxes | "
                      f"{n_new / el:.1f} box/s", flush=True)

        part = {
            "frame_idx": (np.concatenate(rows["frame_idx"]) if rows["frame_idx"]
                          else np.zeros(0, np.int32)),
            "obj_id": (np.concatenate(rows["obj_id"]) if rows["obj_id"]
                       else np.zeros(0, np.int64)),
            "kp2d": (np.concatenate(rows["kp2d"]) if rows["kp2d"]
                     else np.zeros((0, N_KP, 2), np.float32)),
            "kp2d_s": (np.concatenate(rows["kp2d_s"]) if rows["kp2d_s"]
                       else np.zeros((0, N_KP), np.float32)),
        }
        if done_arr is not None:                 # grow the shard, never shrink it
            have = shard_rows(path)
            part = {key: np.concatenate([have[key], part[key]])
                    for key in part}
        part["frames_done"] = np.array(sorted(done), np.int32)
        write_shard(path, part, args.shard, args.min_box)
        parts.append(part)

    elapsed = time.time() - t0
    frame_idx = np.concatenate([p["frame_idx"] for p in parts]).astype(np.int32)
    obj_id = np.concatenate([p["obj_id"] for p in parts]).astype(np.int64)
    kp2d = np.concatenate([p["kp2d"] for p in parts]).astype(np.float32)
    kp2d_s = np.concatenate([p["kp2d_s"] for p in parts]).astype(np.float32)

    # A reused shard may hold frames outside a --limit run, and shard order is
    # not row order. Cut to what was asked for, then sort so downstream joins
    # can searchsorted on (frame, obj).
    want_set = np.array(wanted, np.int32)
    sel = np.isin(frame_idx, want_set)
    frame_idx, obj_id = frame_idx[sel], obj_id[sel]
    kp2d, kp2d_s = kp2d[sel], kp2d_s[sel]
    order = np.lexsort((obj_id, frame_idx))
    np.savez_compressed(out, frame_idx=frame_idx[order], obj_id=obj_id[order],
                        kp2d=kp2d[order], kp2d_s=kp2d_s[order])

    d = np.load(out)                             # prove the artifact reads back
    m = d["frame_idx"].shape[0]
    ok = (d["kp2d"].shape == (m, N_KP, 2) and d["kp2d_s"].shape == (m, N_KP)
          and d["frame_idx"].dtype == np.int32 and d["obj_id"].dtype == np.int64)
    conf = float(np.median(d["kp2d_s"])) if m else 0.0
    rate = (f"{n_new / elapsed:.1f} box/s" if n_new and elapsed > 0
            else "no new boxes")
    print(f"[pose] {vid}: {m} rows over {len(wanted)} frames "
          f"({n_new} new, {rate}), median kp conf {conf:.2f} -> "
          f"{out.relative_to(ROOT)}{'' if ok else '  [SHAPE MISMATCH]'}")
    if not ok:
        raise SystemExit(f"{out} does not match the ARTIFACTS.md shape")
    return n_new, elapsed


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vids", nargs="*", help="video ids; default every registered video")
    ap.add_argument("--min-box", type=float, default=MIN_BOX_PX,
                    help=f"skip boxes shorter than this many px (default {MIN_BOX_PX:g})")
    ap.add_argument("--shard", type=int, default=500,
                    help="flush results every N frames (default 500)")
    ap.add_argument("--limit", type=int, default=0,
                    help="process only the first N frames of each video")
    ap.add_argument("--device", default="cpu",
                    help="cpu | mps | coreml | cuda[:N] | rocm; falls back to "
                         "cpu when the provider is missing or refuses the graph")
    ap.add_argument("--model", default="m", choices=sorted(POSE_MODELS),
                    help="RTMPose size: m is 4x faster than x for keypoints "
                         "that feed the same angle calculation (default m)")
    ap.add_argument("--redo", action="store_true",
                    help="discard existing shards and recompute")
    args = ap.parse_args()
    if args.shard < 1:
        raise SystemExit("--shard must be >= 1")
    if args.device.split(":")[0].lower() not in DEVICES:
        raise SystemExit(f"--device must be one of {sorted(DEVICES)}")

    vids = args.vids or video_ids()
    if not vids:
        raise SystemExit("no videos registered — run pipeline/stage00_ingest.py")

    runner_box = [None]                          # built on first real work
    total, elapsed = 0, 0.0
    failed: list[str] = []
    for vid in vids:
        try:
            r = run_video(vid, args, runner_box)
        except Exception as exc:                 # one bad video, not the batch
            print(f"[pose] {vid} FAILED: {type(exc).__name__}: {exc}", flush=True)
            failed.append(vid)
            continue
        if r is None:
            failed.append(vid)
            continue
        n, el = r
        total += n
        elapsed += el
    if total:
        print(f"[pose] {total} boxes in {elapsed:.0f}s "
              f"({total / max(elapsed, 1e-6):.1f} box/s) over {len(vids)} video(s)")
    if failed:
        # A stage that produced nothing must not report success: the orchestrator
        # would mark it done and stage04 would fail on the missing artifact.
        print(f"[pose] FAILED on {len(failed)} video(s): {', '.join(failed)}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
