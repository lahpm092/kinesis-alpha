#!/usr/bin/env python
"""Stage 00 — register match videos and decode analysis frames.

The product takes *many* long videos. This stage is the only one that touches
raw footage: it probes each file, records it in `data/registry.json`, and
decodes frames at FPS_ANALYSIS into the video's work directory. Everything
downstream reads frames and never re-opens the source.

    python pipeline/stage00_ingest.py                    # every mp4 in data/videos
    python pipeline/stage00_ingest.py SNGS-021 SNGS-033  # named videos
    python pipeline/stage00_ingest.py --window 60 300    # only seconds 60..300
    python pipeline/stage00_ingest.py --scale 1280       # decode at 1280 wide
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import (FPS_ANALYSIS, TRUTH_DIR, VIDEO_DIR, load_registry,
                    save_registry, work_dir)


def probe(path: Path) -> dict:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "stream=width,height,avg_frame_rate,nb_frames,duration",
         "-show_entries", "format=duration,size",
         "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout
    d = json.loads(out)
    st = d["streams"][0]
    num, den = (st.get("avg_frame_rate") or "25/1").split("/")
    fps = float(num) / float(den or 1)
    dur = float(st.get("duration") or d["format"].get("duration") or 0)
    return {
        "width": int(st["width"]),
        "height": int(st["height"]),
        "fps": round(fps, 4),
        "duration": round(dur, 3),
        "bytes": int(d["format"].get("size", 0)),
    }


def decode_frames(path: Path, out_dir: Path, fps: float, window: tuple | None,
                  scale: int | None) -> int:
    out_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(out_dir.glob("f_*.jpg"))
    if existing:
        print(f"  frames cached ({len(existing)})")
        return len(existing)
    cmd = ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y"]
    if window:
        cmd += ["-ss", str(window[0]), "-to", str(window[1])]
    cmd += ["-i", str(path)]
    vf = [f"fps={fps}"]
    if scale:
        vf.append(f"scale={scale}:-2")
    cmd += ["-vf", ",".join(vf), "-q:v", "2", str(out_dir / "f_%05d.jpg")]
    subprocess.run(cmd, check=True)
    n = len(list(out_dir.glob("f_*.jpg")))
    print(f"  decoded {n} frames @ {fps} fps")
    return n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("vids", nargs="*", help="video ids (stem of data/videos/<vid>.mp4)")
    ap.add_argument("--fps", type=float, default=FPS_ANALYSIS)
    ap.add_argument("--window", nargs=2, type=float, default=None,
                    metavar=("T0", "T1"), help="analyse only these seconds")
    ap.add_argument("--scale", type=int, default=None,
                    help="decode width in px (height auto); default native")
    args = ap.parse_args()

    paths = ([VIDEO_DIR / f"{v}.mp4" for v in args.vids] if args.vids
             else sorted(VIDEO_DIR.glob("*.mp4")))
    missing = [p for p in paths if not p.exists()]
    if missing:
        raise SystemExit(f"missing: {[p.name for p in missing]}")
    if not paths:
        raise SystemExit(f"no videos in {VIDEO_DIR} — see pipeline/sources/soccernet.py")

    reg = load_registry()
    by_id = {v["vid"]: v for v in reg["videos"]}

    skipped = []
    for p in paths:
        vid = p.stem
        print(f"[{vid}]")
        try:
            meta = probe(p)
        except subprocess.CalledProcessError:
            # A file still being written, or truncated by an interrupted
            # download, must not sink the whole batch — that is the normal
            # state of an archive you are ingesting while it grows.
            print(f"  UNREADABLE (partial or corrupt) — skipped")
            skipped.append(vid)
            continue
        wd = work_dir(vid)
        n = decode_frames(p, wd / "frames", args.fps, args.window, args.scale)
        # analysis frame size can differ from source when --scale is used
        first = next(iter(sorted((wd / "frames").glob("f_*.jpg"))), None)
        if first is not None:
            import cv2
            h, w = cv2.imread(str(first)).shape[:2]
        else:
            w, h = meta["width"], meta["height"]
        entry = {
            "vid": vid,
            "path": str(p.relative_to(p.parents[2])),
            "source": meta,
            "analysis": {
                "fps": args.fps,
                "frames": n,
                "width": w,
                "height": h,
                "window": list(args.window) if args.window else None,
            },
            "truth": (str((TRUTH_DIR / f"{vid}.json").relative_to(p.parents[2]))
                      if (TRUTH_DIR / f"{vid}.json").exists() else None),
        }
        by_id[vid] = entry
        print(f"  {meta['width']}x{meta['height']} @ {meta['fps']} fps, "
              f"{meta['duration']:.1f}s -> {n} analysis frames "
              f"({w}x{h}){'  [ground truth]' if entry['truth'] else ''}")

    reg["videos"] = sorted(by_id.values(), key=lambda v: v["vid"])
    save_registry(reg)
    print(f"\nregistry: {len(reg['videos'])} videos")
    if skipped:
        print(f"skipped {len(skipped)} unreadable: {', '.join(skipped)}")


if __name__ == "__main__":
    main()
