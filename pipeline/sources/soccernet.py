#!/usr/bin/env python
"""SoccerNet Game-State-Reconstruction sequences, streamed out of the archive.

SN-GSR-2025 ships one ~9-11 GB zip per split. Each holds ~58 sequences of 750
frames (1080p, 25 fps -> 30 s of real broadcast soccer) plus a per-sequence
`Labels-GameState.json` with ground truth we can hold the pipeline against:
track_id, player_id, team, jersey, role, bbox_image AND bbox_pitch in meters.

We never download a zip. `HttpRangeFile` makes the remote object seekable, so
`zipfile` reads the central directory off the tail and then pulls only the
members we ask for. A 197 MB sequence costs 197 MB of traffic out of an 11 GB
archive.

    python pipeline/sources/soccernet.py list  --split valid
    python pipeline/sources/soccernet.py pull  SNGS-033 SNGS-052 --split valid
    python pipeline/sources/soccernet.py pull  --split valid --n 3

`pull` writes:
    data/videos/<seq>.mp4        h.264, 25 fps, the match video the product ingests
    data/truth/<seq>.json        compacted ground truth (see TRUTH SCHEMA below)

TRUTH SCHEMA (data/truth/<seq>.json)
    seq        str
    n_frames   int
    fps        float
    size       [w, h]            native image size in px
    pitch      [length, width]   meters, the model the annotations use
    objects    list of per-track records:
        track  int
        player int | null        annotator's persistent player id
        team   "left"|"right"|null
        role   "player"|"goalkeeper"|"referee"|"ball"|"other"
        jersey int | null
        frames [int, ...]        0-based frame indices where this track is seen
        img    [[cx, ybottom], ...]   bbox bottom-center, native px
        pitch  [[x, y], ...]     meters, origin at a corner, x 0..105 / y 0..68
"""
from __future__ import annotations

import argparse
import io
import json
import os
import subprocess
import sys
import zipfile
from collections import OrderedDict
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
VIDEO_DIR = DATA / "videos"
TRUTH_DIR = DATA / "truth"

REPO = "SoccerNet/SN-GSR-2025"
BASE = f"https://huggingface.co/datasets/{REPO}/resolve/main"
SPLITS = ("train", "valid", "test", "challenge")

# The GSR annotations use a 105 x 68 m pitch model with a centre origin.
PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0

BLOCK = 1 << 20          # 1 MiB range reads
CACHE_BLOCKS = 64        # 64 MiB of hot blocks, enough for the central directory


class HttpRangeFile(io.RawIOBase):
    """A seekable read-only file over an HTTP object that honours Range.

    Reads are served from a block cache so that zipfile's many small header
    reads collapse into a handful of requests.
    """

    def __init__(self, url: str, session: requests.Session | None = None):
        self.url = url
        self.pos = 0
        self.s = session or requests.Session()
        self.blocks: OrderedDict[int, bytes] = OrderedDict()
        self.bytes_fetched = 0
        r = self.s.head(url, allow_redirects=True, timeout=60)
        r.raise_for_status()
        if r.headers.get("Accept-Ranges") != "bytes":
            raise RuntimeError(f"{url} does not advertise byte ranges")
        self.size = int(r.headers["Content-Length"])

    # -- io plumbing ----------------------------------------------------
    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=io.SEEK_SET):
        if whence == io.SEEK_SET:
            self.pos = off
        elif whence == io.SEEK_CUR:
            self.pos += off
        else:
            self.pos = self.size + off
        self.pos = max(0, min(self.pos, self.size))
        return self.pos

    def readinto(self, buf):
        data = self.read(len(buf))
        buf[: len(data)] = data
        return len(data)

    # -- the actual fetching --------------------------------------------
    def _block(self, idx: int) -> bytes:
        hit = self.blocks.get(idx)
        if hit is not None:
            self.blocks.move_to_end(idx)
            return hit
        a = idx * BLOCK
        b = min(a + BLOCK, self.size) - 1
        for attempt in range(6):
            try:
                r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"},
                               timeout=180)
                if r.status_code in (200, 206):
                    data = r.content
                    break
            except requests.RequestException:
                pass
            if attempt == 5:
                raise RuntimeError(f"range {a}-{b} failed after 6 tries")
        else:  # pragma: no cover - loop always breaks or raises
            raise RuntimeError("unreachable")
        self.bytes_fetched += len(data)
        self.blocks[idx] = data
        if len(self.blocks) > CACHE_BLOCKS:
            self.blocks.popitem(last=False)
        return data

    def read(self, n=-1):
        if n is None or n < 0:
            n = self.size - self.pos
        n = min(n, self.size - self.pos)
        if n <= 0:
            return b""
        out = bytearray()
        # Big sequential reads (a whole jpg, the label json) bypass the cache:
        # one request beats slicing them out of 1 MiB blocks.
        if n > 4 * BLOCK:
            a, b = self.pos, self.pos + n - 1
            r = self.s.get(self.url, headers={"Range": f"bytes={a}-{b}"}, timeout=300)
            r.raise_for_status()
            self.bytes_fetched += len(r.content)
            self.pos += len(r.content)
            return r.content
        while len(out) < n:
            idx, off = divmod(self.pos + len(out), BLOCK)
            chunk = self._block(idx)[off:]
            if not chunk:
                break
            out += chunk[: n - len(out)]
        self.pos += len(out)
        return bytes(out)


class GsrArchive:
    """The split zip, opened lazily over the network."""

    def __init__(self, split: str = "valid"):
        if split not in SPLITS:
            raise SystemExit(f"split must be one of {SPLITS}")
        self.split = split
        self.raw = HttpRangeFile(f"{BASE}/{split}.zip")
        self.zip = zipfile.ZipFile(io.BufferedReader(self.raw, BLOCK))
        self.names = self.zip.namelist()

    @property
    def sequences(self) -> list[str]:
        return sorted({n.split("/", 1)[0] for n in self.names if "/" in n})

    def frames_of(self, seq: str) -> list[str]:
        pre = f"{seq}/img1/"
        return sorted(n for n in self.names
                      if n.startswith(pre) and n.endswith(".jpg"))

    def labels_of(self, seq: str) -> dict:
        return json.loads(self.zip.read(f"{seq}/Labels-GameState.json"))


# ---------------------------------------------------------------------------
# ground truth compaction


def compact_labels(seq: str, raw: dict) -> dict:
    """Reduce a 19 MB COCO-ish GameState file to the per-track records we use."""
    images = raw.get("images", [])
    # image_id -> 0-based frame index, honouring file_name ordering
    order = {}
    for im in images:
        fid = str(im.get("image_id", im.get("id", "")))
        name = im.get("file_name", "")
        idx = int(Path(name).stem) - 1 if name else int(fid[-6:]) - 1
        order[fid] = max(0, idx)
    if images:
        w = int(images[0].get("width", 1920))
        h = int(images[0].get("height", 1080))
    else:
        w, h = 1920, 1080

    tracks: dict[int, dict] = {}
    for a in raw.get("annotations", []):
        if a.get("supercategory") != "object":
            continue
        at = a.get("attributes") or {}
        bi = a.get("bbox_image") or {}
        bp = a.get("bbox_pitch") or {}
        tid = a.get("track_id")
        if tid is None:
            continue
        fid = str(a.get("image_id", ""))
        fi = order.get(fid)
        if fi is None:
            continue
        rec = tracks.setdefault(int(tid), {
            "track": int(tid),
            "player": None,
            "team": None,
            "role": at.get("role") or "other",
            "jersey": None,
            "frames": [], "img": [], "pitch": [],
        })
        if rec["player"] is None and at.get("player_id"):
            try:
                rec["player"] = int(at["player_id"])
            except (TypeError, ValueError):
                pass
        if rec["team"] is None and at.get("team"):
            rec["team"] = at["team"]
        if rec["jersey"] is None and at.get("jersey"):
            try:
                rec["jersey"] = int(at["jersey"])
            except (TypeError, ValueError):
                pass
        rec["frames"].append(fi)
        rec["img"].append([
            round(float(bi.get("x_center", -1)), 1),
            round(float(bi.get("y", 0)) + float(bi.get("h", 0)), 1),
        ])
        px, py = bp.get("x_bottom_middle"), bp.get("y_bottom_middle")
        if px is None or py is None:
            rec["pitch"].append(None)
        else:
            # GSR pitch coords are centre-origin; move to corner-origin so the
            # whole product speaks one convention (x 0..105, y 0..68).
            rec["pitch"].append([round(float(px) + PITCH_LENGTH / 2, 2),
                                 round(float(py) + PITCH_WIDTH / 2, 2)])

    for rec in tracks.values():  # zip's member order is not frame order
        o = sorted(range(len(rec["frames"])), key=lambda k: rec["frames"][k])
        for key in ("frames", "img", "pitch"):
            rec[key] = [rec[key][k] for k in o]

    return {
        "seq": seq,
        "n_frames": len(images),
        "fps": 25.0,
        "size": [w, h],
        "pitch": [PITCH_LENGTH, PITCH_WIDTH],
        "objects": sorted(tracks.values(), key=lambda r: r["track"]),
    }


# ---------------------------------------------------------------------------
# pull


def pull_sequence(arc: GsrArchive, seq: str, fps: float = 25.0,
                  crf: int = 20) -> dict:
    VIDEO_DIR.mkdir(parents=True, exist_ok=True)
    TRUTH_DIR.mkdir(parents=True, exist_ok=True)
    out_mp4 = VIDEO_DIR / f"{seq}.mp4"
    out_json = TRUTH_DIR / f"{seq}.json"

    if not out_json.exists():
        print(f"[{seq}] labels …", flush=True)
        truth = compact_labels(seq, arc.labels_of(seq))
        out_json.write_text(json.dumps(truth))
        n_obj = len(truth["objects"])
        print(f"[{seq}] truth: {truth['n_frames']} frames, {n_obj} tracks "
              f"-> {out_json.name} ({out_json.stat().st_size/1e6:.1f} MB)")
    else:
        truth = json.loads(out_json.read_text())
        print(f"[{seq}] truth cached")

    if out_mp4.exists():
        print(f"[{seq}] video cached -> {out_mp4}")
        return truth

    names = arc.frames_of(seq)
    if not names:
        raise SystemExit(f"{seq}: no frames in archive")
    print(f"[{seq}] {len(names)} frames -> {out_mp4.name}", flush=True)

    # Pipe jpgs straight into ffmpeg; nothing but the mp4 lands on disk.
    proc = subprocess.Popen(
        ["ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
         "-f", "image2pipe", "-framerate", str(fps), "-i", "-",
         "-c:v", "libx264", "-preset", "medium", "-crf", str(crf),
         "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)],
        stdin=subprocess.PIPE,
    )
    mb0 = arc.raw.bytes_fetched / 1e6
    try:
        for k, name in enumerate(names):
            proc.stdin.write(arc.zip.read(name))
            if (k + 1) % 100 == 0:
                mb = arc.raw.bytes_fetched / 1e6 - mb0
                print(f"  {k+1}/{len(names)}  {mb:.0f} MB pulled", flush=True)
    finally:
        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        raise SystemExit(f"ffmpeg exited {rc}")
    mb = arc.raw.bytes_fetched / 1e6 - mb0
    print(f"[{seq}] done: {out_mp4.stat().st_size/1e6:.1f} MB video "
          f"from {mb:.0f} MB pulled")
    return truth


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("cmd", choices=["list", "pull"])
    ap.add_argument("seqs", nargs="*", help="sequence ids, e.g. SNGS-033")
    ap.add_argument("--split", default="valid", choices=SPLITS)
    ap.add_argument("--n", type=int, default=0,
                    help="pull the first N sequences when none are named")
    ap.add_argument("--fps", type=float, default=25.0)
    args = ap.parse_args()

    arc = GsrArchive(args.split)
    seqs = arc.sequences
    if args.cmd == "list":
        print(f"{args.split}: {len(seqs)} sequences")
        for s in seqs:
            print("  ", s, f"{len(arc.frames_of(s))} frames")
        print(f"(central directory cost {arc.raw.bytes_fetched/1e6:.1f} MB)")
        return

    want = args.seqs or seqs[: args.n or 1]
    unknown = [s for s in want if s not in seqs]
    if unknown:
        raise SystemExit(f"not in {args.split}: {unknown}")
    for s in want:
        pull_sequence(arc, s, fps=args.fps)
    print(f"\ntotal pulled: {arc.raw.bytes_fetched/1e6:.0f} MB")


if __name__ == "__main__":
    sys.exit(main())
