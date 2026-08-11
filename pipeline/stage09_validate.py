#!/usr/bin/env python
"""Stage 09 — score the pipeline against ground truth, and publish the score.

A product that prices people on computer vision should be loudest about the
places its vision is weakest. This stage takes every video that shipped with
annotations, compares what we produced against what the annotator recorded, and
writes the result where the UI will show it next to the numbers themselves.

Nothing here feeds back into the estimates. Truth is only ever read after the
fact, which is what makes these numbers worth anything.

Scored:
  calibration   held-out metric error of the homography in use
  detection     recall of annotated players, and how much we hallucinate
  tracking      fragmentation — annotated players per one of our tracks
  team          agreement of our two-way kit split with the annotated teams
  jersey        share of annotated numbers we read, and read correctly
  ball          coverage and positional error of the ball channel
  identity      how well cross-video clustering recovers annotated players

    python pipeline/stage09_validate.py
    python pipeline/stage09_validate.py SNGS-021 --verbose
"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from config import STORE, TRUTH_DIR, WEB_DATA, load_registry, work_dir


def truth_by_frame(truth: dict, reg: dict) -> dict[int, list[dict]]:
    """analysis frame -> annotated objects, in ANALYSIS pixel coordinates."""
    sw, sh = reg["source"]["width"], reg["source"]["height"]
    aw, ah = reg["analysis"]["width"], reg["analysis"]["height"]
    sx, sy = aw / sw, ah / sh
    step = reg["source"]["fps"] / reg["analysis"]["fps"]
    # `analysis.window` shifts the decode start, so analysis frame i is source
    # frame (t0*src_fps + i*step), not i*step. Without the offset a windowed
    # ingest is scored against the wrong seconds of the match and every number
    # below is meaningless while looking perfectly well-formed.
    win = (reg.get("analysis") or {}).get("window")
    f0 = float(win[0]) * float(reg["source"]["fps"]) if win else 0.0
    n = reg["analysis"]["frames"]
    out: dict[int, list[dict]] = defaultdict(list)
    for o in truth["objects"]:
        for k, f in enumerate(o["frames"]):
            i = int(round((f - f0) / step))
            if not (0 <= i < n) or abs((f - f0) - i * step) > 0.51:
                continue
            out[i].append({
                "track": o["track"], "role": o["role"], "team": o["team"],
                "jersey": o["jersey"],
                "img": [o["img"][k][0] * sx, o["img"][k][1] * sy],
                "pitch": o["pitch"][k],
            })
    return out


def score_video(vid: str, reg_entry: dict, verbose: bool) -> dict | None:
    tp = TRUTH_DIR / f"{vid}.json"
    if not tp.exists():
        return None
    wd = work_dir(vid)
    truth = json.loads(tp.read_text())
    tbf = truth_by_frame(truth, reg_entry)
    out: dict = {"vid": vid}

    # -- calibration --------------------------------------------------------
    cp = wd / "calib.json"
    if cp.exists():
        cal = json.loads(cp.read_text())
        out["calibration"] = {
            "method": cal.get("method"),
            "held_out_median_m": (cal.get("validation") or {}).get("median_m"),
            "held_out_p90_m": (cal.get("validation") or {}).get("p90_m"),
            "reported_rms_m": cal.get("rms_m"),
            "frames_uncalibrated": (cal.get("validation") or {})
                .get("frames_uncalibrated"),
        }

    # -- detection + tracking ----------------------------------------------
    npzs = sorted((wd / "masks").glob("frame_*.npz"))
    if npzs:
        MATCH_PX = 45.0
        hit = miss = extra = 0
        pairs: dict[tuple[int, int], int] = Counter()
        for p in npzs:
            # the analysis frame index is in the FILENAME, not the position in
            # the listing: a --limit run, or any frame stage02 could not write,
            # shifts enumerate() off the truth by a growing number of frames.
            try:
                i = int(p.stem.split("_")[1])
            except (IndexError, ValueError):
                continue
            gts = [g for g in tbf.get(i, []) if g["role"] != "ball"]
            with np.load(p) as z:
                sel = z["cls"] == 0
                boxes, ids = z["boxes"][sel], z["ids"][sel]
            if len(boxes):
                ours = np.c_[(boxes[:, 0] + boxes[:, 2]) / 2, boxes[:, 3]]
            else:
                ours = np.zeros((0, 2))
            used = set()
            for g in gts:
                if len(ours) == 0:
                    miss += 1
                    continue
                d = np.hypot(ours[:, 0] - g["img"][0], ours[:, 1] - g["img"][1])
                k = int(np.argmin(d))
                if d[k] <= MATCH_PX and k not in used:
                    hit += 1
                    used.add(k)
                    pairs[(int(ids[k]), int(g["track"]))] += 1
                else:
                    miss += 1
            extra += max(0, len(ours) - len(used))
        n_gt = hit + miss
        out["detection"] = {
            "annotated_player_frames": n_gt,
            "recall": round(hit / n_gt, 3) if n_gt else None,
            "unmatched_detections": extra,
            "match_radius_px": MATCH_PX,
        }
        # fragmentation: how many of our tracks does one annotated player get cut into
        per_truth: dict[int, set] = defaultdict(set)
        for (ours_id, t_id), _n in pairs.items():
            per_truth[t_id].add(ours_id)
        if per_truth:
            frag = [len(v) for v in per_truth.values()]
            out["tracking"] = {
                "annotated_players_seen": len(per_truth),
                "our_tracks_per_player_median": float(np.median(frag)),
                "our_tracks_per_player_p90": float(np.percentile(frag, 90)),
            }

        # -- team + jersey, from identity.json ------------------------------
        ip = wd / "identity.json"
        if ip.exists() and pairs:
            ident = {t["track"]: t for t in json.loads(ip.read_text())["tracks"]}
            # our track -> the annotated track it overlaps most
            best: dict[int, int] = {}
            for (ours_id, t_id), n in sorted(pairs.items(), key=lambda kv: -kv[1]):
                best.setdefault(ours_id, t_id)
            tmeta = {o["track"]: o for o in truth["objects"]}
            # the kit split is unnamed; score it under whichever mapping is better
            agree = [0, 0]
            n_team = 0
            j_read = j_ok = j_total = 0
            for ours_id, t_id in best.items():
                mine = ident.get(ours_id)
                gt = tmeta.get(t_id)
                if not mine or not gt:
                    continue
                if gt.get("team") and mine.get("team"):
                    n_team += 1
                    same = (mine["team"] == gt["team"])
                    agree[0] += int(same)
                    agree[1] += int(not same)
                if gt.get("jersey"):
                    j_total += 1
                    if mine.get("jersey"):
                        j_read += 1
                        j_ok += int(int(mine["jersey"]) == int(gt["jersey"]))
            if n_team:
                out["team"] = {
                    "n": n_team,
                    "accuracy": round(max(agree) / n_team, 3),
                    "note": "the kit clusters are unlabelled; scored under the "
                            "better of the two possible namings",
                }
            if j_total:
                out["jersey"] = {
                    "annotated": j_total, "read": j_read,
                    "read_rate": round(j_read / j_total, 3),
                    "accuracy_when_read": (round(j_ok / j_read, 3) if j_read else None),
                }

    # -- ball ---------------------------------------------------------------
    bp = wd / "masks" / "ball.json"
    if bp.exists():
        b = json.loads(bp.read_text())
        out["ball"] = {
            "source": b.get("source"),
            "estimator_quality": b.get("estimator_quality"),
            "coverage": b.get("coverage"),
            "estimator_validation": b.get("validation"),
        }

    if verbose:
        print(json.dumps(out, indent=1))
    return out


def score_identity(book: dict) -> dict | None:
    """How well did cross-video clustering recover annotated players?

    Homogeneity: does a cluster contain one annotated person or several?
    Completeness: is one annotated person split across several clusters?
    """
    rows = []
    for p in book.get("players", []):
        for o in p.get("observations", []):
            t = o.get("truth_player") or o.get("truth_track")
            if t is not None:
                rows.append((p["id"], f"{o['vid']}::{t}"))
    if not rows:
        return None
    by_cluster: dict[str, Counter] = defaultdict(Counter)
    by_truth: dict[str, Counter] = defaultdict(Counter)
    for c, t in rows:
        by_cluster[c][t] += 1
        by_truth[t][c] += 1
    pure = sum(max(v.values()) for v in by_cluster.values()) / len(rows)
    whole = sum(max(v.values()) for v in by_truth.values()) / len(rows)
    return {
        "observations_scored": len(rows),
        "clusters": len(by_cluster),
        "annotated_identities": len(by_truth),
        "homogeneity": round(pure, 3),
        "completeness": round(whole, 3),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("vids", nargs="*")
    ap.add_argument("--verbose", action="store_true")
    args = ap.parse_args()

    reg = load_registry()
    entries = {v["vid"]: v for v in reg["videos"]}
    vids = args.vids or sorted(entries)

    per_video = []
    for vid in vids:
        try:
            r = score_video(vid, entries[vid], args.verbose)
            if r:
                per_video.append(r)
        except Exception as e:
            print(f"[validate] {vid} FAILED: {type(e).__name__}: {e}")

    ident = None
    pp = STORE / "players.json"
    if pp.exists():
        try:
            ident = score_identity(json.loads(pp.read_text()))
        except Exception as e:
            print(f"[validate] identity scoring failed: {type(e).__name__}: {e}")

    out = {
        "videos": per_video,
        "identity": ident,
        "note": "Ground truth is read only after the fact and never feeds the "
                "estimates. Videos without annotations cannot be scored, and "
                "their metrics carry the confidence penalty instead.",
    }
    STORE.mkdir(parents=True, exist_ok=True)
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    (STORE / "validation.json").write_text(json.dumps(out, indent=1))
    (WEB_DATA / "validation.json").write_text(json.dumps(out))

    print(f"[validate] {len(per_video)} annotated videos scored")
    for r in per_video:
        c = r.get("calibration") or {}
        d = r.get("detection") or {}
        t = r.get("team") or {}
        j = r.get("jersey") or {}
        print(f"  {r['vid']}: calib {c.get('method')} "
              f"{c.get('held_out_median_m')} m | detection recall "
              f"{d.get('recall')} | team {t.get('accuracy')} | jersey read "
              f"{j.get('read_rate')} acc {j.get('accuracy_when_read')}")
    if ident:
        print(f"  identity: homogeneity {ident['homogeneity']} "
              f"completeness {ident['completeness']} over "
              f"{ident['observations_scored']} observations")
    return 0


if __name__ == "__main__":
    sys.exit(main())
