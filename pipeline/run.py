#!/usr/bin/env python
"""Run the pipeline, in order, over every registered video.

    python pipeline/run.py                      # everything, every video
    python pipeline/run.py SNGS-021             # one video
    python pipeline/run.py --from 04 --to 07    # a slice of the stages
    python pipeline/run.py --only 05 06 --redo
    python pipeline/run.py --tier segment       # SAM 3 instead of the detector
    python pipeline/run.py --list               # the stage table, then stop
    python pipeline/run.py --dry-run            # say what would run, run nothing

Stages come in two scopes. A `video` stage runs once per video and a failure on
one video does not stop the others — it only stops THAT video, because every
later stage would fail on the artifact it did not produce. A `book` stage runs
once over everything; when one fails, the book stages after it are skipped
rather than run on stale inputs.

A stage is skipped when every artifact it writes already exists and is newer
than everything it reads. `--redo` forces the ones that can be forced (not every
stage takes the flag; the ones that do not are cheap or idempotent and simply
run again).

The default detection tier is `detect` (RetinaNet + tracker, ~260 ms/frame).
`--tier segment` swaps in SAM 3, which produces true per-pixel masks at
~18 s/frame — worth it for a showcase clip, unusable over an archive.

Exit status is 0 only if nothing failed. The failures are listed at the end,
one line each, with the command that reproduces them.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from config import (REGISTRY, STORE, TRUTH_DIR, VIDEO_DIR, WEB_DATA, WORK,
                    load_registry)

PY = sys.executable
ROOT = HERE.parent


# ---------------------------------------------------------------------------
# the stage table
#
# outputs/inputs are what freshness is decided on. `redo` says whether the
# script accepts --redo: passing it to one that does not is an argparse error
# that kills the stage, which is exactly the sort of thing this file exists to
# get right.

def _vid_paths(vid: str, *names: str) -> list[Path]:
    return [WORK / vid / n for n in names]


def _globbed(vid: str, pattern: str) -> list[Path]:
    return sorted((WORK / vid).glob(pattern))


class Stage:
    def __init__(self, key, script, scope, note, redo=True, takes_vids=True,
                 outputs=None, inputs=None, product=None, optional=None):
        self.key = key
        self.script = script
        self.scope = scope           # "video" | "book"
        self.note = note
        self.redo = redo
        self.takes_vids = takes_vids
        self._outputs = outputs or (lambda vid: [])
        self._inputs = inputs or (lambda vid: [])
        self._product = product or (lambda vid: "")
        self._optional = optional    # (vid) -> reason string, or None

    def script_path(self, tier: str) -> Path:
        if self.key == "02":
            return HERE / ("stage02_detect.py" if tier == "detect"
                           else "stage02_segment.py")
        return HERE / self.script

    def outputs(self, vids):
        out = []
        for v in vids:
            out += list(self._outputs(v))
        return out

    def inputs(self, vids):
        out = []
        for v in vids:
            out += list(self._inputs(v))
        return out

    def product(self, vids) -> str:
        # a book stage writes one artifact however many videos fed it, so ask
        # it once; a per-video stage is only ever called with its own video.
        try:
            if self.scope == "book":
                return self._product(vids[0] if vids else "")
            parts = [p for p in (self._product(v) for v in vids) if p]
        except Exception:
            return ""
        return ", ".join(parts[:3])


# -- cheap "what did it produce" readers ------------------------------------
# Every one of these runs on a possibly-missing, possibly-corrupt file, so all
# of them are wrapped by the caller and may return "".

def _json(p: Path):
    return json.loads(p.read_text())


def _p_frames(vid):
    n = len(_globbed(vid, "frames/f_*.jpg"))
    return f"{n} frames" if n else ""


def _p_calib(vid):
    c = _json(WORK / vid / "calib.json")
    rms = c.get("rms_m")
    return (f"{c.get('method')} H={'null' if c.get('H') is None else 'fitted'}"
            f" rms={'n/a' if rms is None else f'{rms:.2f}m'}")


def _p_calib_truth(vid):
    c = _json(WORK / vid / "calib.json")
    v = c.get("validation") or {}
    if not c.get("H_frames"):
        return "no per-frame fit"
    return (f"{v.get('frames_fitted')} frames fitted, held-out "
            f"{v.get('median_m')}m")


def _p_masks(vid):
    n = len(_globbed(vid, "masks/frame_*.npz"))
    t = _json(WORK / vid / "masks" / "tracks.json")
    k = len(t.get("tracks", {}))
    return f"{n} frames, {k} masklets"


def _p_ball(vid):
    b = _json(WORK / vid / "masks" / "ball.json")
    return (f"{b.get('source')} ({b.get('estimator_quality')}), coverage "
            f"{b.get('coverage')}")


def _p_poses(vid):
    import numpy as np
    with np.load(WORK / vid / "poses.npz") as z:
        return f"{z['frame_idx'].shape[0]} pose rows"


def _p_tracks(vid):
    import numpy as np
    with np.load(WORK / vid / "tracks.npz") as z:
        k = int(z["track_ids"].shape[0]) if "track_ids" in z.files else 0
        n_ball = int((z["kind"] == 1).sum()) if "kind" in z.files else 0
        return (f"{k} tracks, {z['track'].shape[0]} rows"
                + (f", {n_ball} ball rows" if n_ball else ""))


def _p_identity(vid):
    d = _json(WORK / vid / "identity.json")
    recs = d.get("tracks", [])
    players = [r for r in recs if r.get("kind") == "player"]
    named = sum(1 for r in players if r.get("jersey") is not None)
    teams = d.get("teams") or {}
    n_t = sum(1 for s in ("left", "right") if (teams.get(s) or {}).get("kit"))
    return f"{len(players)} players, {n_t} kits, {named} numbers"


def _p_ballistics(vid):
    d = _json(WORK / vid / "ballistics.json")
    fl = d.get("flights", [])
    by = (d.get("population") or {}).get("by_technique") or {}
    cam = (d.get("camera") or {}).get("heldout_height_error_m")
    return (f"{len(fl)} flights ({by.get('ground', 0)}/{by.get('driven', 0)}/"
            f"{by.get('lofted', 0)} ground/driven/lofted), height ±{cam} m")


def _p_observe(vid):
    d = _json(WORK / vid / "observations.json")
    tr = d.get("tracks", [])
    got = sum(1 for t in tr for v in (t.get("metrics") or {}).values()
              if v is not None)
    return f"{len(tr)} tracks, {got} metric values"


def _p_players(_vid=None):
    d = _json(STORE / "players.json")
    return f"{len(d.get('players', []))} players"


def _p_valuation(_vid=None):
    d = _json(STORE / "valuation.json")
    pf = d.get("portfolio") or {}
    return f"{len(d.get('players', []))} priced, book €{pf.get('value_eur', 0)/1e6:.1f}m"


def _p_validation(_vid=None):
    d = _json(STORE / "validation.json")
    return f"{len(d.get('videos', []))} annotated videos scored"


def _truth_path(vid) -> Path:
    return TRUTH_DIR / f"{vid}.json"


def _calib_has_frames(vid) -> bool:
    p = WORK / vid / "calib.json"
    try:
        return bool(_json(p).get("H_frames"))
    except Exception:
        return False


STAGES: list[Stage] = [
    Stage("00", "stage00_ingest.py", "book", "register videos, decode frames",
          redo=False,
          outputs=lambda v: [REGISTRY] + _globbed(v, "frames/f_*.jpg")[:1],
          inputs=lambda v: [VIDEO_DIR / f"{v}.mp4"],
          product=_p_frames),
    Stage("01", "stage01_calibrate.py", "video",
          "pitch homography from truth or lines, plus pan",
          outputs=lambda v: _vid_paths(v, "calib.json"),
          inputs=lambda v: (_globbed(v, "frames/f_*.jpg")[-1:]
                            + [_truth_path(v)]),
          product=_p_calib),
    Stage("01b", "stage01b_calibrate_truth.py", "video",
          "per-frame homography from annotations, where they exist",
          redo=False,
          outputs=lambda v: _vid_paths(v, "calib.json"),
          inputs=lambda v: [_truth_path(v)],
          product=_p_calib_truth,
          # its output IS its input (it rewrites calib.json in place), so
          # freshness is "has this already been applied", not an mtime race.
          optional=lambda v: (None if _truth_path(v).exists()
                              else "no annotations for this video")),
    Stage("02", None, "video", "detect or segment — see --tier",
          outputs=lambda v: (_vid_paths(v, "masks/tracks.json")
                             + _globbed(v, "masks/frame_*.npz")[:1]),
          inputs=lambda v: _globbed(v, "frames/f_*.jpg")[-1:],
          product=_p_masks),
    Stage("02b", "stage02b_ball.py", "video", "the ball",
          outputs=lambda v: _vid_paths(v, "masks/ball.json"),
          inputs=lambda v: _vid_paths(v, "masks/tracks.json"),
          product=_p_ball),
    Stage("03", "stage03_pose.py", "video", "RTMPose halpe26 skeletons",
          outputs=lambda v: _vid_paths(v, "poses.npz"),
          inputs=lambda v: _globbed(v, "masks/frame_*.npz")[-1:],
          product=_p_poses),
    Stage("04", "stage04_track.py", "video", "pitch-space tracks + kinematics",
          outputs=lambda v: _vid_paths(v, "tracks.npz", "tracks_summary.json"),
          inputs=lambda v: (_globbed(v, "masks/frame_*.npz")[-1:]
                            + _vid_paths(v, "calib.json")),
          product=_p_tracks),
    Stage("05", "stage05_identity.py", "video",
          "team, role, jersey, appearance embedding",
          outputs=lambda v: _vid_paths(v, "identity.json"),
          inputs=lambda v: _vid_paths(v, "tracks.npz", "poses.npz",
                                      "masks/tracks.json"),
          product=_p_identity),
    Stage("06", "stage06_observe.py", "video", "every metric, per track",
          outputs=lambda v: _vid_paths(v, "observations.json", "biomech.npz"),
          inputs=lambda v: _vid_paths(v, "tracks.npz", "identity.json",
                                      "poses.npz", "calib.json"),
          product=_p_observe),
    Stage("06b", "stage06b_ballistics.py", "video",
          "lift the camera, fit every ball flight in 3D",
          outputs=lambda v: _vid_paths(v, "ballistics.json"),
          inputs=lambda v: _vid_paths(v, "calib.json", "poses.npz",
                                      "tracks.npz", "identity.json"),
          product=_p_ballistics,
          optional=lambda v: (None if _truth_path(v).exists()
                              else "no annotations, and the ball estimator is "
                                   "not accurate enough to fit a trajectory to")),
    Stage("07", "stage07_profiles.py", "book", "cross-video player profiles",
          outputs=lambda v: [STORE / "players.json", WEB_DATA / "players.json",
                             WEB_DATA / "videos.json"],
          inputs=lambda v: _vid_paths(v, "identity.json", "observations.json",
                                      "calib.json", "tracks.npz")
                           + [REGISTRY, HERE / "schema.py",
                              HERE / "stage07_profiles.py"],
          product=_p_players),
    Stage("08", "stage08_valuation.py", "book", "the asset model",
          redo=False, takes_vids=False,
          outputs=lambda v: [STORE / "valuation.json",
                             WEB_DATA / "valuation.json"],
          inputs=lambda v: [STORE / "players.json"],
          product=_p_valuation),
    Stage("09", "stage09_validate.py", "book", "score everything against truth",
          redo=False,
          outputs=lambda v: [STORE / "validation.json",
                             WEB_DATA / "validation.json"],
          inputs=lambda v: _vid_paths(v, "calib.json", "identity.json",
                                      "masks/ball.json")
                           + [STORE / "players.json"],
          product=_p_validation),
]
BY_KEY = {s.key: s for s in STAGES}
ORDER = [s.key for s in STAGES]
DEFAULT_END = "08"          # 09 is the report card; ask for it explicitly


# ---------------------------------------------------------------------------
# freshness


def newest(paths) -> float:
    t = 0.0
    for p in paths:
        try:
            if p and p.exists():
                t = max(t, p.stat().st_mtime)
        except OSError:
            continue
    return t


def is_current(stage: Stage, vids: list[str]) -> bool:
    """True when every artifact exists and is newer than everything it reads."""
    outs = stage.outputs(vids)
    if not outs or any(not p.exists() for p in outs):
        return False
    if stage.key == "01b":
        # stage01b rewrites calib.json in place, so an mtime comparison against
        # itself is meaningless. It is done when the per-frame fit is in there
        # and no annotation is newer than it.
        cp = WORK / vids[0] / "calib.json"
        return (_calib_has_frames(vids[0])
                and cp.stat().st_mtime >= newest([_truth_path(vids[0])]))
    ins = stage.inputs(vids)
    if not ins:
        return False        # nothing to compare against: rerun and let it skip
    return min(p.stat().st_mtime for p in outs) >= newest(ins)


# ---------------------------------------------------------------------------
# running


def build_cmd(stage: Stage, vids: list[str], args) -> list[str]:
    cmd = [PY, str(stage.script_path(args.tier))]
    if stage.takes_vids:
        cmd += list(vids)
    if args.redo and stage.redo:
        cmd.append("--redo")
    if stage.key == "02" and args.tier == "detect" and args.det_score is not None:
        cmd += ["--score", str(args.det_score)]
    if stage.key == "03":
        cmd += ["--model", args.pose_model]
        if args.pose_device:
            cmd += ["--device", args.pose_device]
    if stage.key == "07" and args.link_max is not None:
        cmd += ["--link-max", str(args.link_max)]
    return cmd


def show(cmd: list[str]) -> str:
    """The command as a human would retype it, from the repo root."""
    return " ".join(["pipeline/" + Path(cmd[1]).name, *cmd[2:]])


def run_cmd(cmd: list[str]) -> tuple[int, float]:
    t0 = time.time()
    print(f"\n$ {show(cmd)}", flush=True)
    try:
        rc = subprocess.run(cmd, cwd=ROOT).returncode
    except KeyboardInterrupt:
        raise
    except Exception as exc:
        print(f"  could not launch: {type(exc).__name__}: {exc}", flush=True)
        rc = 127
    return rc, time.time() - t0


class Result:
    __slots__ = ("key", "vid", "state", "secs", "produced", "detail")

    def __init__(self, key, vid, state, secs=0.0, produced="", detail=""):
        self.key = key
        self.vid = vid
        self.state = state          # ok | skip | FAIL | blocked
        self.secs = secs
        self.produced = produced
        self.detail = detail


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__.split("\n")[0],
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="stages: " + "  ".join(f"{s.key}={s.note}" for s in STAGES))
    ap.add_argument("vids", nargs="*",
                    help="video ids; default every registered video")
    ap.add_argument("--from", dest="start", default=ORDER[0], choices=ORDER,
                    metavar="STAGE", help="first stage to run (default 00)")
    ap.add_argument("--to", dest="end", default=DEFAULT_END, choices=ORDER,
                    metavar="STAGE", help=f"last stage to run (default {DEFAULT_END})")
    ap.add_argument("--only", nargs="+", choices=ORDER, metavar="STAGE",
                    help="run exactly these stages, in pipeline order")
    ap.add_argument("--tier", default="detect", choices=["detect", "segment"],
                    help="stage 02 backend (default detect)")
    ap.add_argument("--redo", action="store_true",
                    help="recompute instead of reusing current artifacts")
    ap.add_argument("--pose-model", default="m", choices=["m", "l", "x"],
                    help="RTMPose size for stage 03 (default m)")
    ap.add_argument("--pose-device", default=None,
                    help="stage 03 device: cpu | coreml | cuda[:N] | rocm")
    ap.add_argument("--det-score", type=float, default=None,
                    help="stage 02 detector score threshold (detect tier)")
    ap.add_argument("--link-max", type=float, default=None,
                    help="stage 07 agglomeration cut distance")
    ap.add_argument("--dry-run", action="store_true",
                    help="print the plan and what is already current; run nothing")
    ap.add_argument("--list", action="store_true",
                    help="print the stage table and exit")
    args = ap.parse_args()

    if args.list:
        print(f"{'key':5s} {'scope':6s} {'script':30s} {'redo':5s} note")
        for s in STAGES:
            name = s.script or "stage02_detect.py | stage02_segment.py"
            print(f"{s.key:5s} {s.scope:6s} {name:30s} "
                  f"{'yes' if s.redo else '-':5s} {s.note}")
        print(f"\ndefault range: {ORDER[0]}..{DEFAULT_END}  "
              f"(--to 09 adds the validation report)")
        return 0

    if args.only:
        keys = [k for k in ORDER if k in set(args.only)]
    else:
        i, j = ORDER.index(args.start), ORDER.index(args.end)
        if i > j:
            raise SystemExit(f"--from {args.start} is after --to {args.end}")
        keys = ORDER[i:j + 1]

    known = [v["vid"] for v in load_registry()["videos"]]
    unknown = [v for v in (args.vids or []) if v not in known]
    if unknown and "00" not in keys:
        raise SystemExit(f"not registered: {unknown} — run stage 00 first")
    vids = args.vids or known
    if not vids and "00" not in keys:
        raise SystemExit("no videos registered — run `python pipeline/run.py "
                         "--only 00` first")

    print(f"[run] stages {keys[0]}..{keys[-1]} ({len(keys)}) over "
          f"{len(vids) or 'all'} video(s), tier={args.tier}"
          f"{', redo' if args.redo else ''}")

    results: list[Result] = []
    failures: list[tuple[str, str, str]] = []     # (stage, vid, command)
    dead: set[str] = set()          # videos whose chain has already broken
    book_dead = False               # a book stage failed; later ones are stale
    t_wall = time.time()

    for key in keys:
        stage = BY_KEY[key]

        if stage.scope == "book":
            if book_dead:
                results.append(Result(key, "—", "blocked",
                                      detail="an earlier book stage failed"))
                continue
            live = [v for v in vids if v not in dead]
            if not live and key != "00":
                results.append(Result(key, "—", "blocked",
                                      detail="every video failed upstream"))
                book_dead = True
                continue
            target = live or vids
            if not args.redo and target and is_current(stage, target):
                results.append(Result(key, "—", "skip",
                                      produced=stage.product(target),
                                      detail="outputs current"))
                continue
            # stage08 takes no video arguments; stage07/09 take them only when
            # the user asked for a subset (naming a subset to stage07 restricts
            # the whole book, which is not what "run these videos" should mean
            # by accident — but it is what the user asked for).
            pass_vids = target if (stage.takes_vids and args.vids) else []
            if key == "00":
                pass_vids = list(args.vids)
            cmd = build_cmd(stage, pass_vids, args)
            if args.dry_run:
                results.append(Result(key, "—", "plan", detail=show(cmd)))
                continue
            rc, dt = run_cmd(cmd)
            if rc == 0:
                results.append(Result(key, "—", "ok", dt,
                                      stage.product(target)))
            else:
                results.append(Result(key, "—", "FAIL", dt,
                                      detail=f"exit {rc}"))
                failures.append((key, "—", show(cmd)))
                if key in ("00", "07"):
                    book_dead = True
            if key == "00" and not args.vids:
                vids = [v["vid"] for v in load_registry()["videos"]]
            continue

        # -- per-video stage ------------------------------------------------
        for vid in vids:
            if vid in dead:
                results.append(Result(key, vid, "blocked",
                                      detail="an earlier stage failed on this video"))
                continue
            skip_why = stage._optional(vid) if stage._optional else None
            if skip_why:
                results.append(Result(key, vid, "skip", detail=skip_why))
                continue
            if not args.redo and is_current(stage, [vid]):
                results.append(Result(key, vid, "skip",
                                      produced=stage.product([vid]),
                                      detail="outputs current"))
                continue
            cmd = build_cmd(stage, [vid], args)
            if args.dry_run:
                results.append(Result(key, vid, "plan", detail=show(cmd)))
                continue
            rc, dt = run_cmd(cmd)
            if rc == 0 and all(p.exists() for p in stage.outputs([vid])):
                results.append(Result(key, vid, "ok", dt, stage.product([vid])))
            elif rc == 0:
                # exit 0 without the artifact is a failure however cheerful the
                # log was; everything downstream would die on the missing file.
                missing = [p.name for p in stage.outputs([vid]) if not p.exists()]
                results.append(Result(key, vid, "FAIL", dt,
                                      detail=f"exit 0 but no {', '.join(missing)}"))
                failures.append((key, vid, show(cmd)))
                dead.add(vid)
            else:
                results.append(Result(key, vid, "FAIL", dt, detail=f"exit {rc}"))
                failures.append((key, vid, show(cmd)))
                dead.add(vid)

    # -- summary ------------------------------------------------------------
    print("\n" + "=" * 96)
    print(f"{'stage':6s} {'video':13s} {'result':8s} {'secs':>8s}  produced")
    print("-" * 96)
    total = 0.0
    for r in results:
        total += r.secs
        note = r.produced or r.detail
        print(f"{r.key:6s} {r.vid:13s} {r.state:8s} {r.secs:8.1f}  {note[:56]}")
    print("-" * 96)
    print(f"{'':6s} {'':13s} {'total':8s} {total:8.1f}  "
          f"wall {time.time() - t_wall:.1f}s")

    n_ok = sum(1 for r in results if r.state == "ok")
    n_skip = sum(1 for r in results if r.state == "skip")
    n_block = sum(1 for r in results if r.state == "blocked")
    print(f"\n{n_ok} ran, {n_skip} already current, {n_block} blocked, "
          f"{len(failures)} failed")

    if failures:
        print(f"\n{len(failures)} failure(s):")
        for key, vid, cmd in failures:
            print(f"  stage {key} on {vid}\n      reproduce: {PY} {cmd}")
        if dead:
            print(f"  videos abandoned mid-pipeline: {', '.join(sorted(dead))}")
        return 1
    if args.dry_run:
        print("\ndry run — nothing was executed. Freshness is judged against the "
              "artifacts on disk right now, so a stage shown as current may go "
              "stale once an earlier `plan` line actually rewrites its input.")
        return 0
    print("\nall stages ok")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
        sys.exit(130)
