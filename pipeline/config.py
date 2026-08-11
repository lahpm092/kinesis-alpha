"""Shared configuration for the KINESIS ALPHA valuation pipeline.

KINESIS studied one clip. ALPHA is a product: many matches in, one durable
book of player assets out. Everything here is therefore keyed by a video id
(`vid`) rather than baked to a single piece of footage.

Layout
    data/videos/<vid>.mp4        ingested source footage
    data/truth/<vid>.json        optional ground truth (SoccerNet GSR)
    data/work/<vid>/             per-video artifacts
        frames/f_%05d.jpg        analysis frames at FPS_ANALYSIS
        masks/frame_%05d.npz     SAM3 masklets
        poses.npz                RTMPose halpe26 keypoints
        calib.json               homography + pitch orientation
        tracks.npz               pitch-space tracks, speeds
        identity.json            team / role / jersey per track
        biomech.npz              joint angles + angular velocities
        observations.json        per-track metric summary for this video
    store/players.json           cross-video player profiles
    store/valuation.json         the asset book
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
VIDEO_DIR = DATA / "videos"
TRUTH_DIR = DATA / "truth"
WORK = DATA / "work"
STORE = ROOT / "store"
WEB_PUBLIC = ROOT / "web" / "public"
WEB_DATA = WEB_PUBLIC / "data"
REGISTRY = DATA / "registry.json"

# SAM3 weights are shared with the KINESIS study repo rather than duplicated:
# a 3 GB checkpoint should live in exactly one place on disk.
MODEL_DIR = Path(
    json.loads((ROOT / "models.json").read_text())["sam3"]
) if (ROOT / "models.json").exists() else (
    ROOT.parent / "PerformanceLabVideo" / "models" / "sam3-hf"
)

# ---------------------------------------------------------------------------
# rates

FPS_ANALYSIS = 12.5     # segmentation + pose rate; broadcast is 25
FPS_KINEMATIC = 25.0    # tracks are resampled up to this for speed/accel

# ---------------------------------------------------------------------------
# pitch model — corner origin, x along the length, y across the width.
# x = 0 at the left goal line, y = 0 at the far touchline.

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
GOAL_WIDTH = 7.32
GOAL_HEIGHT = 2.44
GOAL_DEPTH = 2.0
PENALTY_AREA_LEN = 16.5
PENALTY_AREA_WID = 40.32
GOAL_AREA_LEN = 5.5
GOAL_AREA_WID = 18.32
CENTRE_CIRCLE_R = 9.15
PENALTY_SPOT = 11.0
CORNER_ARC_R = 1.0

# ---------------------------------------------------------------------------
# kinematic thresholds (conventions carried over from the KINESIS study, with
# the literature they came from)

SPRINT_MS = 7.0             # Reche-Soto 2023
HSR_MS = 5.5                # high-speed running
ACCEL_EVENT = 3.0           # |m/s^2|, Harper 2019
MAX_PLAUSIBLE_SPEED = 11.0  # tracking-glitch guard
MIN_TRACK_SECONDS = 2.0     # below this a track is noise, not a player
MIN_BOX_PX = 18.0           # RTMPose is unreliable on shorter boxes

# halpe26 keypoint layout (rtmlib order)
KP = {
    "nose": 0, "l_eye": 1, "r_eye": 2, "l_ear": 3, "r_ear": 4,
    "l_shoulder": 5, "r_shoulder": 6, "l_elbow": 7, "r_elbow": 8,
    "l_wrist": 9, "r_wrist": 10, "l_hip": 11, "r_hip": 12,
    "l_knee": 13, "r_knee": 14, "l_ankle": 15, "r_ankle": 16,
    "head": 17, "neck": 18, "hip": 19,
    "l_bigtoe": 20, "r_bigtoe": 21, "l_smalltoe": 22, "r_smalltoe": 23,
    "l_heel": 24, "r_heel": 25,
}

# Interior joint angles measured as the angle at B in the chain A-B-C.
JOINT_CHAINS = {
    "l_knee":     ("l_hip", "l_knee", "l_ankle"),
    "r_knee":     ("r_hip", "r_knee", "r_ankle"),
    "l_hip":      ("l_shoulder", "l_hip", "l_knee"),
    "r_hip":      ("r_shoulder", "r_hip", "r_knee"),
    "l_elbow":    ("l_shoulder", "l_elbow", "l_wrist"),
    "r_elbow":    ("r_shoulder", "r_elbow", "r_wrist"),
    "l_ankle":    ("l_knee", "l_ankle", "l_bigtoe"),
    "r_ankle":    ("r_knee", "r_ankle", "r_bigtoe"),
    "trunk":      ("neck", "hip", "l_knee"),
}

KP_CONF_MIN = 0.30          # below this a keypoint does not vote

# ---------------------------------------------------------------------------
# registry


def load_registry() -> dict:
    if REGISTRY.exists():
        return json.loads(REGISTRY.read_text())
    return {"videos": []}


def save_registry(reg: dict) -> None:
    REGISTRY.parent.mkdir(parents=True, exist_ok=True)
    REGISTRY.write_text(json.dumps(reg, indent=2))


def work_dir(vid: str) -> Path:
    d = WORK / vid
    d.mkdir(parents=True, exist_ok=True)
    return d


def video_ids() -> list[str]:
    return [v["vid"] for v in load_registry()["videos"]]


def video_entry(vid: str) -> dict:
    for v in load_registry()["videos"]:
        if v["vid"] == vid:
            return v
    raise KeyError(f"video {vid!r} is not registered — run stage00_ingest.py")
