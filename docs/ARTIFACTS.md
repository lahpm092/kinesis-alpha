# Artifact contracts

Every stage reads and writes files, never objects. That is what lets the
pipeline run over dozens of videos, resume after a crash, and be audited by
someone who does not trust us. This file is the contract; a stage that changes
a shape changes this file in the same commit.

Paths are relative to the repo root. `<vid>` is a video id — the stem of
`data/videos/<vid>.mp4`.

---

## `data/registry.json` — stage00

```jsonc
{
  "videos": [{
    "vid": "SNGS-021",
    "path": "data/videos/SNGS-021.mp4",
    "source":   { "width": 1920, "height": 1080, "fps": 25.0,
                  "duration": 30.0, "bytes": 47000000 },
    "analysis": { "fps": 12.5, "frames": 375, "width": 1920, "height": 1080,
                  "window": null },
    "truth": "data/truth/SNGS-021.json"     // or null
  }]
}
```

## `data/truth/<vid>.json` — optional ground truth (SoccerNet GSR)

See the docstring of `pipeline/sources/soccernet.py`. Present for the sample
footage; absent for a customer's own video. **No stage may require it.** Stages
use it in two ways only: to fit calibration when it is there, and to score our
own estimates against it in `stage09_validate.py`.

## `data/work/<vid>/frames/f_%05d.jpg` — stage00

Analysis frames at `analysis.fps`, 1-based numbering, JPEG q2.

## `data/work/<vid>/calib.json` — stage01

Image pixels (in *analysis frame* coordinates) to pitch meters.

```jsonc
{
  "vid": "SNGS-021",
  "method": "truth-correspondences" | "lines",
  "H": [[a,b,c],[d,e,f],[g,h,1]],   // px -> meters, row-major
  "H_inv": [[...]],                 // meters -> px
  "rms_m": 0.41,                    // reprojection RMS in meters
  "inliers": 812, "points": 940,
  "pitch": [105.0, 68.0],
  "frame_size": [1920, 1080],
  "attack": { "left": 1, "right": -1 },  // sign of each team's attacking x
  "pan": null | { "dx": [f0..fN], "dy": [f0..fN] }  // per-frame px, stage01b
}
```

Convention: pitch x runs 0..105 along the length, y runs 0..68 across the
width, origin at a corner. `attack.left = +1` means the team labelled `left`
attacks toward increasing x.

### `H_frames` — stage01b

When the footage carries annotations, `stage01b_calibrate_truth.py` replaces the
single homography with one per analysis frame and adds:

```jsonc
{
  "method": "truth-correspondences",
  "H_frames": [ [[3x3]] | null, … ],   // one per analysis frame
  "H_ref_frame": 187,                  // the frame `H` itself came from
  "pan": null,                         // per-frame H subsumes camera motion
  "validation": { "kind": "held-out", "median_m": 0.15, "p90_m": 0.31,
                  "frames_fitted": 375, "frames_carried": 0,
                  "frames_uncalibrated": 0,
                  "previous_single_H_median_m": 23.2 }
}
```

Consumers **must** prefer `H_frames[i]` when it is present and ignore `pan`. A
single homography plus a translation cannot describe a panning, zooming camera:
measured, the single-H model put players 23 m from where they were and the
per-frame fit puts them 0.15 m out.

## `data/work/<vid>/masks/frame_%05d.npz` — stage02

One file per analysis frame, 0-based index in the filename.

| key      | dtype/shape    | meaning                                  |
|----------|----------------|------------------------------------------|
| `ids`    | int64 `(N,)`   | stable SAM3 masklet ids                  |
| `boxes`  | float32 `(N,4)`| xyxy in analysis-frame px                |
| `scores` | float32 `(N,)` | detection confidence                     |
| `mrects` | int32 `(N,4)`  | x0,y0,x1,y1 of each stored mask crop     |
| `mask_k` | uint8          | `np.packbits` of the bool mask in `mrects[k]` |
| `cls`    | int8 `(N,)`    | 0 person, 1 ball                         |
| `has_mask` | int8 `(N,)`  | 1 = `mask_k` is a real segmentation; 0 = it is the box's inscribed ellipse, a stand-in |

Plus `masks/tracks.json`: `{"prompts": [...], "meta": {...}, "n_frames": N, "tracks": {"<id>": {"frames": [...], "score": s, "cls": c}}}`.

Two stages write this shape. `stage02_segment.py` (SAM 3) sets `has_mask = 1`
and `ids` are masklet ids. `stage02_detect.py` (RetinaNet + tracker, the
default) sets `has_mask = 0` and `ids` are tracker ids. Anything that needs a
true silhouette — kit-colour sampling above all — must check `has_mask` and fall
back to a torso rectangle rather than trusting the ellipse.

### `data/work/<vid>/masks/ball.json` — stage02b

The ball is appended into the same per-frame npz files as `cls = 1` rows with
ids from a reserved range (900000+), so downstream stages see it exactly as they
would a SAM 3 ball masklet. `ball.json` records where those positions came from
and how good they are:

```jsonc
{
  "source": "truth" | "estimated",
  "estimator_quality": "good" | "fair" | "poor" | "unknown",
  "coverage": 1.0,
  "ball_id": 900000,
  "validation": { "truth_frames": 375, "recall": 0.98,
                  "median_err_px": 486.9, "within_25px": 0.0 },
  "note": "…"
}
```

When the estimator scores `poor` and no annotations exist, **no ball channel is
written at all** and stage06 emits every ball-derived metric as null. A missing
number is a fact; a wrong one is a liability.

## `data/work/<vid>/poses.npz` — stage03

Row-per-(frame, object). `M` rows total.

| key         | dtype/shape        |
|-------------|--------------------|
| `frame_idx` | int32 `(M,)`       |
| `obj_id`    | int64 `(M,)`       |
| `kp2d`      | float32 `(M,26,2)` | halpe26, analysis-frame px |
| `kp2d_s`    | float32 `(M,26)`   | per-keypoint confidence    |

## `data/work/<vid>/tracks.npz` — stage04

Long form, sorted by `(track, frame)`.

| key       | dtype/shape      | unit                              |
|-----------|------------------|-----------------------------------|
| `track`   | int32 `(T,)`     | track id (= SAM3 masklet id)      |
| `frame`   | int32 `(T,)`     | analysis frame index              |
| `t`       | float32 `(T,)`   | seconds from the analysis window start |
| `xy`      | float32 `(T,2)`  | pitch meters                      |
| `img`     | float32 `(T,2)`  | analysis px, bbox bottom-centre   |
| `box`     | float32 `(T,4)`  | analysis px, xyxy                 |
| `speed`   | float32 `(T,)`   | m/s, smoothed                     |
| `accel`   | float32 `(T,)`   | m/s², signed along the path       |
| `heading` | float32 `(T,)`   | radians, atan2(dy, dx)            |
| `kind`    | int8 `(T,)`      | 0 player, 1 ball                  |

Plus `track_ids` int32 `(K,)` listing the tracks that survived
`MIN_TRACK_SECONDS`.

## `data/work/<vid>/identity.json` — stage05

```jsonc
{
  "vid": "SNGS-021",
  "teams": {
    "left":  { "kit": "#d8dee3", "keeper_kit": "#2fae6a", "n": 11 },
    "right": { "kit": "#8f2230", "keeper_kit": "#f0c419", "n": 11 }
  },
  "tracks": [{
    "track": 3,
    "kind": "player",                       // player | ball
    "team": "left" | "right" | null,
    "role": "player" | "goalkeeper" | "referee" | "ball",
    "jersey": 7, "jersey_conf": 0.62,       // null when unread
    "kit": { "primary": "#8f2230", "secondary": "#ffffff" },
    "embed": [ 32 floats ],                 // L2-normalised appearance vector
    "frames": 690, "seconds": 27.6,
    "truth": { "track": 3, "team": "right", "jersey": 7, "role": "player" }
  }]
}
```

`embed` is what links the same human across videos in stage07. It must be
comparable between videos: build it from kit-independent appearance plus
jersey evidence, and L2-normalise.

## `data/work/<vid>/observations.json` — stage06

Per-track metric values *for this video only*, using the keys in
`pipeline/schema.py`. `n` is the sample count behind each value, so stage07 can
weight a 27-second look less than a 90-minute one.

```jsonc
{
  "vid": "SNGS-021",
  "seconds": 30.0,
  "tracks": [{
    "track": 3,
    "seconds": 27.6,
    "metrics": { "top_speed": 8.14, "pass_completion": 83.3, "...": 0 },
    "n":       { "top_speed": 690,  "pass_completion": 6 },
    "series":  { "speed": [ ... ], "knee_l": [ ... ] }   // decimated, for the UI
  }]
}
```

## `data/work/<vid>/ballistics.json` — stage06b

Every ball flight the stage could fit, in three dimensions, plus the camera lift
that made three dimensions possible and the held-out error of both.

```jsonc
{
  "vid": "SNGS-021",
  "camera": {
    "method": "vertical direction fitted per frame from ankle->head pose pairs",
    "assumption": { "stature_m": 1.82, "src": "modelled" },
    "fitted_head":  { "n": 5252, "median_px": 9.94, "p90_px": 26.01 },
    "heldout_hip":  { "n": 5227, "median_px": 6.46, "p90_px": 17.02 },
    "heldout_knee": { "n": 5230, "median_px": 5.47, "p90_px": 17.31 },
    "px_per_metre_height": 55.3,
    "heldout_height_error_m": 0.108,        // ← what a ball height is worth
    "interpolation": { "on_fitted_frames_px": 2.80,
                       "on_interpolated_frames_px": 2.90, "n": 5947 }
  },
  "flights": [{
    "t": 6.8, "frame": 85.0,
    "p0": [61.2, 40.1, 0.11], "v0": [7.4, -3.5, 1.1],
    "speed_ms": 8.2, "azimuth_deg": -25.3, "elevation_deg": 7.8,
    "apex_m": 0.17, "curve_ms2": 1.72,      // + bends left of the launch
    "airtime_s": 0.22, "duration_s": 0.68,
    "end": [65.8, 37.9, 0.11], "end_speed_ms": 4.4, "end_height_m": 0.11,
    "reproj_rms_px": 8.0, "n_obs": 18,      // ← the fit's own evidence
    "from_track": 18, "to_track": 21,
    "from_team": "left", "to_team": "left", "completed": true,
    "distance_m": 4.9, "technique": "ground",
    "miss": { "perp_m": 0.61, "along_m": -1.83 }
  }],
  "tracks": [{ "track": 18,
               "launch": { "n": 2, "speed_ms": 8.2, "elevation_deg": 7.8,
                           "apex_m": 0.17, "curve_ms2": 1.72,
                           "aerial_share": 0.0, "lofted_share": 0.0,
                           "by_technique": { "ground": 2, "driven": 0, "lofted": 0 } },
               "reception": { "n": 1, "controlled": 1,
                              "arrival_speed_ms": 4.4, "arrival_height_m": 0.11 } }],
  "population": { "n": 6, "attributed": 3, "aerial_share": 0.333, "...": 0 }
}
```

`from_track` and `to_track` are `null` when nobody was within four metres at
that moment — on this footage that is fifteen of twenty-three flights, and it is
why the technique parameters are pooled rather than per-player. The stage
declines to run at all without annotations: stage09 measured the ball estimator
at 0% within 25 px, and a trajectory fitted to a detector that never finds the
ball is a fit to noise.

## `store/players.json` — stage07

The book of assets. One record per *person*, pooled across every video they
appear in.

```jsonc
{
  "generated": "2026-08-09T21:00:00Z",
  "pitch": [105.0, 68.0],
  "cohort": { "<metric>": { "mean": 0.0, "sd": 0.0, "n": 0,
                            "p5": 0.0, "p50": 0.0, "p95": 0.0 } },
  "players": [{
    "id": "KA-0007",
    "label": "#7 Crimson",
    "club": "SNGS-021 · right",
    "jersey": 7,
    "role": "player", "position": "MF",     // GK|DF|MF|FW, inferred
    "kit": { "primary": "#8f2230", "secondary": "#ffffff" },
    // truth_track / truth_player appear only where stage05 matched an
    // annotated object; stage09 scores the clustering off them.
    "observations": [{ "vid": "SNGS-021", "track": 3, "seconds": 27.6,
                       "truth_track": 3, "truth_player": null }],
    "seconds": 27.6, "confidence": 0.31,     // 0..1, observation depth
    "metrics": { "<key>": { "v": 8.14, "n": 690, "sd": 0.4, "z": 1.2,
                            "pct": 0.93, "src": "measured" } },
    "pillars": { "athletic": 71.2, "technical": 58.0, "spatial": 44.1,
                 "mechanical": 63.7, "cognitive": 52.9 },
    "ppi": 62.4,                             // 0..100 composite
    "sim": { "v_max": 8.14, "a_max": 4.2, "...": 0,
             // the four technique parameters, from stage06b via partial pooling
             "aim_sigma": 0.0728, "loft_share": 0.528,
             "curve": 0.42, "receive": 0.63 },
    "technique": {
      "aim_sigma": 0.0728, "loft_share": 0.528, "curve": 0.42, "receive": 0.63,
      "n_flights": 1, "technical_z": 0.16,
      "pooling": { "loft_share": 0.0, "curve": 0.0, "n0": 6.0,
                   "position_loft_mult": 1.35 },   // ← 0 means: this is the population
      "aim_sigma_from": {
        "route": "cohort completion, modulated by the technical pillar",
        "completion": 0.75, "pass_range_m": 14.0, "catch_radius_m": 1.5,
        "measured_release_sigma": null, "measured_n": 0
      },
      "src": "derived"
    },
    "series": { "speed": [ ... ] }
  }],
  // the pooled prior every player's technique is shrunk toward
  "ballistics": { "n": 23, "attributed": 8, "aerial_share": 0.391,
                  "by_technique": { "ground": 14, "driven": 7, "lofted": 2 },
                  "pool_n0": 6.0, "catch_radius_m": 1.5, "cameras": [ ... ] }
}
```

## `store/valuation.json` — stage08

```jsonc
{
  "assumptions": { "anchor_eur": 2500000, "beta": 0.045, "wacc": 0.11,
                   "horizon_years": 3, "dev_cost_eur": 180000, "...": 0 },
  "players": [{
    "id": "KA-0007",
    "age": 23, "age_src": "modelled",
    "value_eur": 4120000,
    "trainability": 68.0,                    // 0..100
    "projected_ppi": 71.9,
    "projected_value_eur": 7480000,
    "npv_eur": 2960000, "irr": 0.31, "moic": 1.72,
    "risk": { "injury": 0.18, "volatility": 0.22, "var95_eur": 980000 },
    "drivers": [{ "label": "Peak deceleration", "contribution": 0.21 }]
  }],
  "portfolio": { "cost_eur": 0, "value_eur": 0, "npv_eur": 0, "irr": 0.0 }
}
```

## `web/public/data/` — what the browser loads

| file             | written by | contents                                  |
|------------------|------------|-------------------------------------------|
| `catalogue.json` | `schema.py`| metric vocabulary, pillars, sim params    |
| `players.json`   | stage07    | copy of `store/players.json`              |
| `valuation.json` | stage08    | copy of `store/valuation.json`            |
| `videos.json`    | stage07    | registry + per-video summary for the UI   |
| `validation.json`| stage09    | our estimates scored against ground truth |

## `store/validation.json` — stage09

Per annotated video: calibration held-out error, detection recall, track
fragmentation, team accuracy, jersey read rate and accuracy, ball provenance
and estimator score; plus, across videos, how well cross-video clustering
recovered the annotated identities (homogeneity and completeness).

This file is the product's own report card and the Intake section renders it at
the same size as the good news.

The web app **never** computes a metric. It renders what the pipeline wrote,
with the provenance tag attached.
