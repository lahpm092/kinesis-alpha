# KINESIS ALPHA — player asset intelligence

Match video in, a priced book of players out.

ALPHA takes soccer footage, finds every player, follows them in pitch metres,
recovers their skeletons, measures how they move, pools those measurements into
a durable profile per person across matches, and then does two things with the
result: it plays the squad you are considering as a rules-complete simulated
match, and it prices each player as a developable asset.

It is built on the [KINESIS](../PerformanceLabVideo) performance pipeline —
the same SAM 3 / RTMPose / pitch-homography machinery — re-architected from a
one-clip study into something you can point at an archive.

---

## The honesty law

Every number this product shows carries a provenance tag, and they never look
alike on screen:

| tag | meaning |
|---|---|
| **measured** | read off the footage, or its ground truth, directly |
| **derived** | computed from measured quantities by a stated formula |
| **modelled** | an assumption — and every one of them is a control you can move |

A valuation is only as good as its weakest input, so the product is built to
make the weak ones visible rather than to hide them. Three worked examples from
this repository, all of which are on screen in the app:

- **Calibration.** The line-fit calibration that runs when footage has no
  annotations reported an RMS of 0.13 m and was, measured against ground truth,
  **23.2 m** out. Its own note said the RMS was self-consistency and not an
  independent check; it was right. The annotated path (`stage01b`) fits a
  homography per frame and is **0.15 m held out**. Both numbers ship.
- **The ball.** COCO's `sports ball` class never lands within 40 px of a real
  football in this footage, and a purpose-built detector clears 25 px in 0% of
  frames — the ball is 12 px across, white, and usually at the feet of a
  white-kitted player. Where annotations exist the ball channel uses them and
  says so; where they do not and the estimator fails its quality bar, every
  ball-derived metric is **null** and the UI prints "not measurable from this
  footage" instead of a number.
- **Age.** The single largest driver of a transfer price, and no camera can see
  it. It enters the model as an assumption with a default and is marked as the
  loudest modelled input in the product.

## What it produced on the sample footage

Three 30-second SoccerNet clips — two from one fixture, one from another —
through the whole chain in **514 seconds**:

```
124 tracks  ->  47 players  ->  €73.4m book
calibration   0.147 / 0.161 / 0.138 m   (held out)
detection     0.90 / 0.82 / 0.81        recall of annotated players
team          1.00 / 0.58 / 0.64
jersey        0.12 / 0.06 / 0.00        read rate
identity      homogeneity 0.67, completeness 1.00
```

And the metrics the footage does **not** support are withheld rather than
guessed: of 47 players, `pass_completion`, `possession_time` and `pass_length`
are published for **none** of them, because 30 seconds does not contain enough
passes to make a rate. `docs/RESULTS.md` is the full accounting.

## Run it

```bash
# 1. sample footage — streamed out of an 11 GB archive without downloading it
python pipeline/sources/soccernet.py pull SNGS-021 SNGS-033 SNGS-052 SNGS-091

# 2. the pipeline
python pipeline/run.py

# 3. the app
cd web && npm install && npm run dev      # → http://localhost:5173
```

The Python side runs on the KINESIS virtualenv:
`../PerformanceLabVideo/.venv/bin/python`.

Everything is checkable without a browser:

```bash
cd web
node src/sim/selftest.js            # the Laws + engine invariants   134 checks
node src/sim/physics.selftest.mjs   # the Rapier ball, nets, budget
node src/sim/aimviz.selftest.mjs    # the scoring surface's geometry  17 checks
node src/sim/technique.probe.mjs    # what a match actually looks like, counted
REAL=1 MINUTES=45 node src/sim/stall.probe.mjs   # can open play deadlock
node src/scenes/capital.reconcile.mjs            # browser vs stage08, to the euro
```

`?run=1` on the app drives the simulator from an unthrottled scheduler and
ignores the tab-visibility gate, so a headless capture can watch a match rather
than a frozen 00:00.

## The pipeline

| stage | what it does |
|---|---|
| `00_ingest` | probe and register each video, decode analysis frames |
| `01_calibrate` | pitch homography from lines, plus camera-motion compensation |
| `01b_calibrate_truth` | per-frame homography from annotated correspondences, held-out scored |
| `02_detect` | **default tier** — RetinaNet + IoU/velocity tracker, ~260 ms/frame |
| `02_segment` | SAM 3 tier — per-pixel masks, ~18 s/frame, for showcase work |
| `02b_ball` | the ball: purpose-built detector, quality-gated, truth where it exists |
| `03_pose` | RTMPose halpe26 skeletons on every player box |
| `04_track` | detections → pitch-space tracks with speed and acceleration |
| `05_identity` | kit clustering, team and role, jersey reading, appearance embedding |
| `06_observe` | every metric in the catalogue, per track, per video |
| `06b_ballistics` | lift the camera off the pitch plane, fit every ball flight in 3D |
| `07_profiles` | cross-video identity linking → one profile per person |
| `08_valuation` | the asset model: value, trainability, DCF, risk |
| `09_validate` | score all of the above against ground truth and publish it |

Why two detection tiers: SAM 3 gives beautiful masks and stable masklet ids at
~18 s per 1080p frame, which is ~2 hours for a 30-second clip and about a week
for a 45-minute half. RetinaNet plus a tracker is ~260 ms/frame — an archive job
you can actually run overnight — at the cost of boxes instead of silhouettes.
Consumers check the `has_mask` flag and fall back accordingly.

Measured on this machine (Apple silicon, MPS):

```
retinanet_resnet50_fpn_v2       262 ms/frame    players + ball proposals
fasterrcnn_resnet50_fpn_v2      338 ms/frame
fasterrcnn_mobilenet_v3_large   149 ms/frame    misses distant players
RTMPose-m 256x192                34 ms/box      torso/leg confidence 0.65–0.76
RTMPose-l 384x288               101 ms/box
RTMPose-x 384x288               146 ms/box
SAM 3 (video session, bf16)      18 s/frame
```

## The app

Six sections, in the order a buyer reads them:

- **Intake** — the chain of custody from frame to price, and where our estimates
  disagree with ground truth.
- **Profiles** — each player's measured record, with provenance and the
  confidence that follows from how long we actually watched.
- **Simulator** — the squad as chess pieces on a dark pitch, playing under the
  full Laws of the Game, every piece moving on its own measured ceilings. The
  ball and the goal nets are Rapier rigid-body and soft-body physics; pieces
  collide, so nobody walks through anybody. Passes are solved through the ball
  model in three techniques — along the floor, driven, or lofted to land on the
  man — and the striker's scoring surface is drawn on the sphere of launch
  directions around them, red where a shot both goes in and beats everybody,
  amber where it goes in but somebody is in range.
- **Leaderboard** — the book ranked as financial assets.
- **Capital** — valuation, development uplift, DCF, risk and portfolio, with
  every assumption as a live control.
- **Method** — the full accounting: each metric's formula, its citation, and a
  plainly written list of what a single camera cannot tell you.

## Data

Sample footage is [SoccerNet Game State Reconstruction
2025](https://huggingface.co/datasets/SoccerNet/SN-GSR-2025) (GPL-3.0), 30-second
1080p sequences that ship with per-frame annotations: track id, player id, team,
jersey, role, and bounding boxes in both image pixels and pitch metres.
`pipeline/sources/soccernet.py` reads sequences straight out of the split
archives over HTTP range requests, so a 197 MB sequence costs 197 MB of traffic
out of an 11 GB zip rather than an 11 GB download.

Those annotations are used for exactly two things: fitting calibration where a
customer would instead survey their camera, and scoring our own estimates after
the fact. No stage requires them, and no estimate is allowed to consult them.

## Layout

```
pipeline/     the stages above, plus config.py and schema.py
  schema.py   THE metric catalogue — one vocabulary for pipeline, store and UI
  sources/    where footage comes from
store/        players.json, valuation.json, validation.json — the durable book
web/          vite + three.js + Rapier front end
  src/sim/    the match engine, the laws, the physics, the pitch, the pieces
assets/blender/  make_pieces.py — the chess set, generated headless
docs/         ARTIFACTS.md (file contracts), SIM-CONTRACT.md (module APIs)
```

`docs/ARTIFACTS.md` is binding: a stage that changes a shape changes that file
in the same commit. `docs/RESULTS.md` carries the measured numbers — throughput,
calibration error, detection recall, team and jersey accuracy, and the places
this pipeline currently fails. Read it before trusting anything the app shows
you.
