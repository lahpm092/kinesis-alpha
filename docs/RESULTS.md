# Measured results

Numbers this pipeline produced on SoccerNet GSR footage, scored against the
dataset's own annotations by `pipeline/stage09_validate.py`. Ground truth is
read only after the fact and never feeds an estimate.

Machine: Apple silicon, MPS, `../PerformanceLabVideo/.venv`.
Footage: 1080p 25 fps broadcast, analysed at 12.5 fps.

---

## Throughput

| stage | model | cost |
|---|---|---|
| detect | `retinanet_resnet50_fpn_v2` (MPS) | **262 ms/frame** |
| detect | `fasterrcnn_resnet50_fpn_v2` | 338 ms/frame |
| detect | `fasterrcnn_mobilenet_v3_large_fpn` | 149 ms/frame, misses distant players |
| segment | SAM 3 video session, bf16 | **18 s/frame** |
| pose | RTMPose-m 256×192 | **34 ms/box** |
| pose | RTMPose-l 384×288 | 101 ms/box |
| pose | RTMPose-x 384×288 | 146 ms/box |

A 30-second clip is ~6 minutes on the detect tier and ~2 hours on the SAM 3
tier. That ratio is why the detect tier is the default and SAM 3 is opt-in.

## Pose confidence by player size

Mean confidence over the torso and leg keypoints — the ones the joint-angle
calculation actually reads. The headline "0.21" you get by averaging all 26
keypoints is dragged down by face and toe points that nothing consumes.

| box height | n | mean torso/leg confidence |
|---|---|---|
| 60–90 px | 10 | 0.65 |
| 90–130 px | 23 | 0.67 |
| 130–200 px | 20 | 0.71 |
| 200+ px | 1 | 0.76 |

Over a whole clip (SNGS-021, 6033 pose rows at RTMPose-m): mean keypoint
confidence 0.67, 95% of leg keypoints above the 0.30 gate, and every joint angle
in `config.JOINT_CHAINS` computable in 89–95% of rows:

| joint | computable |
|---|---|
| left / right hip | 93.2% / 94.1% |
| left / right knee | 91.6% / 91.2% |
| left / right ankle | 89.3% / 89.4% |
| trunk | 92.9% |

## Calibration

Held-out protocol: fit the homography on a random 60% of a frame's
correspondences, measure median error on the other 40%.

| video | method | error |
|---|---|---|
| SNGS-021 | per-frame, from annotations | **0.15 m** (p90 0.31 m) |
| SNGS-033 | per-frame, from annotations | **0.16 m** (p90 0.42 m) |
| SNGS-052 | per-frame, from annotations | **0.14 m** (p90 0.24 m) |
| SNGS-021 | single homography + pan, from lines | **23.2 m** |
| SNGS-033 | single homography + pan, from lines | 19.0 m |
| SNGS-052 | single homography + pan, from lines | 17.7 m |

The line fit reported an internal RMS of 0.13 m while being 23 m wrong. Its own
note said that RMS was self-consistency and not an independent check, and that
was the correct caveat — a homography fitted to two lines and a circle is
under-constrained in a way its own residuals cannot see. Separately, a single
homography plus a translation cannot describe a camera that pans ~1200 px and
zooms across a clip, which is why the fix is a homography *per frame* rather
than a better global one.

**This is the load-bearing limitation of the product.** On footage without
annotations or a surveyed camera, spatial metrics are not trustworthy, and
`calib.json` records which path was used so the UI can say so.

## Detection and tracking

| measure | value |
|---|---|
| annotated player recall (45 px match radius) | **0.90** |
| detections outside the pitch region, dropped | crowd excluded by the green-region filter |
| identity switches split by the plausibility pass | 18 on a 30 s clip |

Speeds before and after the tracking fixes, per-track 99th percentile:

| | median | p90 | max |
|---|---|---|---|
| before (clipped at the ceiling) | 11.00 | 11.00 | 11.00 m/s |
| after (splits + no clipping) | **5.51** | 8.64 | **9.66 m/s** |

Every track reporting exactly 11.00 m/s was the clamp, not a measurement:
`np.clip(speed, 0, MAX_PLAUSIBLE_SPEED)` turned "this track is wrong here" into
"this player ran at precisely the ceiling", and that value flowed into
`top_speed` as though observed. Implausible speeds are now marked unknown
(0.5% of rows) and the tracks that caused them are split, because two honest
fragments beat one lying track.

## Identity

Final numbers across the three sample videos, from `stage09_validate.py`:

| video | team accuracy | n | jersey read | jersey correct | tracks per player (median) |
|---|---|---|---|---|---|
| SNGS-021 | **1.00** | 33 | 0.118 | 0.50 | 8.0 |
| SNGS-033 | 0.58 | 33 | 0.062 | 1.00 | 16.0 |
| SNGS-052 | 0.64 | 36 | 0.00 | — | 9.5 |

Cross-video identity clustering: homogeneity **0.673**, completeness 1.00 over
55 scored observations, producing 47 players — against an expected 44–52, since
SNGS-021 and SNGS-033 are the same fixture and SNGS-052 is a different one.

Two things are going on, and they are worth separating.

**The kit feature is fine.** Measured torso separability (median Lab distance
between the two teams, against the within-team spread):

| video | separation | within | ratio | driven by |
|---|---|---|---|---|
| SNGS-021 | 114.4 | 11.2 | **10.2** | lightness (ΔL 110) |
| SNGS-033 | 110.9 | 10.9 | **10.2** | lightness (ΔL 107) |
| SNGS-052 | 49.5 | 21.7 | 2.3 | chroma (Δab 48) |

SNGS-033's kits are exactly as separable as SNGS-021's — same fixture, same
shirts — and yet its team accuracy is 0.58. So the feature is not the problem
there.

**Fragmentation is.** SNGS-033 cuts each annotated player into a median of 16 of
our tracks, against 8 for SNGS-021. A short track has a thin torso sample, a
thin sample gives an unreliable colour, and an unreliable colour lands on the
wrong side of a boundary that is otherwise 10:1 separable. The fix is upstream —
fewer, longer tracks — not a better clustering rule. That is the next thing to
do, and it would improve the kinematic metrics at the same time, since every
per-90 figure is computed over whatever fraction of a player we managed to hold.

Team assignment was 10/19 before a fix: the kit feature downweighted lightness
to 0.45 on the reasonable theory that shadow moves L and not hue. These two
kits are white against blue — Lab L of 203 against 94, while a and b differ by
under 30 — so the fixed weight discarded most of the signal and split the pitch
38/6. The weight is now chosen from the data: when lightness varies across
tracks far more than chroma does, it is kit, not shadow. SNGS-052, where the two
kits differ mainly in chroma, correctly keeps the low weight.

Jersey reading works, barely: 6–12% of annotated numbers are read at all. When a
number is published it is usually right (0.5 and 1.0 on the two videos that read
any), which is the intended behaviour — the vote thresholds are set so that a
weak read publishes nothing, because a wrong number merges two people into one
asset. But at this read rate, cross-MATCH identity has almost nothing to work
with, and should be treated as unreliable; within-match linking is fair.

Team assignment was 10/19 before a fix: the kit feature downweighted lightness
to 0.45 on the reasonable theory that shadow moves L and not hue. These two
kits are white against blue — Lab L of 203 against 94, while a and b differ by
under 30 — so the fixed weight discarded a feature that separates 9.8:1
(113 between teams against 11.6 within) and split the pitch 38/6. The weight is
now chosen from the data: when lightness varies across tracks far more than
chroma does, it is kit, not shadow.

No OCR engine is available in this environment (`tesseract`, `pytesseract`,
`easyocr`, `paddleocr` all absent), so jersey reading runs on a shape-score
fallback and reaches the read rates in the table above. The numbers are legible
by eye in this footage — 19, 13, 28 and 14 are all readable at 1080p — so an OCR
pass is the single highest-value improvement available, and it would lift
cross-match identity with it.

## The ball

| measure | value |
|---|---|
| COCO `sports ball` within 40 px of the real ball | 5 frames of 40 at score ≥ 0.05, **0** above |
| purpose-built detector, within 25 px | **0%** |
| purpose-built detector, trajectory coverage | 23–98% of frames (of the wrong object) |

A football in this framing is ~12 px, white, and usually at the feet of a
white-kitted player. Neither method works. Where annotations exist the ball
channel uses them and records `"source": "truth"`; where they do not and the
estimator fails its quality bar, every ball-derived metric is emitted as null
and the UI prints "not measurable from this footage".

## Sample counts, and what the book refuses to publish

30 seconds of football is not enough for a rate. On the first complete run,
`pass_completion` had a **median denominator of one** — a player who completed
their only pass was published as a 100% passer, tagged `derived`, and priced
accordingly. That is precisely the failure this product exists to avoid, and it
was ours.

Every metric now carries a `min_n` (`pipeline/schema.py`). Below it the value is
emitted as `null` with its real `n` and a `below_min_n` marker, and the UI shows
"not measurable from this footage". Withheld metrics drop out of their pillar
and `pillar_cover` records that they did, so a score built on half its inputs
looks like one.

On the three sample clips, of 47 players:

| metric | published | withheld for too few samples |
|---|---|---|
| `pass_completion` | **0** | 12 |
| `possession_time` | **0** | 16 |
| `pass_length` | **0** | 9 |
| `asymmetry` | 15 | 5 |
| `top_speed` | 47 | 0 |
| `closing_rate` | 35 | 0 |

Read that table as the honest summary of what 30-second clips support: the
kinematic and spatial layer is measurable, the ball-event layer is not. Longer
footage moves metrics from the right column to the left; nothing else does.

## Lifting the camera off the pitch plane

A homography maps one plane to another and nothing else. Every stage before
06b therefore works on the grass, which is right for feet and wrong for a ball
the moment somebody lifts it: the ground back-projection of an airborne ball
lands wherever the camera ray happens to cross the turf, metres from where the
ball is. stage 01b already knew this — it excludes the ball from its
correspondences with the comment *"a ball in flight is not on the ground
plane"*. So the product had no way to answer the question a simulator has to
answer: **does this player pass through the air?**

`stage06b_ballistics.py` fits, per frame, the image of the vertical direction —
a 3-vector `c` such that a point at height Z above ground point (X, Y) lands at
`G(X,Y,1) + Z·c`. It is fitted by least squares from the pipeline's own pose
keypoints: the ankle midpoint is on the ground, the head keypoint is a known
height above it. One anthropometric number enters (squad-average stature,
1.82 m) and it is declared `modelled` on the artifact.

The fit is then checked on keypoints it never saw — hip and knee, whose heights
are known and which were held out:

| clip | hip (held out) | knee (held out) | → height error | camera interpolated onto odd frames |
|---|---|---|---|---|
| SNGS-021 | 6.46 px | 5.47 px | **0.108 m** | 2.80 → 2.90 px |
| SNGS-033 | 4.50 px | 3.64 px | **0.080 m** | 2.17 → 2.92 px |
| SNGS-052 | 6.49 px | 5.67 px | **0.138 m** | 1.98 → 2.04 px |

The last column is the price of sampling the ball at the broadcast's 25 fps
while the analysis grid runs at 12.5: every other observation falls between two
fitted cameras. Interpolating between them costs about a tenth of a pixel,
measured the same way — by reprojecting annotated players — so the stage takes
the extra half of its data rather than discarding it.

## Ball flights, fitted in three dimensions

With a camera that knows about height, each flight is fitted as a trajectory
through the *same* ball model the simulator integrates (gravity, linear-
equivalent air drag, a constant lateral acceleration from sidespin, a bounce, a
roll — `web/src/sim/aiming.js` and the constants block in stage06b are the same
numbers). The fit minimises **reprojection error against the ball's pixels**,
so it is judged where the data lives.

Two versions of the segmentation were wrong before this one, and both were
caught by measuring rather than by reading:

1. **Flights as the gaps between possessions.** That inherits every weakness of
   player tracking. On SNGS-033, where a median annotated player is cut into
   sixteen tracks, it found five possessions in thirty seconds and one alleged
   flight lasting 9.6 s. Worse, the phantom ground point of an airborne ball
   races across the pitch and passes within two metres of somebody every time,
   so it chopped every long ball into a chain of imaginary possessions — and
   the stage reported **zero aerial passes in three clips**.
2. **Flights from the ball's own motion, accepted on length.** Better, but it
   accepted 41 arcs of which many were the ball sitting still: one "flight" ran
   136 samples over 5.4 s and covered 4.3 m.

The version that ships segments the ball's own track and lets **the fit's own
reprojection error decide where one arc ends** — a segment is a flight for
exactly as long as one ballistic arc explains the pixels — with a launch-speed
floor of 7 m/s and a 4 m travel floor so a rolling ball is not a pass.

| | |
|---|---|
| flights fitted, three clips | **23** |
| median reprojection error | **5.3 px** (≈ 0.10 m) |
| by apex band | 14 ground / 7 driven / 2 lofted |
| left the turf (apex ≥ 0.45 m) | **39%** |
| properly lofted (apex ≥ 1.8 m) | 8.7% |
| median launch speed | 12.8 m/s (p90 28.2) |
| median launch elevation | 10.3° (p90 24.4°) |
| median curve | 0.42 m/s² (p90 4.02) |
| range covered | 4.6 – 17.5 m |
| attributable to a track | **8 of 23** |

That last row is the honest ceiling. Fifteen of the twenty-three flights have
nobody within four metres at the moment of launch, because the tracker has lost
whoever struck it. So the *population* is measurable and the *player* is not.

## What the simulator is allowed to conclude from 23 flights

Nothing, per player. Six players of forty-seven have a single attributed
flight; nobody has five; `aerial_share`'s `min_n` is 5 and it withholds every
one of them. Two flights in the whole book produce a release-dispersion sample.

So the four technique parameters are built by partial pooling, and each
publishes the weight of its own evidence next to its value:

    value = w · own + (1 − w) · population,     w = n / (n + 6)

On this footage **w = 0 for every player**, which the artifact says out loud in
`technique.pooling`. What actually varies between players comes from elsewhere,
and `technique.aim_sigma_from.route` names the source on each one:

| parameter | route on this footage | range across the book |
|---|---|---|
| `aim_sigma` | stated completion (nobody clears `pass_completion`'s min_n), modulated by the measured technical pillar | 0.082 – 0.187 rad |
| `loft_share` | measured population share × position | 0.293 – 0.600 |
| `curve` | measured population median × technical pillar | 0.29 – 0.70 m/s² |
| `receive` | measured time on the ball | 0.630 (flat — `possession_time` is withheld for all 47) |

`aim_sigma` deserves its own line because it is a derivation, not a fit. If a
player completes a fraction *p* of their passes at a typical range *d*, and a
pass counts as completed when it lands within a receiver's reach *r*, then the
angular scatter that produces exactly that completion rate is

    σ = r / (d · √2 · erf⁻¹(p))

The first version of this function used the player's own measured completion —
and since `pass_completion` clears its `min_n` of six for **nobody**, it handed
all forty-seven players the identical number. Honest and useless: the simulator
then had no technical dimension at all. The version that ships falls back to the
cohort rate modulated by the technical pillar, which *is* measured, and says so
on every player.

It is quoted at a nominal 14 m, because `sim/aiming.js` widens the aim as
`sqrt(distance / 14)` — handing the engine a σ already specific to the player's
own median pass length would apply the distance term twice.

Cross-check: the two flights that did yield a direct measurement give
σ = 0.152 rad; the derivation gives a median of 0.152. They agree, which with
n = 2 is worth exactly what n = 2 is worth, and is published as such.

## Passing through the air, and shooting at the goal

The reported symptom was that players never passed through the air and never
shot at goal. Counted over 3 × 90 minutes with the real book, before:

| | before | after | real match |
|---|---|---|---|
| passes / 90 | 1075 | 1105 | ~900–1100 |
| passes leaving the ground | **3.9%** | **41%** | ~40% (measured here: 39%) |
| lofted (apex ≥ 1.8 m) | 0.2% | 0.7% | 8.7% measured, n = 2 |
| ball airborne | 3.5% of steps | 9.1% | — |
| mean flight apex | — | 2.02 m | — |
| pass completion | 79% | 61% | ~80% |
| shots / 90 | 29.0 | 20.7 | ~25 |
| goals / 90 | 5.3 | 7.3 | 2.6 |
| modelled xG / 90 | — | 5.7 | — |
| players overlapping | **21 977 pairs** in 33 519 snapshots | **0** | 0 |
| closest two players ever came | **0.003 m** | 0.679 m | — |

The mechanism that was actually broken: `lofted` was chosen only when
`laneOpenness < 0.3 && distance > 18`, and lane openness divides by
`2 + 0.09·length`, so a 20 m pass needed an opponent within 1.14 m of the line
to qualify. It essentially never fired. Nothing was wrong with the loft code;
it was unreachable.

What replaces it is not a bigger probability. `sim/aiming.js` solves all three
techniques — along the floor, driven low, lofted to land on the man — against
the ball model, scores each by who can intercept it, and the engine takes the
best. A ball goes in the air because the air is where the gap is.

### Two numbers still wrong, and which one is the cause

Goals run at **7.3 per 90 against a real 2.6**, and pass completion at **61%
against a real ~80%**. Neither is the aiming model, and the shot number says why.

Instrumenting where goals come from: 18 of 22 goals over 3 × 90 minutes are
modelled shots, and **the median xG of a scoring shot is 0.535**. A real match
produces a chance that good once or twice; this engine produces several. So the
finishing is roughly right and the *chances* are too good — carriers arrive
unmarked in the six-yard box far too often, which is a property of the defensive
block. Judging a shot against the pass that was also on (rather than against a
fixed bar) already brought 57 shots/90 down to 20.7 and the model's own xG from
3.2 up to 5.7 against 7.3 realised; closing the last of it means reworking how a
defence defends, and that is a different change from this one.

Completion at 61% is the same story from the other end: `aim_sigma` is solved so
that *angular scatter alone* would complete the stated 82%, and the simulator
then also loses passes to interception, to a bad first touch and to the ball
model. The realised figure is therefore always below the solved one, and the gap
is how much of a pass this engine thinks is not about aim.

Three things were found and fixed while chasing these, each of which was making
the model disagree with itself:

- **The cohort fallback ignored `min_n`.** `pass_completion` clears its
  threshold for nobody, yet the cohort median assembled from the rejected
  samples was **100%** — a book-wide completion rate built from players who
  completed their only pass — and it was feeding the aim model. Cohort medians
  used as a *fallback for a measurement* now respect the same gate the published
  values do, and where nothing survives, the route on the artifact reads
  "stated completion (no player clears pass_completion's min_n)".
- **A clamp on a Gaussian draw.** `_shoot` clamped the sampled elevation into a
  sensible range, which does not discard the tail — it piles it on the boundary.
  Every skied shot became a shot under the bar and the on-target rate was double
  what the aiming model predicted.
- **The keeper had his own save formula**, unrelated to the one the scoring
  field used to predict him. The field expected 3.2 goals from shots that scored
  5.7. Both now run through `beatsBlocker`, so a striker's published conversion
  is the conversion they get.

## The geodesic scoring surface

The set of launch directions that end in the net is a region on the sphere of
directions around the striker. `scoringField` traces a 25 × 13 grid of them
through the ball model — 325 flights, about 2 ms — and labels each with whether
it goes in and how far it passes from anybody who could reach it. The **effective
zone** (amber) is where it goes in; the **ideal zone** (red) is the part of that
nobody can get to, cut relative to the best available clearance rather than at a
fixed number of metres, because against an empty goal a fixed threshold swallows
the whole field and against a well-set keeper it leaves nothing.

The player's own accuracy is a bivariate Gaussian over the same two angles, and
their conversion is the integral of one against the other. That integral is both
what the engine spends and what the Simulator draws — the red patch, the amber
patch and the two dispersion rings on screen are the engine's own field object,
not a picture of it.

The single behaviour this construction exists to produce, and the one the
self-test pins:

| striker | aims at | p(goal) from 12 m |
|---|---|---|
| σ = 1.7° | the corner (az −0.10 rad) | 0.31 |
| σ = 4.6° (book median) | nearer the middle | 0.12 |
| σ = 9.2° | dead centre (az 0.00) | 0.05 |

A precise finisher picks the corner. A wild one picks the middle of the goal,
because that is where their spray still goes in. Neither was written down; both
fall out of maximising the convolution.

Modelled, and flagged as such: the keeper's dive envelope (1.45 m of standing
reach plus up to 1.05 m more for the most agile, closing at 1.7–3.5 m/s).
SoccerNet's thirty-second clips contain no shots at all, so there is nothing
here to fit.

## The simulator deadlocked, and why

"Simulate a match indefinitely" was not true. With the Rapier ball, open play
could reach a state it never left: measured at **6 seeds out of 6** with the
real book, first freeze between 66 s and 1044 s of match time.

The first diagnosis — that the engine's ball state was being overwritten by the
scene's sync bridge — was wrong, and testing it said so: removing the bridge
still stalled, on a different seed. Instrumenting the frozen state gave the
actual answer:

```
[stall] t=669 phase=open owner=null ball=(68.69, 46.34) v=(0,0,0)
   B9 FW  d=1.2  action=chase
   B6 MF  d=1.2  action=chase
   A9 FW  d=1.2  action=chase
```

Three players stood 1.2 m from a dead ball, all chasing it, none able to take
it. A player's steering brakes to a stop slightly short of its target, and that
stopping distance is larger than `TUNING.reach`, the radius inside which a loose
ball can be claimed. Every player had arrived; nobody could pick it up; the
situation regenerated itself forever.

Two guards, both in the engine where the problem is:

- **Law 12's six-second rule.** A keeper may not control the ball longer than
  that, so enforcing the actual law also bounds how long any carrier can hold
  the ball. Outfield carriers get a 12-second leash, far outside anything the
  behaviour model produces, purely so no carrier can be an absorbing state.
- **A loose-ball watchdog.** A stationary free ball with a player within 6 m for
  more than four seconds is awarded to whoever is nearest, reach or no reach.
  Nobody stands over a dead ball for four seconds.

After the fix: **0 stalls in 12 seeds × 45 minutes** on synthetic squads and
**0 in 6 × 45 minutes** on the real book. `src/sim/stall.probe.mjs` is the
regression test (`REAL=1 MINUTES=45 node src/sim/stall.probe.mjs`). The engine's
own 110 law and invariant checks still pass.

## The two valuation models agree, exactly

The capital model exists twice on purpose: `pipeline/stage08_valuation.py`
prices the book server-side, and `web/src/scenes/capital.js` re-implements it so
that moving an assumption moves the numbers live. Two implementations of one
model is a standing invitation to drift, so
`web/src/scenes/capital.reconcile.mjs` holds them to each other at the default
assumptions across all 47 players and every derived figure:

```
max |Δ| value_eur  npv_eur  trainability  projected_value_eur
       invested_eur  uplift_ppi  irr  moic  risk.var95_eur
   ->  0 on every one of them
portfolio.npv_eur   browser −5,177,444   stage08 −5,177,444   Δ 0
```

It did not start there. An earlier build agreed to the euro on `value_eur` and
the portfolio aggregates but differed by €80–451 on three players' NPV, traced
to a Python/JavaScript rounding boundary in the trainability → uplift →
projected value chain. Rounding earlier to force agreement made it *worse* —
19 disagreements instead of 6 — which is the useful signal that the fix belonged
on the browser side, not in the server model. Run the script after touching
either implementation.

---

## Verification, as run

```
pipeline                       29 stages current, 0 failed
engine selftest                134 checks, 0 failures  (incl. collision, technique, aiming)
physics selftest               all pass, 0.69 ms worst step of a 16.67 ms frame
aim visualisation selftest      17 checks, 0 failures
capital reconciliation         Δ 0 on every field, all 47 players
deadlock probe, real book      0 stalls / 6 seeds × 45 min
deadlock probe, synthetic      0 stalls / 12 seeds × 45 min
technique probe, 3 × 90 min    0 overlapping pairs in 33 519 snapshots, 41% of
                               passes off the ground, closest pair 0.679 m of 0.68
build                          13 chunks, clean
```

The aiming surface's geometry is checked without a GPU — every vertex on the
sphere, every vertex goalward of the striker, the dispersion rings the right
angular size — and its numbers were read live out of a running match in the
page. That it is actually *painted* was confirmed by reading the WebGL drawing
buffer with the surface on and off: **12 169 red pixels with it, 6 861 without**,
the difference being the ideal zone. No screenshot of it appears here, because
the browser window was occluded for the whole of this session and an occluded
Chrome does not rasterise; the pixel counts are what stands in for one.

## What a single camera cannot tell you

- **Age.** The largest single driver of a transfer price. Assumed, never seen.
- **Ball events on unannotated footage.** See above.
- **Jersey identity**, in this environment. See above.
- **Absolute speeds better than roughly ±10%**, and only where calibration is
  good.
- **Anything medical.** Limb asymmetry is a risk *weight* in the model, not a
  diagnosis.
- **How any individual strikes a ball.** 23 flights across three clips, 8 of
  them attributable to a track, 2 yielding a dispersion sample. The population
  is measurable; the person is not. Every technique parameter says so on the
  artifact, and `technique.pooling` is zero for all 47 players.
- **How a goalkeeper dives.** There are no shots in the footage at all, so the
  save envelope in the aiming model is stated, not fitted.
