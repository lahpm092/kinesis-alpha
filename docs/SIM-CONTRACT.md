# Simulator contract

The simulator is four layers with hard boundaries. The point of the boundaries
is that the match engine can run headless — no browser, no three.js, no Rapier —
so its behaviour can be tested, and so a bad frame rate can never change a
result.

```
scenes/simulator.js      UI, squad selection, HUD, camera        (owns everything)
  ├── sim/engine.js      the match: decisions, movement, events  (pure JS, deterministic)
  │     ├── sim/rules.js the laws of the game                    (pure JS, no state of its own)
  │     └── sim/aiming.js the ball model, launch solver, aiming  (pure JS, no state at all)
  ├── sim/physics.js     Rapier world: ball, bodies, goals       (Rapier only)
  │     └── sim/net.js   soft-body goal nets                     (Rapier joints)
  ├── sim/aimviz.js      the scoring surface, as geometry        (three.js only)
  └── sim/pitch.js       three.js pitch, markings, goal frames
      └── sim/pieces.js  chess-piece meshes for players
```

`sim/aiming.js` has no imports but `rules.js` and holds no state, which is what
lets three different programs use the same physics: `pipeline/stage06b_ballistics.py`
mirrors its constants to FIT measured flights, `engine.js` integrates the live
ball with it, and `aimviz.js` draws what it computes. If those three disagree,
the simulator is playing a different game from the one the footage measured.

Units everywhere: **metres, seconds, radians**. Pitch coordinates are the same
as the pipeline's — `x` 0..105 along the length, `y` 0..68 across the width,
origin at a corner. In three.js, world `x = pitch x`, world `z = pitch y`,
world `y` is up. `sim/pitch.js` exports the mapping so nobody re-derives it.

---

## `sim/engine.js`

```js
export class Match {
  /**
   * @param {object} opts
   * @param {{a: SimPlayer[], b: SimPlayer[]}} opts.squads   11 or fewer per side
   * @param {number} opts.seed              deterministic PRNG seed
   * @param {[number,number]} [opts.pitch]  defaults to [105, 68]
   * @param {BallAdapter} [opts.ball]       null => engine integrates the ball itself
   * @param {object} [opts.rules]           overrides, see rules.js DEFAULTS
   */
  constructor(opts)

  step(dt)            // advance by dt seconds; call with a fixed dt (1/60)
  get state()         // MatchState, see below — read-only, do not mutate
  drainEvents()       // MatchEvent[] since the last call, then clears
  reset(seed)         // fresh kickoff, same squads
  substitute(side, outId, inPlayer)
}
```

`SimPlayer` is the profile the pipeline produced, narrowed:

```js
{
  id: 'KA-0007', label: '#7 Crimson', position: 'MF' | 'DF' | 'FW' | 'GK',
  sim: {
    v_max: 8.1,        // m/s      measured top speed
    a_max: 4.2,        // m/s²     measured acceleration ceiling
    d_max: 5.0,        // m/s²     measured braking ceiling
    endurance: 0.62,   // 0..1     fraction of v_max still available at 90'
    pass_acc: 0.83,    // 0..1     completion probability at nominal range
    pass_range: 18.4,  // m        mean pass length; sets the falloff scale
    control: 0.55,     // 0..1     first-touch retention under pressure
    vision: 0.71,      // 0..1     how many options they evaluate before passing
    agility: 0.48,     // 0..1     turn rate scaling
    press_resist: 0.4, // 0..1     resistance to being dispossessed
  }
}
```

`MatchState`:

```js
{
  t: 634.2,                       // seconds of match time elapsed
  period: 1 | 2, periodClock: 634.2,
  phase: 'kickoff'|'open'|'throw_in'|'corner'|'goal_kick'|'free_kick'|
         'penalty'|'goal'|'half_time'|'full_time',
  restart: null | {               // set whenever phase !== 'open'
    type, side: 'a'|'b', spot: [x, y], takerId, readyAt   // match time
  },
  score: { a: 3, b: 1 },
  ball: { p: [x, y, z], v: [vx, vy, vz], ownerId: null|string,
          lastTouchId: null|string, lastTouchSide: null|'a'|'b' },
  players: [{
    id, side: 'a'|'b', position, role,        // role: current tactical duty
    p: [x, y], v: [vx, vy], heading,          // heading in radians
    stamina: 0..1, hasBall: bool, action: 'chase'|'support'|'mark'|'hold'|…
  }],
  stats: { a: TeamStats, b: TeamStats },      // possession %, passes, shots…
  perPlayer: { [id]: { passes, completed, touches, distance, topSpeed, … } },
}
```

`MatchEvent`: `{ t, type, side, playerId, targetId?, at: [x,y], detail? }` with
types `kick_off, pass, pass_complete, pass_incomplete, shot, save, goal,
out_touchline, out_goalline, throw_in, corner, goal_kick, offside, foul,
free_kick, penalty, card, tackle, interception, period_end`.

**The measured metrics must actually drive behaviour.** Specifically:
- a player accelerates at `a_max·stamina`, brakes at `d_max`, and is capped at
  `v_max·(stamina scaled by endurance)`;
- pass success probability falls off with distance relative to `pass_range` and
  with the number of opponents near the lane, anchored at `pass_acc`;
- `vision` sets how many candidate receivers are evaluated;
- `agility` sets the maximum turn rate;
- `press_resist` and `control` decide contested-ball outcomes.

State it in a comment at each site. A reviewer must be able to point at a line
and say "that is where top speed enters the simulation".

## `sim/rules.js`

Pure functions over a state snapshot. No internal mutable state.

```js
export const DEFAULTS = { periodLength: 45*60, offside: true, fouls: true,
                          throwInDelay: 2.0, cornerDelay: 3.0, ... }

export function checkOutOfPlay(ball, prevBall, pitch)
  // → null | {type:'throw_in'|'corner'|'goal_kick'|'goal', side, spot:[x,y]}
  // Uses the segment between prevBall and ball so a fast ball cannot tunnel
  // through a line between frames. The whole ball must cross the whole line.

export function offsideOffence(state, passerId, receiverId, attackDir)
  // → null | {playerId, at:[x,y]}   second-last-defender rule, at the moment
  // the ball is played, with the "not interfering" and "own half" exemptions.

export function foulCheck(state, challenge, rng)
  // → null | {type:'foul'|'penalty', side, spot, offenderId, card:null|'y'|'r'}

export function restartSpec(outcome, pitch)
  // → {phase, spot, side, minOpponentDistance, takerFilter}
  //   e.g. corner => spot is the nearest corner arc, opponents 9.15 m away
```

Encode the actual laws: the ball is out only when it wholly crosses the line;
a throw-in is taken from where it crossed; a corner goes to the attacking side
when a defender touched it last over their own goal line, otherwise a goal kick;
opponents retreat 9.15 m at corners and free kicks, and outside the penalty area
at goal kicks; offside is judged at the moment the ball is played and does not
apply from a throw-in, corner or goal kick; a goal must wholly cross the goal
line between the posts and under the bar.

## `sim/physics.js`

```js
export async function createPhysics({ pitch, gravity = -9.81 })
// → {
//   world,                              // Rapier world
//   step(dt),                           // fixed-step
//   ball: {
//     get p(), get v(),
//     setPose(p, v), kick(impulseVec3), applySpin(vec3),
//     get onGround()
//   },
//   addPlayer(id) → { setPose(x, y, heading), remove() },   // kinematic capsule
//   goals: { a: {...}, b: {...} },      // frame colliders, in-goal sensor
//   nets: { a: NetHandle, b: NetHandle },
//   dispose()
// }
```

The ball is a dynamic ball collider with restitution ~0.6, friction, and linear
+ angular damping tuned so a rolling ball stops over ~25 m. Players are
kinematic capsules the engine repositions each step — the ball must bounce off
legs. Goal frames are fixed colliders (posts and bar). Each goal has a sensor
volume behind the line so `physics` can report a goal independently of the
rules module's geometric check; the two must agree, and a disagreement is worth
logging.

## `sim/aiming.js`

```js
export const BALL            // g, radius, air, roll, restitution, grassGrab, maxKick, magnus
export function stepBall(p, v, aLat, dt)             // one step, in place
export function traceFlight(p0, v0, aLat, opts)      // → { p, v, t, apex, bounces }
export function spinFor(aLat, v)                     // → angular velocity for Rapier

export const TECHNIQUES      // ['ground', 'driven', 'lofted']
export const MEASURED_MIX    // ← the apex bands stage06b measured, used as a prior
export function solveLaunch(from, to, technique, { aLat, elevation })
// → { v, elevation, speed, aLat, time, apex, arriveSpeed, arriveHeight, error }

export function scoringField(ctx, grid)
// → { nAz, nEl, az, el, centre, range, speed,
//     goal: Uint8Array,       // 1 where the launch crosses the frame
//     ideal: Uint8Array,      // ...and nobody can reach it
//     clearance: Float32Array,// metres outside everyone's reach
//     score: Float32Array,    // P(goal | the ball goes exactly there)
//     nGoal, nIdeal, best }
export function chooseAim(field, sigma)    // → { az, el, pGoal, pOnTarget, pIdeal }
export function aimSigma(sim, kind, distance, pressure)   // → { az, el } radians
export function receptionP(sim, arrival, pressure)        // → 0..1
export function passOptions(ctx)           // → solved, scored, best first
```

Three techniques, three arrival criteria. A **ground** ball is solved to arrive
at the target still rolling at a takeable speed; a **driven** and a **lofted**
ball are both solved to LAND on the target, because a loft measured after it has
bounced and rolled is a slow ground pass wearing a hat — the first version made
that mistake and reported 30% of its passes lofted at an apex of 1.1 m.

Everything is solved against `traceFlight`, not against a drag-free parabola:
over 30 m the difference is metres.

`solveLaunch` may return a solution it could not reach (a driven ball to 36 m
saturates `maxKick`); `error` says by how far, and `passOptions` drops anything
outside `max(1.5, 0.12·d)`.

## `sim/aimviz.js`

```js
export function createAimZones(scene)
// → { update(field, aim, sigma, at), hide(), dispose(), group }
export function drawAimFan(g, field, at, project, scale)   // the 2D fallback
```

Draws the object `scoringField` returned — not a copy of it, not a summary. Red
is `field.ideal`, amber is `field.goal`, and the two rings are one and two
standard deviations of the same `sigma` the engine will draw its error from.
`node src/sim/aimviz.selftest.mjs` checks the geometry without a GPU: every
vertex on the sphere, every vertex goalward, the rings the right angular size.

## `sim/net.js`

```js
export function createNet(world, RAPIER, { anchorPoints, cols, rows, ... })
// → { handles, positions: Float32Array, step(), lineIndices, dispose() }
```

A real soft body: a lattice of small dynamic spheres joined by Rapier
rope/spring joints, pinned along the frame and the ground. `positions` is
updated in place each step so the renderer can push it straight into a
BufferGeometry without allocating. Damping must be high enough that the net
settles, low enough that a shot visibly bulges it. Say what you tuned and why.

## `sim/pitch.js`

```js
export const PITCH = { length: 105, width: 68 }
export const toWorld = ([x, y], h = 0) => new THREE.Vector3(x, h, y)
export function createPitch(scene, opts) → { group, dispose() }
```

Grass, all FIFA markings drawn to scale as lines (touchlines, goal lines,
halfway line, centre circle and spot, penalty areas, goal areas, penalty spots
and arcs, corner arcs), goal frames, and a subdued mown-stripe texture. The
look must match the KINESIS darkroom: coal background, bone lines, amber
accents — no bright green.

## `sim/pieces.js`

```js
export async function loadPieces(url = '/models/pieces.glb')
// → { get(kind) → THREE.BufferGeometry }  kinds: 'pawn','knight','bishop',
//   'rook','queen','king'
export function pieceForPosition(position) → kind
export function makePiece(kind, { color, side }) → THREE.Group
```

Load the Blender-authored GLB if present; fall back to procedurally lathed
geometry built from the same profile curves so the app never depends on the
asset build. Position → piece: GK king, DF rook, MF knight/bishop, FW queen —
state the mapping in one place.
