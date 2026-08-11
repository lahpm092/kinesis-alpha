// sim/physics.js — the Rapier world: ball, players, goal frames, goal sensors.
//
// Rapier only. No three.js in here; the renderer reads `positions` off the nets
// and `ball.p` off this module and does its own drawing. That boundary is what
// lets the whole simulator run headless (see physics.selftest.mjs).
//
// ---------------------------------------------------------------------------
// COORDINATES
//
// Everything the caller touches is in *pitch* coordinates, the same ones the
// pipeline writes: x 0..105 along the length, y 0..68 across the width, and a
// third component when height matters. Rapier is right-handed Y-up, so
// internally  world = (x, height, y). `toWorld`/`toPitch` are exported so the
// renderer and sim/pitch.js agree with this file rather than re-deriving it.
//
//   pitch [x, y, h]  <->  world (x, h, y)
//
// Impulses and spins follow the same convention: kick([fx, fy, fup]).
//
// ---------------------------------------------------------------------------
// THE BALL
//
// FIFA Law 2: circumference 68–70 cm (⌀ 0.22 m) and 410–450 g. So r = 0.11,
// m = 0.43.
//
// Damping has to serve two regimes, and one coefficient turns out to serve both
// honestly:
//
//   rolling   Rapier has no rolling-resistance model, so a ball rolling on a
//             friction plane never slows down; linear damping stands in for it.
//             It is exponential — v(t) = v0·e^(-λt) — and a firm 10 m/s pass
//             should die after about 25 m. Two phases: the ball leaves the foot
//             without spin and *skids* for ~5 m at μg until friction spins it up
//             to a true roll at 5/7 v0 = 7.1 m/s, then rolls out at v/λ. Angular
//             damping leaks into this too, because rolling friction keeps
//             re-coupling spin to travel: λ_eff ≈ λ_lin + (2/7)·λ_ang. With
//             0.31 and 0.15 that is 0.353, i.e. 5 + 7.1/0.353 ≈ 25 m. Measured:
//             see the roll-out check in physics.selftest.mjs.
//
//   flight    Quadratic air drag on a football is F = ½ρC_dAv² with
//             ρ = 1.2, C_d ≈ 0.25, A = 0.038 m², i.e. F ≈ 0.0057·v². At a shot
//             speed of 25 m/s that is 3.6 N — a deceleration of 8.3 m/s², an
//             *equivalent* linear coefficient of 8.3/25 = 0.33 s⁻¹, which is
//             what 0.31 is chosen to sit at. Anything more elaborate (true v²
//             drag integrated by hand) buys nothing at the scale this is watched.
//
// Angular damping is low on purpose: real spin survives most of a flight, and it
// is the term that lets a curled ball keep curling all the way to the goal.
//
// Spin is real: Rapier carries angular velocity, and the Magnus force is added
// by hand each substep because Rapier has no aerodynamics. F = k·(ω × v), with
// k calibrated so 10 rev/s (63 rad/s) of sidespin on a 25 m/s shot produces
// ~4 m/s² of lateral acceleration — a recognisable bend, not a banana.
//   k = m·a / |ω×v| = 0.43·4 / (63·25) = 1.1e-3.

import RAPIER from '@dimforge/rapier3d-compat';
import { createNet } from './net.js';
import { LAWS } from './rules.js';

// ---- constants (metres, seconds, radians) ---------------------------------
// The geometry comes from sim/rules.js, which is the module that judges a goal
// and has no imports of its own. A collider built to a second copy of 7.32 is
// how a shot passes a sensor the rules module says it missed.
export const BALL_RADIUS = LAWS.ballRadius;
export const GOAL_WIDTH = LAWS.goalWidth;    // between the inside faces of the posts
export const GOAL_HEIGHT = LAWS.goalHeight;  // ground to the underside of the bar
export const POST_RADIUS = LAWS.postRadius;  // Law 1: posts no more than 12 cm thick
// Mass is not a dimension the rules module needs, so it lives here: Law 2 gives
// 410–450 g.
export const BALL_MASS = 0.43;

const BALL_LINEAR_DAMPING = 0.31;
const BALL_ANGULAR_DAMPING = 0.15;   // spin survives a long flight
const MAGNUS_K = 1.1e-3;             // N per (rad/s · m/s), see above
const PLAYER_RADIUS = 0.28;
const PLAYER_HEIGHT = 1.80;
const SENSOR_DEPTH = 2.00;
const TELEPORT_THRESHOLD = 2.0;      // m in one step — nobody runs that fast

// Rapier interaction groups: high 16 bits membership, low 16 bits filter.
const G = {
  GROUND: 0x0001, BALL: 0x0002, PLAYER: 0x0004,
  FRAME: 0x0008, NET: 0x0010, SENSOR: 0x0020, PROBE: 0x0040,
};
const ig = (member, filter) => (((member << 16) | filter) >>> 0);

// NOTE the signatures: sim/pitch.js exports `toWorld([x, y], h)` returning a
// THREE.Vector3 and `toPitch(v)` returning a 2-vector, because the renderer has
// no use for height. This module takes loose arguments (no three.js in here)
// and returns 3-vectors, because a ball in flight is the whole point. The
// mapping is identical — pitch [x, y, h] ↔ world (x, h, y) — only the shapes
// differ, so import from the module you are actually talking to.
export const toWorld = (x, y, h = 0) => ({ x, y: h, z: y });
export const toPitch = (v) => [v.x, v.z, v.y];

let rapierReady = null;
/** Boot the compat WASM build once, however many worlds are created. */
export function initRapier() {
  if (!rapierReady) rapierReady = RAPIER.init().then(() => RAPIER);
  return rapierReady;
}

/**
 * @param {object} opts
 * @param {[number,number]} [opts.pitch]   defaults to [105, 68]
 * @param {number}  [opts.gravity]         m/s², negative is down
 * @param {number}  [opts.runOff]          apron of ground beyond the touchlines
 * @param {number}  [opts.fixedDt]         the simulation's own timestep
 * @param {number}  [opts.maxSubSteps]     cap so a stalled tab cannot spiral
 * @param {boolean} [opts.aAttacksPositiveX] side a defends x=0 (default true)
 * @param {object}  [opts.net]             overrides for sim/net.js
 * @param {number}  [opts.probeMargin]     net-catch tolerance, see below
 * @param {number}  [opts.hangSteps]       steps of gravity before kickoff
 */
export async function createPhysics(opts = {}) {
  const {
    pitch = [105, 68],
    gravity = -9.81,
    runOff = 12,
    fixedDt = 1 / 60,
    maxSubSteps = 4,
    aAttacksPositiveX = true,
    net: netOpts = {},
    probeMargin = 1.35,
    hangSteps = 90,      // measured: the nets are fully converged by 75
  } = opts;

  await initRapier();

  const [L, W] = pitch;
  const world = new RAPIER.World({ x: 0, y: gravity, z: 0 });
  world.timestep = fixedDt;
  // Four iterations (the default) leaves enough residual noise in a joint
  // lattice this deep that the net islands never fall under Rapier's sleep
  // threshold, and two permanently-awake nets cost 0.4 ms every step forever.
  // Eight iterations costs nothing while the nets are asleep — which is almost
  // always — and lets them get there in the first place.
  world.numSolverIterations = 8;

  // ---- ground: the pitch plus a run-off apron ----------------------------
  // A box rather than a half-space so a ball that leaves play still has
  // something to roll on until the rules module restarts it.
  const groundBody = world.createRigidBody(
    RAPIER.RigidBodyDesc.fixed().setTranslation(L / 2, -0.5, W / 2));
  const groundCollider = world.createCollider(
    RAPIER.ColliderDesc.cuboid(L / 2 + runOff, 0.5, W / 2 + runOff)
      .setFriction(0.55)
      .setRestitution(0.60)          // averaged with the ball's 0.60 → 0.60
      .setCollisionGroups(ig(G.GROUND, G.BALL | G.PLAYER)),
    groundBody);

  // ---- goals -------------------------------------------------------------
  // `goals.a` is the goal side a *defends*. With a attacking +x that is x = 0.
  const ends = aAttacksPositiveX ? { a: 0, b: L } : { a: L, b: 0 };
  const goals = {
    a: buildGoal(world, 'a', ends.a, ends.a === 0 ? -1 : 1, W / 2),
    b: buildGoal(world, 'b', ends.b, ends.b === 0 ? -1 : 1, W / 2),
  };

  // ---- nets --------------------------------------------------------------
  const nets = {
    a: createNet(world, RAPIER, netFor(goals.a, netOpts)),
    b: createNet(world, RAPIER, netFor(goals.b, netOpts)),
  };
  goals.a.net = nets.a;
  goals.b.net = nets.b;

  // ---- ball --------------------------------------------------------------
  const ballBody = world.createRigidBody(
    RAPIER.RigidBodyDesc.dynamic()
      .setTranslation(L / 2, BALL_RADIUS, W / 2)
      .setLinearDamping(BALL_LINEAR_DAMPING)
      .setAngularDamping(BALL_ANGULAR_DAMPING)
      .setCcdEnabled(true)             // a 30 m/s shot vs a 12 cm post
      .setSoftCcdPrediction(BALL_RADIUS));
  const ballCollider = world.createCollider(
    RAPIER.ColliderDesc.ball(BALL_RADIUS)
      .setMass(BALL_MASS)
      .setRestitution(0.60)
      .setFriction(0.45)
      .setCollisionGroups(ig(G.BALL, G.GROUND | G.PLAYER | G.FRAME | G.SENSOR)),
    ballBody);

  // The net's cells are ~0.33 m wide; a 0.22 m ball fits straight through them.
  // A lattice fine enough to catch the ball on its own geometry would need cells
  // under 0.2 m — four thousand nodes a net — so instead the ball carries a
  // second, massless collider that only the net can see, sized so it cannot pass
  // between four nodes. The net computes the radius it needs from its own cell
  // size, and the margin covers the cells stretching under the impact: the rope
  // joints cap that at 12%, and 1.35 was the smallest factor that still caught
  // every shot from 12 to 36 m/s in the sweep.
  //
  // The cost is honest and worth stating: contact happens at
  // probe + node radius ≈ 0.27 m from the ball's centre, so the drawn mesh
  // stands off the ball by about 0.16 m — half a ball — at the moment of impact.
  const probeRadius = Math.max(
    BALL_RADIUS,
    probeMargin * Math.max(nets.a.minProbeRadius, nets.b.minProbeRadius));
  const probeCollider = world.createCollider(
    RAPIER.ColliderDesc.ball(probeRadius)
      .setDensity(0)                   // contributes contacts, not mass
      .setRestitution(0)               // the springs stop the ball, not a bounce
      .setFriction(0.6)
      .setCollisionGroups(ig(G.PROBE, G.NET)),
    ballBody);

  // ---- players -----------------------------------------------------------
  const players = new Map();
  const capsuleDesc = RAPIER.ColliderDesc
    .capsule(PLAYER_HEIGHT / 2 - PLAYER_RADIUS, PLAYER_RADIUS)
    .setFriction(0.7)
    .setRestitution(0.35)              // averaged with the ball → 0.475
    .setCollisionGroups(ig(G.PLAYER, G.GROUND | G.BALL));

  function addPlayer(id) {
    if (players.has(id)) return players.get(id);
    const body = world.createRigidBody(
      RAPIER.RigidBodyDesc.kinematicPositionBased()
        .setTranslation(-50, PLAYER_HEIGHT / 2, -50));   // parked off-world
    world.createCollider(capsuleDesc, body);
    let placed = false;
    const p = { x: -50, y: -50 };
    const handle = {
      id,
      body,
      /**
       * @param {number} x pitch x
       * @param {number} y pitch y
       * @param {number} heading radians, atan2(dy, dx) in pitch space
       */
      setPose(x, y, heading = 0) {
        const jump = Math.hypot(x - p.x, y - p.y);
        p.x = x; p.y = y;
        // World rotation about +Y that sends +x to (cos h, 0, sin h) is -h.
        const half = -heading / 2;
        const rot = { x: 0, y: Math.sin(half), z: 0, w: Math.cos(half) };
        if (!placed || jump > TELEPORT_THRESHOLD) {
          // A restart moves players tens of metres. Handing that to the
          // kinematic integrator would imply a 600 m/s leg and fire the ball
          // off the pitch, so a large move is a teleport instead.
          body.setTranslation(toWorld(x, y, PLAYER_HEIGHT / 2), true);
          body.setRotation(rot, true);
          body.setNextKinematicTranslation(toWorld(x, y, PLAYER_HEIGHT / 2));
          body.setNextKinematicRotation(rot);
          placed = true;
        } else {
          // Rapier derives the capsule's velocity from this target, which is
          // what makes the ball come off a moving leg instead of a still post.
          body.setNextKinematicTranslation(toWorld(x, y, PLAYER_HEIGHT / 2));
          body.setNextKinematicRotation(rot);
        }
      },
      remove() {
        players.delete(id);
        world.removeRigidBody(body);
      },
    };
    players.set(id, handle);
    return handle;
  }

  // ---- ball API ----------------------------------------------------------
  const scratch = { x: 0, y: 0, z: 0 };
  const ball = {
    body: ballBody,
    collider: ballCollider,
    probe: probeCollider,
    radius: BALL_RADIUS,
    mass: BALL_MASS,
    probeRadius,

    get p() { ballBody.translation(scratch); return toPitch(scratch); },
    get v() { ballBody.linvel(scratch); return toPitch(scratch); },
    get spin() { ballBody.angvel(scratch); return toPitch(scratch); },
    get speed() { ballBody.linvel(scratch); return Math.hypot(scratch.x, scratch.y, scratch.z); },
    /** Allocation-free reads for the per-frame path. */
    readP(out) { ballBody.translation(scratch); out[0] = scratch.x; out[1] = scratch.z; out[2] = scratch.y; return out; },
    readV(out) { ballBody.linvel(scratch); out[0] = scratch.x; out[1] = scratch.z; out[2] = scratch.y; return out; },

    /** Resting on the turf: centre within a centimetre of the ball's radius. */
    get onGround() { ballBody.translation(scratch); return scratch.y <= BALL_RADIUS + 0.015; },

    /**
     * @param {number[]} p pitch [x, y, h]
     * @param {number[]} [v] pitch velocity
     * @param {number[]} [w] pitch angular velocity [ωx, ωy, ωup]. The engine
     *   sends this whenever it strikes a curled ball; without it every setPose
     *   would wipe the spin and the Magnus term below would have nothing to
     *   act on, so a pass that left the boot bending would arrive straight.
     */
    setPose(p, v = [0, 0, 0], w = null) {
      ballBody.setTranslation(toWorld(p[0], p[1], p[2] ?? BALL_RADIUS), true);
      ballBody.setLinvel(toWorld(v[0] || 0, v[1] || 0, v[2] || 0), true);
      ballBody.setAngvel(w
        ? { x: w[0] || 0, y: w[2] || 0, z: w[1] || 0 }
        : { x: 0, y: 0, z: 0 }, true);
      ballBody.wakeUp();
    },

    /**
     * @param {number[]} impulse pitch [x, y, up], newton-seconds
     * @param {number[]} [offset] strike point relative to the centre, pitch
     *   space. Off-centre contact is where spin actually comes from.
     */
    kick(impulse, offset = null) {
      const j = toWorld(impulse[0] || 0, impulse[1] || 0, impulse[2] || 0);
      if (offset) {
        ballBody.translation(scratch);
        ballBody.applyImpulseAtPoint(j, {
          x: scratch.x + (offset[0] || 0),
          y: scratch.y + (offset[2] || 0),
          z: scratch.z + (offset[1] || 0),
        }, true);
      } else {
        ballBody.applyImpulse(j, true);
      }
    },

    /** @param {number[]} w angular velocity to add, pitch [ωx, ωy, ωup] rad/s */
    applySpin(w) {
      ballBody.angvel(scratch);
      ballBody.setAngvel({
        x: scratch.x + (w[0] || 0),
        y: scratch.y + (w[2] || 0),
        z: scratch.z + (w[1] || 0),
      }, true);
      ballBody.wakeUp();
    },
  };

  // ---- stepping ----------------------------------------------------------
  const goalEvents = [];
  const wv = { x: 0, y: 0, z: 0 };
  const wo = { x: 0, y: 0, z: 0 };
  let acc = 0;
  let elapsed = 0;
  let steps = 0;
  let lastStepMs = 0;
  let avgStepMs = 0;

  function substep() {
    // Magnus. Only in flight: on the turf the contact patch dominates and a
    // sideways lift force just makes a rolling ball wander.
    ballBody.translation(scratch);
    if (scratch.y > BALL_RADIUS + 0.02) {
      ballBody.linvel(wv);
      ballBody.angvel(wo);
      const fx = wo.y * wv.z - wo.z * wv.y;
      const fy = wo.z * wv.x - wo.x * wv.z;
      const fz = wo.x * wv.y - wo.y * wv.x;
      const s = MAGNUS_K * fixedDt;
      if (fx || fy || fz) ballBody.applyImpulse({ x: fx * s, y: fy * s, z: fz * s }, false);
    }

    world.step();
    elapsed += fixedDt;

    // Goal sensors, polled rather than event-queued: two calls a step, no
    // allocation, and the rising edge is unambiguous. The rules module does the
    // same test geometrically; when the two disagree that is worth logging.
    for (const key of ['a', 'b']) {
      const g = goals[key];
      const inside = world.intersectionPair(g.sensor, ballCollider);
      if (inside && !g.inGoal) {
        ballBody.translation(scratch);
        ballBody.linvel(wv);
        goalEvents.push({
          t: elapsed,
          goal: key,                                  // the goal that was scored in
          scoringSide: key === 'a' ? 'b' : 'a',       // …so the other side scored
          at: toPitch(scratch),
          speed: Math.hypot(wv.x, wv.y, wv.z),
        });
      }
      g.inGoal = inside;
    }
  }

  /**
   * Advance by `dt` real seconds using the fixed internal step. A long frame is
   * caught up over at most `maxSubSteps`; the rest of the backlog is dropped so
   * a stalled tab cannot make the physics run away from the match engine.
   * @returns {number} substeps actually taken
   */
  function step(dt) {
    const t0 = now();
    acc = Math.min(acc + (dt > 0 ? dt : fixedDt), fixedDt * maxSubSteps);
    let n = 0;
    while (acc >= fixedDt - 1e-9) { substep(); acc -= fixedDt; n++; }
    if (n) {
      nets.a.step(n * fixedDt);
      nets.b.step(n * fixedDt);
      steps += n;
      lastStepMs = (now() - t0) / n;
      avgStepMs = avgStepMs ? avgStepMs * 0.9 + lastStepMs * 0.1 : lastStepMs;
    }
    return n;
  }

  /** Goal events since the last call, then cleared. */
  function drainGoals() {
    return goalEvents.length ? goalEvents.splice(0, goalEvents.length) : [];
  }

  function dispose() {
    nets.a.dispose();
    nets.b.dispose();
    players.clear();
    world.free();
  }

  // ---- hang the nets -----------------------------------------------------
  // The nets are built to the goal's drawn shape, not to the shape they settle
  // into under their own weight. Running gravity before anyone is watching costs
  // ~60 ms once, keeps the first rendered frame from showing the net dropping,
  // and re-bases `net.bulge` so it afterwards means "something hit this" rather
  // than "this has mass".
  for (let i = 0; i < hangSteps; i++) world.step();
  nets.a.step(fixedDt); nets.a.rebase();
  nets.b.step(fixedDt); nets.b.rebase();
  ball.setPose([L / 2, W / 2, BALL_RADIUS]);

  return {
    RAPIER,
    world,
    pitch: [L, W],
    fixedDt,
    step,
    ball,
    addPlayer,
    players,
    ground: { body: groundBody, collider: groundCollider },
    goals,
    nets,
    drainGoals,
    dispose,
    toWorld,
    toPitch,
    get stats() {
      return {
        steps, elapsed, lastStepMs, avgStepMs,
        bodies: world.bodies.len(), colliders: world.colliders.len(),
        joints: world.impulseJoints.len(),
      };
    },
  };

  // ---- builders ----------------------------------------------------------

  /**
   * Posts, crossbar and the in-goal sensor for one end.
   * @param {number} gx    the goal line, pitch x
   * @param {number} out   +1/-1, the direction away from the pitch
   * @param {number} cz    pitch y of the goal centre
   */
  function buildGoal(w_, side, gx, out, cz) {
    const halfSpan = GOAL_WIDTH / 2 + POST_RADIUS;   // 7.32 is the *inside* width
    const frameBody = w_.createRigidBody(RAPIER.RigidBodyDesc.fixed());
    const frameGroups = ig(G.FRAME, G.BALL | G.NET);
    const post = (z) => w_.createCollider(
      RAPIER.ColliderDesc.cylinder(GOAL_HEIGHT / 2, POST_RADIUS)
        .setTranslation(gx, GOAL_HEIGHT / 2, z)
        .setRestitution(0.80)          // averaged with the ball → 0.70: woodwork pings
        .setFriction(0.3)
        .setCollisionGroups(frameGroups),
      frameBody);
    const posts = [post(cz - halfSpan), post(cz + halfSpan)];

    // Rapier cylinders run along local +Y; rotate 90° about X to lay it across.
    const bar = w_.createCollider(
      RAPIER.ColliderDesc.cylinder(halfSpan, POST_RADIUS)
        .setTranslation(gx, GOAL_HEIGHT + POST_RADIUS, cz)
        .setRotation({ x: Math.SQRT1_2, y: 0, z: 0, w: Math.SQRT1_2 })
        .setRestitution(0.80)
        .setFriction(0.3)
        .setCollisionGroups(frameGroups),
      frameBody);

    // Law 10: the whole ball must pass the whole line. The sensor's front face
    // therefore sits one ball-radius beyond the line, so the ball's centre has
    // to be past it before anything triggers. Depth 2 m so a 40 m/s shot is
    // sampled several times at 60 Hz and cannot tunnel the volume.
    const sensor = w_.createCollider(
      RAPIER.ColliderDesc.cuboid(SENSOR_DEPTH / 2, GOAL_HEIGHT / 2 + 0.05, GOAL_WIDTH / 2)
        .setTranslation(gx + out * (BALL_RADIUS + SENSOR_DEPTH / 2), GOAL_HEIGHT / 2 - 0.05, cz)
        .setSensor(true)
        .setActiveEvents(RAPIER.ActiveEvents.COLLISION_EVENTS)
        .setCollisionGroups(ig(G.SENSOR, G.BALL)),
      frameBody);

    return {
      side, x: gx, z: cz, out,
      width: GOAL_WIDTH, height: GOAL_HEIGHT,
      body: frameBody, posts, bar, sensor,
      inGoal: false,
      net: null,
    };
  }

  function netFor(goal, overrides) {
    const halfSpan = GOAL_WIDTH / 2 + POST_RADIUS;
    return {
      anchorPoints: {
        postA: [goal.x, 0, goal.z - halfSpan],
        postB: [goal.x, 0, goal.z + halfSpan],
        height: GOAL_HEIGHT,
        out: [goal.out, 0, 0],
      },
      // Net nodes see the ball's probe and the frame, nothing else. Not each
      // other (a self-colliding lattice is all cost and no picture), and not
      // the turf: the lowest rows are pinned to it anyway, and a node sphere
      // half-buried in the ground grinds against the contact solver forever and
      // keeps the whole island awake.
      groups: ig(G.NET, G.PROBE | G.FRAME),
      ...overrides,
    };
  }
}

const now = (typeof performance !== 'undefined' && performance.now)
  ? () => performance.now()
  : () => Date.now();
