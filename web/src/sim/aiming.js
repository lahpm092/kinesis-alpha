// sim/aiming.js — where a player can put the ball, and how likely they are to.
//
// Three things live here, and they have to live together because they are the
// same geometry read three ways:
//
//   1. THE BALL MODEL. One integrator — gravity, air drag, a lateral
//      acceleration from sidespin, a bounce, a roll. pipeline/stage06b fits
//      measured flights with the same constants, engine.js integrates its own
//      ball with it, and the scoring field below traces candidate shots
//      through it. Three copies of "how a football moves" that disagree is
//      three different games.
//
//   2. THE LAUNCH SOLVER. Given a launch point and a target, what velocity
//      gets the ball there — along the floor, driven low and hard, or lofted
//      over the top, optionally curling. Solved against the integrator rather
//      than a drag-free parabola, because the difference over 30 m is metres.
//
//   3. THE SCORING FIELD. The set of launch directions that score, drawn on
//      the sphere of directions around the striker. Inside it, the subset that
//      also nobody can reach: the ideal zone. A player's own accuracy is a
//      distribution over that same sphere, and the probability they score is
//      the integral of one against the other — which is both what the
//      simulator spends and what the Simulator scene draws in red and yellow.
//
// Units: metres, seconds, radians. Pitch x 0..L, y 0..W, z up from the turf.

import { LAWS } from './rules.js';

// ---------------------------------------------------------------------------
// the ball
//
// These constants are shared with pipeline/stage06b_ballistics.py. `air` is a
// linear stand-in for quadratic drag chosen so a 25 m/s shot decelerates at
// about 8 m/s², which is what ½ρC_dAv² gives for a size-5 ball; see the note
// at the top of sim/physics.js, whose Rapier body is tuned to the same
// numbers.
export const BALL = {
  g: 9.81,
  radius: LAWS.ballRadius,
  air: 0.31,             // s⁻¹ in flight
  roll: 2.9,             // m/s² on the turf
  restitution: 0.34,
  grassGrab: 0.58,
  settleVz: 1.3,
  maxKick: 34,
  // Magnus: a = k·|ω×v|/m with k = 1.1e-3 N/(rad/s·m/s) and m = 0.43 kg, so a
  // lateral acceleration of `a` needs ω = a / (magnus·v). This is the bridge
  // between the curve the engine asks for and the spin Rapier is given.
  magnus: 1.1e-3 / 0.43,
};

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);

/**
 * One step of the shared ball model, in place.
 * @param {number[]} p position [x, y, z]
 * @param {number[]} v velocity
 * @param {number} aLat lateral acceleration, m/s², positive bends left of travel
 * @param {number} dt
 */
export function stepBall(p, v, aLat, dt) {
  const R = BALL.radius;
  const airborne = p[2] > R + 1e-4 || v[2] > 0;
  const h = Math.hypot(v[0], v[1]);
  if (airborne) {
    // The heading is read BEFORE the step changes it: updating v[1] from a
    // v[0] the same statement has already modified rotates the curve into the
    // direction of travel and turns a curl into a slow spiral.
    const hx = h > 1e-6 ? v[0] / h : 0;
    const hy = h > 1e-6 ? v[1] / h : 0;
    v[2] -= BALL.g * dt;
    v[0] -= BALL.air * v[0] * dt;
    v[1] -= BALL.air * v[1] * dt;
    if (aLat && h > 1e-6) {
      // perpendicular to travel, in the horizontal plane, positive to the left
      v[0] += -hy * aLat * dt;
      v[1] += hx * aLat * dt;
    }
  } else {
    if (h > 1e-6) {
      const nh = Math.max(0, h - BALL.roll * dt);
      v[0] *= nh / h; v[1] *= nh / h;
    }
    v[2] = 0;
  }
  p[0] += v[0] * dt; p[1] += v[1] * dt; p[2] += v[2] * dt;
  if (p[2] < R) {
    p[2] = R;
    if (v[2] < -BALL.settleVz) {
      v[2] = -v[2] * BALL.restitution;
      v[0] *= BALL.grassGrab; v[1] *= BALL.grassGrab;
    } else {
      v[2] = 0;
    }
  }
}

/** The spin to hand a rigid-body ball so that it curls by `aLat`. */
export function spinFor(aLat, v) {
  const speed = Math.hypot(v[0], v[1], v[2]);
  if (speed < 1e-3 || !aLat) return [0, 0, 0];
  return [0, 0, aLat / (BALL.magnus * speed)];
}

const _p = [0, 0, 0];
const _v = [0, 0, 0];

/**
 * Trace a flight through the shared model.
 * @param {number[]} p0
 * @param {number[]} v0
 * @param {number} aLat
 * @param {{dt?: number, maxT?: number, onStep?: (p, v, t) => boolean}} opts
 *   onStep returning false stops the trace.
 * @returns {{p: number[], v: number[], t: number, apex: number, bounces: number}}
 */
export function traceFlight(p0, v0, aLat, opts = {}) {
  const dt = opts.dt || 0.02;
  const maxT = opts.maxT || 4.0;
  _p[0] = p0[0]; _p[1] = p0[1]; _p[2] = p0[2];
  _v[0] = v0[0]; _v[1] = v0[1]; _v[2] = v0[2];
  let apex = _p[2];
  let bounces = 0;
  let t = 0;
  const R = BALL.radius;
  while (t < maxT) {
    const wasUp = _p[2] > R + 1e-4;
    stepBall(_p, _v, aLat, dt);
    t += dt;
    if (_p[2] > apex) apex = _p[2];
    if (wasUp && _p[2] <= R + 1e-4) bounces++;
    if (opts.onStep && opts.onStep(_p, _v, t) === false) break;
  }
  return { p: [_p[0], _p[1], _p[2]], v: [_v[0], _v[1], _v[2]], t, apex, bounces };
}

// ---------------------------------------------------------------------------
// launch solutions
//
// Three techniques, because a footballer has three and picks between them for
// reasons the geometry can see: the floor is safest and slowest, the driven
// ball is fastest and lowest, the lofted ball is the only one that goes over
// somebody. `curve` is a fourth axis available to all of them.

export const TECHNIQUES = ['ground', 'driven', 'lofted'];

// Launch elevations, in radians. `ground` is not zero: a ball struck along the
// floor still leaves the boot slightly up, and the measured median elevation
// across every flight stage06b fitted was 10.3°, mostly from balls whose apex
// never reached half a metre.
const ELEV = { ground: 0.06 };
const ARRIVE_MS = 4.2;     // a ground pass should get there at a takeable speed

// The three routes are parameterised by the thing that distinguishes them on
// the footage — how high the ball gets — rather than by a launch angle, so
// that what the engine calls a driven ball and what stage06b measured as one
// are the same object. A fixed angle cannot do this: at 8 m it is a ground
// pass and at 40 m it is a punt.
// A driven ball's apex has to grow a little with range or the route cannot
// reach: holding it at 0.75 m, a 36 m pass needed 46 m/s of horizontal speed,
// the solver saturated at maxKick and missed by eighteen metres. This keeps
// every driven solution inside stage06b's 0.45..1.80 m band and reachable.
const DRIVEN_APEX_PER_M = 0.06;
const DRIVEN_APEX_MIN = 0.50;
const DRIVEN_APEX_MAX = 1.70;

// ← MEASURED  The share of flights stage06b fitted that fell in each apex
// band, across every clip: 14 ground, 7 driven, 2 lofted out of 23. Used as a
// PRIOR over technique, not as a quota — the geometry still decides each ball,
// and this only says which way to lean when two routes are close. It is
// softened (share^0.3, normalised) because a base rate is partly a fact about
// the situations that arose and only partly about what players prefer, and
// treating it as pure preference would make the simulator refuse to loft even
// when lofting is the only thing that works.
export const MEASURED_MIX = { ground: 0.609, driven: 0.304, lofted: 0.087 };
// ← MEASURED  the population's aerial share (apex ≥ 0.45 m), which is what a
// player's own `loft_share` is quoted relative to.
export const POP_AERIAL_SHARE = 0.391;

export function techniquePrior(mix = MEASURED_MIX) {
  const raw = {};
  let top = 0;
  for (const k of TECHNIQUES) {
    raw[k] = Math.pow(Math.max(1e-3, mix[k] ?? MEASURED_MIX[k]), 0.30);
    if (raw[k] > top) top = raw[k];
  }
  for (const k of TECHNIQUES) raw[k] /= top || 1;
  return raw;
}

// A lofted ball is chosen by its HANG TIME, not by a fixed angle. Fixing the
// angle and solving for speed makes the apex grow with the square of the range
// — a 45 m clearance came out fourteen metres in the air, which is a punt from
// a different sport. Choosing the time instead keeps the apex between about
// 1.5 m and 6 m across every range a footballer uses, because apex = gT²/8.
const LOFT_T_BASE = 0.85;
const LOFT_T_PER_M = 1 / 26;
const LOFT_T_MIN = 1.30;
const LOFT_T_MAX = 2.05;

// Nobody moves for the first fraction of a second after the ball is struck,
// and nobody reaches their top speed in the next one. Without this an
// interceptor is credited with a full sprint from the instant of the kick and
// covers 4.5 m before a short pass has landed, which makes every ground ball
// look blocked and pushes the whole simulator onto driven balls.
const REACTION_S = 0.35;
export const reachableBy = (o, t) =>
  (o.reach ?? 0.9) + (o.speed ?? 5.5) * Math.max(0, t - REACTION_S);

/**
 * Velocity that puts the ball at `to` from `from`, using `technique`.
 * Solved against the integrator: an analytic guess, then two corrections on
 * the achieved range, which converges to well under a metre.
 *
 * @returns {{v: number[], elevation: number, speed: number, aLat: number,
 *            time: number, apex: number, arriveSpeed: number,
 *            arriveHeight: number, error: number} | null}
 */
export function solveLaunch(from, to, technique, opts = {}) {
  const dx = to[0] - from[0];
  const dy = to[1] - from[1];
  const d = Math.hypot(dx, dy);
  if (!(d > 0.5)) return null;
  const ux = dx / d;
  const uy = dy / d;
  const aLat = opts.aLat || 0;
  let elev = opts.elevation ?? ELEV[technique];
  let speed;
  if (technique === 'lofted' && elev == null) {
    const T = clamp(LOFT_T_BASE + d * LOFT_T_PER_M, LOFT_T_MIN, LOFT_T_MAX);
    const vz = 0.5 * BALL.g * T;
    const vh = d / T;
    elev = clamp(Math.atan2(vz, vh), 0.26, 0.80);
    speed = Math.hypot(vh, vz);
  } else if (technique === 'ground') {
    // The ball rolls, so aim for a speed that still has ARRIVE_MS left after
    // `roll` has worked on it.
    elev = elev ?? ELEV.ground;
    speed = Math.sqrt(ARRIVE_MS * ARRIVE_MS + 2 * BALL.roll * d);
  } else if (elev == null) {
    const apex = clamp(DRIVEN_APEX_PER_M * d, DRIVEN_APEX_MIN, DRIVEN_APEX_MAX);
    const vz = Math.sqrt(2 * BALL.g * apex);
    const T = 2 * vz / BALL.g;
    const vh = d / T;
    elev = clamp(Math.atan2(vz, vh), 0.05, 0.70);
    speed = Math.hypot(vh, vz);
  } else {
    const s2 = (d * BALL.g) / Math.max(0.15, Math.sin(2 * elev));
    speed = Math.sqrt(Math.max(1, s2));
  }
  speed = clamp(speed, 4, BALL.maxKick);

  let best = null;
  for (let iter = 0; iter < 3; iter++) {
    const v0 = [ux * speed * Math.cos(elev), uy * speed * Math.cos(elev),
                speed * Math.sin(elev)];
    // How far along the intended line the ball gets before it is "there":
    // for a ground or driven ball that is when it passes the target's
    // distance; for a lofted one, when it first comes down to head height.
    let reach = 0;
    let arriveSpeed = 0;
    let arriveHeight = 0;
    let tArrive = 0;
    let landedAt = 0;          // range at the first ground contact
    let wasUp = false;
    const res = traceFlight([from[0], from[1], BALL.radius], v0, aLat, {
      dt: 0.02,
      maxT: technique === 'ground' ? 4.5 : 3.5,
      onStep: (p, v, t) => {
        const along = (p[0] - from[0]) * ux + (p[1] - from[1]) * uy;
        if (wasUp && !landedAt && p[2] <= BALL.radius + 1e-4) landedAt = along;
        wasUp = p[2] > BALL.radius + 1e-4;
        if (along < d) {
          reach = along;
          arriveSpeed = Math.hypot(v[0], v[1], v[2]);
          arriveHeight = p[2];
          tArrive = t;
        } else {
          // step across the target: keep the state at the crossing
          reach = along;
          arriveSpeed = Math.hypot(v[0], v[1], v[2]);
          arriveHeight = p[2];
          tArrive = t;
          if (technique === 'ground' || landedAt) return false;
        }
        if (technique !== 'ground' && landedAt) return false;
        return Math.hypot(v[0], v[1], v[2]) > 0.4;
      },
    });
    // A lofted ball is aimed to LAND on the man, not to roll to him: the whole
    // point of putting it in the air is that it is above everybody in between,
    // and a loft whose range is measured after it has bounced and rolled is a
    // slow ground pass wearing a hat. Measured before this: the simulator
    // called 30% of its passes lofted and their apex was 1.1 m.
    const achieved = (technique !== 'ground' && landedAt) ? landedAt : reach;
    const err = achieved - d;
    best = {
      v: v0, elevation: elev, speed, aLat,
      time: tArrive, apex: res.apex,
      arriveSpeed, arriveHeight, error: err,
      bounces: res.bounces, landedAt,
    };
    if (Math.abs(err) < 0.35) break;
    // Range goes roughly as v² for a lofted ball and as v² for a rolling one
    // too (kinetic energy against a constant retarding force), so the same
    // square-root correction serves both.
    const k = Math.sqrt(clamp(d / Math.max(0.5, achieved), 0.35, 2.8));
    speed = clamp(speed * k, 4, BALL.maxKick);
  }
  return best;
}

/**
 * How much of the straight line from a to b an opponent can reach.
 * Returns the smallest clearance in metres over the whole flight: positive
 * means nobody gets to it, negative means somebody does and by how much.
 */
export function laneClearance(from, v0, aLat, interceptors, opts = {}) {
  const horizon = opts.horizon ?? 2.4;
  const dt = opts.dt ?? 0.04;
  let worst = Infinity;
  let byWhom = null;
  traceFlight([from[0], from[1], from[2] ?? BALL.radius], v0, aLat, {
    dt,
    maxT: horizon,
    onStep: (p, _v, t) => {
      for (const o of interceptors) {
        // Where they could be by time t, and how high they can get to it.
        const up = o.up ?? 2.3;              // a standing player's reach up
        if (p[2] > up) continue;             // over their head is over their head
        const gap = Math.hypot(p[0] - o.p[0], p[1] - o.p[1]) - reachableBy(o, t);
        if (gap < worst) { worst = gap; byWhom = o; }
      }
      return true;
    },
  });
  return { clearance: worst === Infinity ? 99 : worst, by: byWhom };
}

// ---------------------------------------------------------------------------
// aim dispersion
//
// A player's release is a direction on the sphere. Their error is a small
// rotation of that direction, and small rotations of a unit vector live in the
// tangent plane — two numbers, sideways and vertical. So the natural model is a
// bivariate Gaussian in (azimuth error, elevation error), and `sim.aim_sigma`
// is its sideways standard deviation at nominal range.

const NOMINAL_RANGE = 14.0;

/**
 * @param {object} sim the player's measured sim block
 * @param {'pass'|'shot'} kind
 * @param {number} distance
 * @param {number} pressure 0..1
 * @returns {{az: number, el: number}} standard deviations in radians
 */
export function aimSigma(sim, kind, distance, pressure = 0) {
  // ← MEASURED  aim_sigma is solved in stage07 from pass completion over pass
  // range; see technique_block there for the derivation and its route.
  const base = sim.aim_sigma ?? 0.075;
  // Accuracy degrades with how hard the ball has to be hit, not with distance
  // as such — which is why a 30 m pass is looser than a 10 m one but a 30 m
  // ball rolled to a stationary man is not.
  const load = clamp(Math.sqrt(Math.max(6, distance) / NOMINAL_RANGE), 0.7, 2.2);
  const press = 1 + 0.55 * pressure * (1 - (sim.press_resist ?? 0.45));
  // A shot is struck far harder than a pass, at a target that has to be beaten
  // rather than merely reached, and it is correspondingly less precise. The
  // multiplier is set from the one shooting statistic that is not in dispute:
  // about a third of shots in a real match are on target. At 18 m that needs
  // roughly 0.2 rad of scatter, and this is what produces it.
  const hard = kind === 'shot' ? 2.2 : 1.0;
  const az = base * load * press * hard;
  // Vertical control is the harder axis for a pass — clipping it or scuffing
  // it are both vertical errors — but for a shot the two axes are comparable,
  // because the striker is trying to keep it down and mostly does.
  return { az, el: az * (kind === 'shot' ? 0.95 : 1.35) };
}

/** Standard normal CDF, Abramowitz & Stegun 26.2.17. */
export function phi(z) {
  const t = 1 / (1 + 0.2316419 * Math.abs(z));
  const d = 0.3989422804014327 * Math.exp(-z * z / 2);
  const p = d * t * (0.319381530 + t * (-0.356563782 + t * (1.781477937
            + t * (-1.821255978 + t * 1.330274429))));
  return z > 0 ? 1 - p : p;
}

/** P(|N(0, s)| < half) — the chance an aim lands inside a window. */
export function windowP(half, s) {
  if (!(s > 1e-9)) return half > 0 ? 1 : 0;
  return clamp01(2 * phi(half / s) - 1);
}

// ---------------------------------------------------------------------------
// the scoring field
//
// The geodesic surface the Simulator scene draws. For a grid of launch
// directions around the striker, trace the ball and ask two questions: does it
// go in, and can anybody reach it. The answers are two masks over the same
// grid — `goal` is the effective zone, drawn yellow, and `ideal` is the part
// of it nobody can get to, drawn red.

// The grid has to be wide enough that treating everything outside it as a miss
// is nearly true, because that is what `chooseAim` does. At ±0.62 rad it was
// not: a shot's dispersion runs to 0.37 rad, so a fifth of the distribution
// fell off the edge and the model predicted 3.2 goals from a set of shots that
// scored 5.7. It also has to reach BELOW the horizontal, because a ball struck
// into the turf still arrives at the goal.
const DEFAULT_GRID = { nAz: 27, nEl: 15, spanAz: 0.85, spanEl: 0.90, elFrom: -0.30 };
const IDEAL_BAND_M = 0.75;    // how far below the best clearance still counts

/**
 * Chance a ball that passes `clearance` metres outside everyone's reach
 * actually gets through. Zero clearance is a coin toss rather than a certain
 * block: the reach term is a radius, not a wall, and a keeper at full stretch
 * gets a hand to some of what he can nominally cover and not to the rest.
 */
export function beatsBlocker(clearance) {
  return clamp01(1 / (1 + Math.exp(-(clearance + 0.10) * 1.55)));
}

/**
 * @param {object} ctx
 * @param {number[]} ctx.from        launch point [x, y]
 * @param {object} ctx.goal          {x, y, halfWidth, height}
 * @param {object[]} ctx.blockers    [{p:[x,y], reach, speed, up}] keeper first
 * @param {number} ctx.speed         strike speed, m/s
 * @param {number} [ctx.aLat]        curve to trace with
 * @param {object} [grid]            {nAz, nEl, spanAz, spanEl}
 * @returns {object} the field
 */
export function scoringField(ctx, grid = {}) {
  const g = { ...DEFAULT_GRID, ...grid };
  const { nAz, nEl } = g;
  const from = ctx.from;
  const goal = ctx.goal;
  const speed = clamp(ctx.speed ?? 24, 8, BALL.maxKick);
  const aLat = ctx.aLat || 0;
  const blockers = ctx.blockers || [];

  // The frame: azimuth 0 points at the middle of the goal, elevation 0 is flat.
  const cx = goal.x - from[0];
  const cy = goal.y - from[1];
  const centre = Math.atan2(cy, cx);
  const range = Math.hypot(cx, cy);

  const az = new Float32Array(nAz);
  const el = new Float32Array(nEl);
  for (let i = 0; i < nAz; i++) az[i] = (i / (nAz - 1) - 0.5) * 2 * g.spanAz;
  for (let j = 0; j < nEl; j++) el[j] = (j / (nEl - 1)) * g.spanEl + (g.elFrom ?? -0.06);

  const goalMask = new Uint8Array(nAz * nEl);
  const clearArr = new Float32Array(nAz * nEl);
  const score = new Float32Array(nAz * nEl);
  const crossY = new Float32Array(nAz * nEl);
  const crossZ = new Float32Array(nAz * nEl);

  let bestIdx = -1;
  let bestClear = -Infinity;
  let nGoal = 0;

  const half = goal.halfWidth - BALL.radius;
  const top = goal.height - BALL.radius;
  const sgn = Math.sign(goal.x - from[0]) || 1;

  for (let j = 0; j < nEl; j++) {
    const e = el[j];
    for (let i = 0; i < nAz; i++) {
      const a = centre + az[i];
      const k = j * nAz + i;
      const v0 = [Math.cos(a) * speed * Math.cos(e),
                  Math.sin(a) * speed * Math.cos(e),
                  speed * Math.sin(e)];
      let scored = 0;
      let yAt = NaN;
      let zAt = NaN;
      let worst = Infinity;
      let prevX = from[0];
      let prevY = from[1];
      let prevZ = BALL.radius;
      traceFlight([from[0], from[1], BALL.radius], v0, aLat, {
        dt: 0.02,
        maxT: 2.2,
        onStep: (p, _v, t) => {
          // interception, judged the same way as laneClearance
          for (let b = 0; b < blockers.length; b++) {
            const o = blockers[b];
            if (p[2] > (o.up ?? 2.3)) continue;
            const gap = Math.hypot(p[0] - o.p[0], p[1] - o.p[1]) - reachableBy(o, t);
            if (gap < worst) worst = gap;
          }
          // did it cross the goal line this step?
          if ((p[0] - goal.x) * sgn >= 0 && (prevX - goal.x) * sgn < 0) {
            const f = (goal.x - prevX) / ((p[0] - prevX) || 1e-6);
            yAt = prevY + f * (p[1] - prevY);
            zAt = prevZ + f * (p[2] - prevZ);
            scored = (Math.abs(yAt - goal.y) <= half && zAt >= 0 && zAt <= top) ? 1 : 0;
            return false;
          }
          prevX = p[0]; prevY = p[1]; prevZ = p[2];
          return true;
        },
      });
      goalMask[k] = scored;
      crossY[k] = yAt;
      crossZ[k] = zAt;
      const cl = worst === Infinity ? 9 : worst;
      clearArr[k] = cl;
      score[k] = scored ? beatsBlocker(cl) : 0;
      if (scored) {
        nGoal++;
        if (cl > bestClear) { bestClear = cl; bestIdx = k; }
      }
    }
  }

  // The ideal zone: scoring, and further from everybody than anywhere else on
  // the field of directions — "maximally distant from rival players and from
  // the goalkeeper" made concrete. The cut is relative rather than a fixed
  // number of metres, because against an empty goal a fixed threshold swallows
  // the whole field and against a well-set keeper it leaves nothing: there is
  // always a best corner, and that is what the red zone means.
  const ideal = new Uint8Array(nAz * nEl);
  let nIdeal = 0;
  if (nGoal > 0) {
    const cut = bestClear - IDEAL_BAND_M;
    for (let k = 0; k < ideal.length; k++) {
      if (goalMask[k] && clearArr[k] >= cut) { ideal[k] = 1; nIdeal++; }
    }
  }

  return {
    nAz, nEl, az, el, centre, range, speed, aLat,
    goal: goalMask, ideal, clearance: clearArr, score, crossY, crossZ,
    nGoal, nIdeal,
    best: bestIdx >= 0
      ? { index: bestIdx, az: az[bestIdx % nAz], el: el[Math.floor(bestIdx / nAz)],
          clearance: bestClear }
      : null,
  };
}

/**
 * Convolve the field with the player's own dispersion and pick where to aim.
 *
 * This is the whole idea in four lines: a player does not aim at the best cell,
 * they aim at the cell whose NEIGHBOURHOOD is best, weighted by how wide their
 * own error is. A precise striker picks the corner; a wild one picks the
 * middle of the goal, because that is where their spray still goes in.
 *
 * @returns {{az, el, i, j, pGoal, pOnTarget, pIdeal} | null}
 */
export function chooseAim(field, sigma) {
  if (!field || field.nGoal === 0) return null;
  const { nAz, nEl, az, el } = field;
  let bestScore = -1;
  let best = null;
  const dAz = az[1] - az[0];
  const dEl = el[1] - el[0];
  for (let j = 0; j < nEl; j++) {
    for (let i = 0; i < nAz; i++) {
      let acc = 0;
      let accOn = 0;
      let accIdeal = 0;
      let wsum = 0;
      for (let jj = 0; jj < nEl; jj++) {
        const de = (el[jj] - el[j]) / sigma.el;
        if (Math.abs(de) > 3.2) continue;
        for (let ii = 0; ii < nAz; ii++) {
          const da = (az[ii] - az[i]) / sigma.az;
          if (Math.abs(da) > 3.2) continue;
          const w = Math.exp(-0.5 * (da * da + de * de));
          wsum += w;
          const k = jj * nAz + ii;
          acc += w * field.score[k];
          if (field.goal[k]) accOn += w;
          if (field.ideal[k]) accIdeal += w;
        }
      }
      if (wsum <= 0) continue;
      // The objective is the chance of SCORING, not of hitting the target.
      // That single choice is what makes a precise striker pick the corner and
      // a wild one pick the middle: the corner is worth more per cell and the
      // wild player's error takes them out of it.
      const s = acc / wsum;
      if (s > bestScore) {
        bestScore = s;
        best = { az: az[i], el: el[j], i, j,
                 pOnTarget: accOn / wsum, pIdeal: accIdeal / wsum };
      }
    }
  }
  if (!best) return null;
  // The tails the grid does not cover are misses, so scale by the mass inside
  // it. Without this a narrow grid reports a certainty it has not earned.
  const inGrid = windowP(field.az[nAz - 1] + dAz / 2, sigma.az)
               * windowP((field.el[nEl - 1] - field.el[0] + dEl) / 2, sigma.el);
  return {
    az: best.az, el: best.el, i: best.i, j: best.j,
    pGoal: clamp01(bestScore * inGrid),
    pOnTarget: clamp01(best.pOnTarget * inGrid),
    pIdeal: clamp01(best.pIdeal * inGrid),
  };
}

// ---------------------------------------------------------------------------
// reception
//
// The other half of a pass. stage06b measured what arrives at a player — a
// median of 13.2 m/s along the floor — and how often they kept it, over nine
// arrivals, which is far too few to fit anything. So the shape here is stated
// and only its scale is measured: `sim.receive` comes from the player's own
// measured time on the ball, and the three penalties below are the ways a ball
// gets harder to take.

export const RECEPTION = {
  nominalMs: 8.0,        // the speed `receive` is quoted at
  speedTau: 14.0,        // how fast difficulty grows with arrival speed
  headHeight: 1.6,       // above this it is a header, not a touch
  pressWeight: 0.45,
};

/**
 * @param {object} sim
 * @param {{speed: number, height: number}} arrival
 * @param {number} pressure 0..1
 * @returns {number}
 */
export function receptionP(sim, arrival, pressure = 0) {
  const base = sim.receive ?? (0.34 + 0.58 * (sim.control ?? 0.55));
  const over = Math.max(0, (arrival.speed ?? 0) - RECEPTION.nominalMs);
  const fast = Math.exp(-over / RECEPTION.speedTau);
  // A ball at knee height is the awkward one; on the floor and above the head
  // are both easier than the middle.
  const h = arrival.height ?? BALL.radius;
  const air = h <= 0.35 ? 1
            : h >= RECEPTION.headHeight ? 0.72
            : 0.80 + 0.20 * (1 - (h - 0.35) / (RECEPTION.headHeight - 0.35));
  const press = 1 - RECEPTION.pressWeight * pressure * (1 - (sim.press_resist ?? 0.45));
  return clamp01(base * fast * air * press);
}

/**
 * Everything the engine needs to decide one pass: the three techniques, each
 * solved, each scored. Returned sorted, best first.
 *
 * @param {object} ctx {from, to, sim, interceptors, pressure, receiver}
 */
export function passOptions(ctx) {
  const { from, to, sim } = ctx;
  const d = Math.hypot(to[0] - from[0], to[1] - from[1]);
  const out = [];
  const curveMax = sim.curve ?? 0.4;
  // Curl is worth trying only when something is in the way; a straight ball is
  // always the first candidate so a clear lane never gets bent for effect.
  // `ctx.curls === false` skips them entirely, which is what the shortlist
  // pass does: which team-mate to pick does not turn on how you bend it.
  const curls = (ctx.curls !== false && curveMax > 0.15)
    ? [0, curveMax, -curveMax] : [0];
  const priors = ctx.priors || techniquePrior(ctx.mix);
  for (const technique of TECHNIQUES) {
    // A lofted ball under 8 m is a lob to nobody; a ground ball over 35 m
    // never arrives. Both are wasted solves.
    if (technique === 'lofted' && d < 8) continue;
    if (technique === 'ground' && d > 38) continue;
    for (const aLat of curls) {
      const sol = solveLaunch(from, to, technique, { aLat });
      if (!sol || Math.abs(sol.error) > Math.max(1.5, d * 0.12)) continue;
      const { clearance } = laneClearance(from, sol.v, aLat, ctx.interceptors || [],
                                          { horizon: Math.min(3, sol.time + 0.2) });
      const sigma = aimSigma(sim, 'pass', d, ctx.pressure || 0);
      // The receiver's catch window as an angle at the launch point.
      const halfAngle = Math.atan2(ctx.catchRadius ?? 1.5, Math.max(2, d));
      const pAim = windowP(halfAngle, sigma.az);
      const pLane = clamp01(1 / (1 + Math.exp(-(clearance + 0.35) * 1.9)));
      const pCatch = receptionP(ctx.receiverSim || sim, {
        speed: sol.arriveSpeed, height: sol.arriveHeight,
      }, ctx.receiverPressure || 0);
      const p = clamp01(pAim * pLane * pCatch);
      // ← MEASURED  the technique prior, and the player's own propensity to
      // put the ball in the air relative to the population's.
      let prior = priors[technique];
      if (technique !== 'ground' && sim.loft_share != null) {
        prior *= clamp((sim.loft_share / POP_AERIAL_SHARE), 0.35, 2.2);
      }
      out.push({
        technique, aLat, ...sol, clearance,
        pAim, pLane, pCatch, prior: prior,
        p, value: p * prior,
      });
    }
  }
  out.sort((a, b) => b.value - a.value
    || TECHNIQUES.indexOf(a.technique) - TECHNIQUES.indexOf(b.technique)
    || a.aLat - b.aLat);
  return out;
}
