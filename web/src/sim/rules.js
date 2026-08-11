// The Laws of the Game as pure functions over a state snapshot.
//
// Nothing in this file holds mutable state, touches the DOM, three.js or
// Rapier, or reads a clock. It is the single place the real numbers live —
// the engine, the pitch renderer and the tests all read them from here, so a
// drawn line and a judged decision can never disagree.
//
// Coordinates are the pipeline's: x 0..L along the length, y 0..W across the
// width, origin at a corner, metres. z is height above the turf, and the ball
// coordinate is the ball's *centre* (so a ball at rest sits at z = radius).

// ---------------------------------------------------------------------------
// Law 1, 2, 10 — the measured furniture of a pitch. These are the actual
// numbers, not a scaled approximation.
// ---------------------------------------------------------------------------
export const LAWS = Object.freeze({
  ballRadius: 0.11,        // Law 2: circumference 68–70 cm → r ≈ 0.109 m
  goalWidth: 7.32,         // Law 1: 8 yd between the inside of the posts
  goalHeight: 2.44,        // Law 1: 8 ft to the lower edge of the crossbar
  postRadius: 0.06,        // Law 1: posts no more than 12 cm

  penaltyMark: 11.0,       // Law 1: 11 m from the midpoint between the posts
  penaltyAreaDepth: 16.5,  // Law 1: 16.5 m from the goal line
  penaltyAreaWidth: 40.32, // Law 1: 16.5 m either side of the goalposts
  goalAreaDepth: 5.5,
  goalAreaWidth: 18.32,
  penaltyArcRadius: 9.15,

  centreCircle: 9.15,      // Law 1: 9.15 m radius
  cornerArc: 1.0,          // Law 1: 1 m quadrant

  retreat: 9.15,           // Laws 13/17: 9.15 m at free kicks, corners, kick-off
  throwInRetreat: 2.0,     // Law 15: opponents no nearer than 2 m
  keeperSeconds: 6.0,      // Law 12: a keeper may not control the ball longer
});

// Match-law knobs. `Match` merges caller overrides on top of this object; a
// scene that wants ten-minute halves changes `periodLength`, not the engine.
export const DEFAULTS = Object.freeze({
  periodLength: 45 * 60,   // seconds per period
  periods: 2,
  offside: true,
  fouls: true,
  cards: true,

  // Dead-ball delays, in seconds of match time: how long after the award the
  // ball may be put back into play. The engine also waits for the taker to
  // reach the spot, up to `restartTimeout`.
  throwInDelay: 2.0,
  cornerDelay: 3.0,
  goalKickDelay: 3.5,
  freeKickDelay: 3.0,
  penaltyDelay: 6.0,
  kickoffDelay: 2.5,
  restartTimeout: 8.0,

  goalCelebration: 6.0,
  halfTimeBreak: 15.0,     // wall-clock seconds of the break, not 15 minutes
  fullTimeBreak: 20.0,

  foulRate: 1.0,           // scales the challenge → foul probability
  cardStrictness: 1.0,     // scales the card ladder
});

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);

/**
 * Every marking derived from the pitch dimensions, keyed by which goal line it
 * belongs to ('left' = x 0, 'right' = x L). Sides swap ends at half time, so
 * nothing here is keyed by team.
 */
export function marks(pitch = [105, 68]) {
  const [L, W] = pitch;
  const cy = W / 2;
  const half = LAWS.goalWidth / 2;
  const pad = LAWS.penaltyAreaWidth / 2;
  const gad = LAWS.goalAreaWidth / 2;
  return {
    length: L,
    width: W,
    centre: [L / 2, cy],
    goalMouth: { yMin: cy - half, yMax: cy + half, half, height: LAWS.goalHeight },
    goalLineX: { left: 0, right: L },
    penaltyArea: {
      left: { x0: 0, x1: LAWS.penaltyAreaDepth, y0: cy - pad, y1: cy + pad },
      right: { x0: L - LAWS.penaltyAreaDepth, x1: L, y0: cy - pad, y1: cy + pad },
    },
    goalArea: {
      left: { x0: 0, x1: LAWS.goalAreaDepth, y0: cy - gad, y1: cy + gad },
      right: { x0: L - LAWS.goalAreaDepth, x1: L, y0: cy - gad, y1: cy + gad },
    },
    penaltySpot: {
      left: [LAWS.penaltyMark, cy],
      right: [L - LAWS.penaltyMark, cy],
    },
    corners: [[0, 0], [0, W], [L, 0], [L, W]],
  };
}

export const inArea = (p, r) =>
  p[0] >= r.x0 && p[0] <= r.x1 && p[1] >= r.y0 && p[1] <= r.y1;

/** Which end a side defends, given its attacking direction along x. */
export const ownGoalLine = (dir) => (dir > 0 ? 'left' : 'right');
export const targetGoalLine = (dir) => (dir > 0 ? 'right' : 'left');

/** True while any part of the ball is still on or over the field of play. */
export function inPlayBounds(p, pitch = [105, 68]) {
  const [L, W] = pitch;
  const R = LAWS.ballRadius;
  return p[0] > -R && p[0] < L + R && p[1] > -R && p[1] < W + R;
}

// ---------------------------------------------------------------------------
// Law 9 (ball in and out of play) and Law 10 (the goal).
// ---------------------------------------------------------------------------
/**
 * @param {{p:[number,number,number], lastTouchSide:?('a'|'b'), lastTouchId:?string}} ball
 * @param {{p:[number,number,number]}|null} prevBall  position one step ago
 * @param {[number,number]} pitch
 * @param {{attackDir?:{a:number,b:number}}} opts
 * @returns {null|{type:'throw_in'|'corner'|'goal_kick'|'goal', side:'a'|'b',
 *                 spot:[number,number], line:string, at:[number,number,number]}}
 *
 * The test runs against the segment prevBall→ball, so a 30 m/s shot cannot
 * tunnel through the goal line between two frames. Two separate parameters
 * matter and they are not the same instant:
 *   sOut  — where the ball is *wholly* over the line (Law 9: only then is it
 *           out of play), which decides whether an event happened at all;
 *   sLine — where the ball's centre crosses the line itself, which is the
 *           throw-in spot and the instant at which the goal mouth is judged.
 */
export function checkOutOfPlay(ball, prevBall, pitch = [105, 68], opts = {}) {
  if (!ball || !ball.p) return null;
  const [L, W] = pitch;
  const R = LAWS.ballRadius;
  const p1 = ball.p;
  const p0 = (prevBall && prevBall.p) || p1;
  const dir = opts.attackDir || { a: 1, b: -1 };

  // A straight segment enters a half-space only if one of its endpoints is in
  // it, so endpoint tests are exact here — no sub-stepping needed.
  const hits = [];
  const consider = (axis, thr, sign, line) => {
    const a0 = p0[axis];
    const a1 = p1[axis];
    const out1 = sign < 0 ? a1 <= thr : a1 >= thr;
    if (!out1) return;
    const out0 = sign < 0 ? a0 <= thr : a0 >= thr;
    const d = a1 - a0;
    hits.push({ s: out0 ? 0 : clamp01(d === 0 ? 0 : (thr - a0) / d), axis, line });
  };
  consider(1, -R, -1, 'y0');
  consider(1, W + R, +1, 'yW');
  consider(0, -R, -1, 'x0');
  consider(0, L + R, +1, 'xL');
  if (!hits.length) return null;

  // Earliest crossing wins; the line name breaks ties so the result never
  // depends on array order.
  hits.sort((u, v) => u.s - v.s || (u.line < v.line ? -1 : u.line > v.line ? 1 : 0));
  const hit = hits[0];
  const lineCoord = hit.line === 'yW' ? W : hit.line === 'xL' ? L : 0;
  const a0 = p0[hit.axis];
  const a1 = p1[hit.axis];
  const sLine = clamp01(a1 === a0 ? 0 : (lineCoord - a0) / (a1 - a0));
  const at = [
    p0[0] + (p1[0] - p0[0]) * sLine,
    p0[1] + (p1[1] - p0[1]) * sLine,
    (p0[2] ?? 0) + ((p1[2] ?? 0) - (p0[2] ?? 0)) * sLine,
  ];

  const last = ball.lastTouchSide;
  const other = (s) => (s === 'a' ? 'b' : 'a');

  if (hit.axis === 1) {
    // Law 15 — throw-in, taken from where the ball crossed the touchline, to
    // the opponents of whoever touched it last.
    return {
      type: 'throw_in',
      side: last ? other(last) : 'a',
      spot: [clamp(at[0], 0, L), hit.line === 'yW' ? W : 0],
      line: hit.line,
      at,
    };
  }

  // Goal line. Who attacks this end?
  const goalLine = hit.line === 'xL' ? 'right' : 'left';
  const attackers = (goalLine === 'right')
    ? (dir.a > 0 ? 'a' : 'b')
    : (dir.a < 0 ? 'a' : 'b');
  const defenders = other(attackers);

  // Law 10 — a goal is scored when the whole ball passes over the goal line
  // between the posts and under the crossbar. Judged at the plane of the line:
  // testing the endpoint would miss a ball already in the net.
  const cy = W / 2;
  const half = LAWS.goalWidth / 2;
  const inMouth = Math.abs(at[1] - cy) <= half &&
                  at[2] >= -R && at[2] <= LAWS.goalHeight;
  if (inMouth) {
    // The scoring side is the side attacking this end, whoever touched it last
    // — an own goal is still a goal.
    return { type: 'goal', side: attackers, spot: [...marks(pitch).centre], line: hit.line, at };
  }

  if (last === defenders) {
    // Law 17 — last touched by a defender over their own goal line: corner.
    return {
      type: 'corner',
      side: attackers,
      spot: [goalLine === 'right' ? L : 0, at[1] >= cy ? W : 0],
      line: hit.line,
      at,
    };
  }
  // Law 16 — otherwise a goal kick to the side defending this end.
  return {
    type: 'goal_kick',
    side: defenders,
    spot: goalKickSpot(goalLine, at[1] >= cy ? +1 : -1, pitch),
    line: hit.line,
    at,
  };
}

function goalKickSpot(goalLine, ySign, pitch) {
  const m = marks(pitch);
  const area = m.goalArea[goalLine];
  // Law 16 allows anywhere in the goal area; keepers take it from the side the
  // ball left, so the walk is short.
  const x = goalLine === 'right' ? area.x0 + 0.4 : area.x1 - 0.4;
  return [x, m.centre[1] + ySign * (LAWS.goalAreaWidth / 2 - 1.2)];
}

// ---------------------------------------------------------------------------
// Law 11 — offside.
// ---------------------------------------------------------------------------
/**
 * x of the second-last opponent for a side attacking in `attackDir`. This is
 * the line a run has to stay behind; the UI draws it, the engine times runs
 * against it. Returns null when there are fewer than two opponents.
 */
export function offsideLine(state, attackingSide, attackDir) {
  const adv = [];
  for (const q of state.players) {
    if (q.side === attackingSide) continue;
    adv.push(q.p[0] * attackDir);
  }
  if (adv.length < 2) return null;
  adv.sort((u, v) => v - u);
  return adv[1] * attackDir;
}

const LEVEL_TOL = 0.10;   // "level with" is onside; 10 cm of slack for float noise

/**
 * Judged at the moment the ball is played — the caller passes the state
 * snapshot from exactly that step.
 *
 * Only the intended receiver is judged. That is the "interfering with play"
 * clause: a player standing in an offside position who is not played to has
 * committed no offence, so the engine never flags them.
 *
 * @returns {null|{playerId:string, at:[number,number]}}
 */
export function offsideOffence(state, passerId, receiverId, attackDir) {
  if (!state || state.rules?.offside === false) return null;
  if (passerId === receiverId) return null;

  // Law 11 — no offence direct from a throw-in, corner kick or goal kick. The
  // ball is played out of one of those while the phase is still the restart,
  // which is exactly the exemption we want.
  const rt = state.restart?.type || state.phase;
  if (rt === 'throw_in' || rt === 'corner' || rt === 'goal_kick') return null;

  let passer = null;
  let receiver = null;
  for (const q of state.players) {
    if (q.id === passerId) passer = q;
    else if (q.id === receiverId) receiver = q;
  }
  if (!passer || !receiver || passer.side !== receiver.side) return null;

  const L = (state.pitch || [105, 68])[0];
  const adv = (x) => x * attackDir;                     // metres gained toward the goal
  const halfway = adv(L / 2);

  // In their own half: never offside.
  if (adv(receiver.p[0]) <= halfway + LEVEL_TOL) return null;
  // Not ahead of the ball at the moment it is played: never offside.
  if (adv(receiver.p[0]) <= adv(state.ball.p[0]) + LEVEL_TOL) return null;

  const line = offsideLine(state, receiver.side, attackDir);
  if (line == null) return null;
  if (adv(receiver.p[0]) <= adv(line) + LEVEL_TOL) return null;

  return { playerId: receiver.id, at: [receiver.p[0], receiver.p[1]] };
}

// ---------------------------------------------------------------------------
// Law 12 — fouls, and the card ladder.
// ---------------------------------------------------------------------------
/**
 * @param {object} state    live match state (needs players, pitch, attackDir,
 *                          discipline, rules)
 * @param {object} challenge {side, offenderId, victimId, at:[x,y], intensity,
 *                            speed, ballWon, dogso, tactical}
 *                 `side` is the *offending* side; `intensity` 0..1 is how late
 *                 and how fast the challenge was.
 * @param {function():number} rng
 * @returns {null|{type:'foul'|'penalty', side, spot, offenderId, victimId,
 *                 card:null|'y'|'r', reason:string}}
 *          `side` on the result is the side *awarded* the kick.
 */
export function foulCheck(state, challenge, rng) {
  if (!challenge || state?.rules?.fouls === false) return null;
  const c = challenge;
  const intensity = clamp(c.intensity ?? 0.4, 0, 1);
  const rate = state?.rules?.foulRate ?? 1;

  // Winning the ball first is most of the difference between a tackle and a
  // foul; a late, fast challenge is most of the rest. Calibrated so a match
  // produces something like the 20–25 fouls a real one does, not a brawl.
  const base = (c.ballWon ? 0.02 : 0.09) + intensity * 0.20;
  if (rng() >= clamp(base * rate, 0, 0.97)) return null;

  const pitch = state.pitch || [105, 68];
  const m = marks(pitch);
  const dir = (state.attackDir || { a: 1, b: -1 })[c.side];
  const own = ownGoalLine(dir);                        // the area the offender defends
  const at = [clamp(c.at[0], 0, m.length), clamp(c.at[1], 0, m.width)];
  const penalty = inArea(at, m.penaltyArea[own]);

  const awarded = c.side === 'a' ? 'b' : 'a';
  const strict = state?.rules?.cardStrictness ?? 1;
  const severity = intensity + Math.min(0.25, (c.speed || 0) / 40);
  const prior = state.discipline?.[c.offenderId] || { y: 0, r: 0 };

  // Most fouls are careless and go unpunished by a card. A caution needs a
  // genuinely reckless challenge; a sending-off needs excessive force, a DOGSO
  // or a second caution.
  let card = null;
  let reason = 'careless';
  if (severity * strict > 0.98) { card = 'r'; reason = 'serious foul play'; }
  else if (c.dogso && !penalty) { card = 'r'; reason = 'denying an obvious goal-scoring opportunity'; }
  else if (c.dogso && penalty) { card = 'y'; reason = 'DOGSO in the penalty area'; }
  else if (severity * strict > 0.62) { card = 'y'; reason = 'reckless'; }
  else if (c.tactical && rng() < 0.30 * strict) { card = 'y'; reason = 'stopping a promising attack'; }
  if (state?.rules?.cards === false) card = null;
  // Two cautions in one match is a sending-off.
  if (card === 'y' && prior.y >= 1) { card = 'r'; reason = 'second caution'; }

  return {
    type: penalty ? 'penalty' : 'foul',
    side: awarded,
    spot: penalty ? [...m.penaltySpot[own]] : at,
    offenderId: c.offenderId,
    victimId: c.victimId ?? null,
    card,
    reason,
  };
}

// ---------------------------------------------------------------------------
// Restarts — where the ball goes, who may take it, how far the opponents go.
// ---------------------------------------------------------------------------
/**
 * @param {object} outcome  {type, side, spot?} from checkOutOfPlay/foulCheck,
 *                          or {type:'kick_off', side} after a goal or at the
 *                          start of a period.
 * @returns {{phase, type, side, spot:[number,number], minOpponentDistance,
 *            keepOut:null|object, takerFilter:object, delay:number,
 *            behindBall:boolean}}
 *
 * `keepOut` is an extra region opponents must also vacate; `takerFilter`
 * describes who takes it in terms the engine can execute:
 *   {position?: 'GK', exclude?: ['GK'], prefer: 'nearest'|'wide'|'shooter'|'penalty'|'midfield'}
 */
export function restartSpec(outcome, pitch = [105, 68], opts = {}) {
  const m = marks(pitch);
  const rules = { ...DEFAULTS, ...(opts.rules || {}) };
  const dirOf = opts.attackDir || { a: 1, b: -1 };
  const type = outcome.type;
  const side = outcome.side;

  switch (type) {
    case 'throw_in': {
      // Law 15 — from the point where it crossed, feet on or behind the line.
      const spot = [clamp(outcome.spot[0], 0, m.length),
                    outcome.spot[1] >= m.width / 2 ? m.width : 0];
      return {
        phase: 'throw_in', type, side, spot,
        minOpponentDistance: LAWS.throwInRetreat,
        keepOut: null,
        takerFilter: { exclude: ['GK'], prefer: 'nearest' },
        delay: rules.throwInDelay,
        behindBall: false,
      };
    }
    case 'corner': {
      // Law 17 — from within the corner arc; opponents 9.15 m away.
      const spot = [outcome.spot[0], outcome.spot[1]];
      return {
        phase: 'corner', type, side, spot,
        minOpponentDistance: LAWS.retreat,
        keepOut: null,
        takerFilter: { exclude: ['GK'], prefer: 'wide' },
        delay: rules.cornerDelay,
        behindBall: false,
      };
    }
    case 'goal_kick': {
      // Law 16 — from anywhere in the goal area; opponents must be outside the
      // penalty area until the ball is in play (they may enter once it is).
      const dir = dirOf[side];
      const end = ownGoalLine(dir);
      const spot = outcome.spot || goalKickSpot(end, 1, pitch);
      return {
        phase: 'goal_kick', type, side, spot,
        minOpponentDistance: LAWS.retreat,
        keepOut: m.penaltyArea[end],
        takerFilter: { position: 'GK', prefer: 'nearest' },
        delay: rules.goalKickDelay,
        behindBall: false,
      };
    }
    case 'foul':
    case 'free_kick': {
      const spot = [clamp(outcome.spot[0], 0.5, m.length - 0.5),
                    clamp(outcome.spot[1], 0.5, m.width - 0.5)];
      const dir = dirOf[side];
      const goal = m.goalLineX[targetGoalLine(dir)];
      const shootable = Math.abs(goal - spot[0]) < 30;
      return {
        phase: 'free_kick', type: 'free_kick', side, spot,
        minOpponentDistance: LAWS.retreat,
        keepOut: null,
        takerFilter: { exclude: ['GK'], prefer: shootable ? 'shooter' : 'nearest' },
        delay: rules.freeKickDelay,
        behindBall: false,
      };
    }
    case 'penalty': {
      // Law 14 — from the penalty mark; everyone but taker and keeper outside
      // the area, outside the arc and behind the ball.
      const dir = dirOf[side];
      const end = targetGoalLine(dir);
      return {
        phase: 'penalty', type, side,
        spot: [...m.penaltySpot[end]],
        minOpponentDistance: LAWS.penaltyArcRadius,
        keepOut: m.penaltyArea[end],
        takerFilter: { exclude: ['GK'], prefer: 'penalty' },
        delay: rules.penaltyDelay,
        behindBall: true,
      };
    }
    case 'goal':
    case 'kick_off':
    default: {
      // Law 8 — opponents outside the centre circle and in their own half.
      return {
        phase: 'kickoff', type: 'kick_off', side,
        spot: [...m.centre],
        minOpponentDistance: LAWS.centreCircle,
        keepOut: null,
        takerFilter: { exclude: ['GK'], prefer: 'midfield' },
        delay: rules.kickoffDelay,
        behindBall: false,
      };
    }
  }
}
