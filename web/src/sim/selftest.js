// node src/sim/selftest.js
//
// The proof that the engine works. Two synthetic squads, twenty simulated
// minutes at a 1/60 fixed step, and the invariants that have to hold no matter
// what the match does:
//
//   1. while the phase is 'open', the ball is on the pitch;
//   2. every out-of-play produces exactly one restart, and play resumes;
//   3. the two possession percentages sum to 100;
//   4. the same seed produces byte-identical event logs;
//   5. no NaN reaches a player position, velocity or the ball;
//   6. a score only ever changes through a validated goal event.
//
// It also unit-tests the Laws in rules.js directly, because some of them (a
// ball tunnelling through the goal, a corner rather than a goal kick, offside
// from a throw-in) are rare enough in twenty minutes that a match alone is not
// evidence.
//
// The profiles below are SYNTHETIC FIXTURES. They exist so the engine can be
// exercised without the pipeline; nothing in the app ever renders them.

import { Match, makeRng, TUNING } from './engine.js';
import {
  BALL, solveLaunch, scoringField, chooseAim, aimSigma, receptionP, traceFlight,
  windowP, TECHNIQUES,
} from './aiming.js';

const BODY = TUNING.bodyRadius * 2;
import {
  LAWS, DEFAULTS, marks, inPlayBounds, checkOutOfPlay, offsideOffence,
  offsideLine, foulCheck, restartSpec,
} from './rules.js';

const MINUTES = 20;
const DT = 1 / 60;
const STEPS = Math.round((MINUTES * 60) / DT);
const PITCH = [105, 68];

// Short periods so twenty minutes covers half time, full time and the
// roll-over into a fresh match. The summary run below uses real 45' halves.
const RULES = { periodLength: 8 * 60, periods: 2, halfTimeBreak: 4, fullTimeBreak: 4 };

// ---------------------------------------------------------------------------
// Fixtures
// ---------------------------------------------------------------------------
const SHAPE = ['GK', 'DF', 'DF', 'DF', 'DF', 'MF', 'MF', 'MF', 'FW', 'FW', 'FW'];

function squad(side, rng) {
  return SHAPE.map((position, i) => {
    const out = position === 'FW' ? 1 : position === 'MF' ? 0.6 : 0.2;
    return {
      id: `TEST-${side.toUpperCase()}${String(i + 1).padStart(2, '0')}`,
      label: `${side.toUpperCase()}${i + 1} · ${position}`,
      position,
      sim: {
        v_max: 6.4 + rng() * 2.6 + out * 0.5,
        a_max: 2.8 + rng() * 1.8,
        d_max: 3.4 + rng() * 2.2,
        endurance: 0.5 + rng() * 0.4,
        pass_acc: 0.64 + rng() * 0.3,
        pass_range: 12 + rng() * 16,
        control: 0.35 + rng() * 0.55,
        vision: 0.25 + rng() * 0.7,
        agility: 0.3 + rng() * 0.65,
        press_resist: 0.25 + rng() * 0.6,
      },
    };
  });
}

const squads = (seed) => {
  const rng = makeRng(seed);
  return { a: squad('a', rng), b: squad('b', rng) };
};

// ---------------------------------------------------------------------------
// Harness
// ---------------------------------------------------------------------------
const fails = [];
const notes = [];
let checks = 0;

function check(ok, msg, extra) {
  checks++;
  if (!ok) fails.push(extra ? `${msg} — ${extra}` : msg);
  return ok;
}

const finite = (v) => Array.isArray(v) && v.every((x) => typeof x === 'number' && Number.isFinite(x));
const near = (a, b, tol = 1e-6) => Math.abs(a - b) <= tol;

function run(seed, rules = RULES) {
  const match = new Match({ squads: squads(7), seed, pitch: PITCH, rules });
  const log = [];
  const byType = Object.create(null);

  let pendingOut = null;
  let restartsResumed = 0;
  // An out-of-play can legitimately fail to produce a restart in exactly two
  // situations: the period (or the match) ends while the restart is being set
  // up, and the run itself ends the same way. Both are counted rather than
  // absorbed by a tolerance, so the pairing check below is exact.
  let restartsCutOff = 0;
  let openBallBreaches = 0;
  let nanBreaches = 0;
  let unexplainedScore = 0;
  let matchRollovers = 0;
  let maxDeadBall = 0;
  let deadSince = null;
  let minSeparation = Infinity;
  let overlaps = 0;
  let maxApex = 0;
  const techniques = { ground: 0, driven: 0, lofted: 0 };
  let curled = 0;

  let prevScore = { a: 0, b: 0 };
  let prevMatch = match.state.matchIndex;

  for (let i = 0; i < STEPS; i++) {
    match.step(DT);
    const s = match.state;
    const events = match.drainEvents();

    for (const e of events) {
      log.push(e);
      byType[e.type] = (byType[e.type] || 0) + 1;

      if (e.detail && e.detail.technique && techniques[e.detail.technique] != null) {
        techniques[e.detail.technique]++;
        if (Math.abs(e.detail.curve || 0) > 0.15) curled++;
      }
      if (e.type === 'out_touchline' || e.type === 'out_goalline') {
        if (pendingOut) fails.push(`two out-of-play events with no restart between them at t=${e.t}`);
        pendingOut = e;
      } else if (e.type === 'throw_in' || e.type === 'corner' || e.type === 'goal_kick') {
        if (!pendingOut) {
          fails.push(`${e.type} taken at t=${e.t} with no out-of-play preceding it`);
        } else {
          const want = pendingOut.detail && pendingOut.detail.restart;
          if (want && want !== e.type)
            fails.push(`out-of-play awarded a ${want} but a ${e.type} was taken at t=${e.t}`);
          pendingOut = null;
          restartsResumed++;
        }
      } else if (e.type === 'goal' || e.type === 'period_end') {
        // A goal ends the passage under Law 10; a period can end while a
        // restart is still being set up.
        if (pendingOut) restartsCutOff++;
        pendingOut = null;
      }
    }

    // (1) the ball is on the pitch whenever the ball is in play
    if (s.phase === 'open' && !inPlayBounds(s.ball.p, PITCH)) {
      openBallBreaches++;
      if (openBallBreaches === 1)
        notes.push(`ball out while open at t=${s.t.toFixed(2)}: [${s.ball.p.map((v) => v.toFixed(2))}]`);
    }

    // (1b) two bodies are never in one place, and the ball does leave the turf
    if (s.ball.p[2] > maxApex) maxApex = s.ball.p[2];
    if (i % 17 === 0) {
      for (let a = 0; a < s.players.length; a++) {
        for (let b = a + 1; b < s.players.length; b++) {
          const d = Math.hypot(s.players[a].p[0] - s.players[b].p[0],
                               s.players[a].p[1] - s.players[b].p[1]);
          if (d < minSeparation) minSeparation = d;
          if (d < BODY - 0.02) overlaps++;
        }
      }
    }

    // (5) no NaN anywhere that matters
    if (!finite(s.ball.p) || !finite(s.ball.v)) nanBreaches++;
    for (const p of s.players) {
      if (!finite(p.p) || !finite(p.v) || !Number.isFinite(p.heading) ||
          !Number.isFinite(p.stamina)) { nanBreaches++; break; }
    }

    // (6) the score only moves on a validated goal, or on a match roll-over
    if (s.matchIndex !== prevMatch) {
      matchRollovers++;
      if (s.score.a !== 0 || s.score.b !== 0) fails.push('a rolled-over match did not start 0-0');
      prevMatch = s.matchIndex;
    } else {
      for (const side of ['a', 'b']) {
        const d = s.score[side] - prevScore[side];
        if (d === 0) continue;
        const goals = events.filter((e) => e.type === 'goal' && e.side === side);
        if (d !== 1 || goals.length !== 1) {
          unexplainedScore++;
          notes.push(`score ${side} moved by ${d} with ${goals.length} goal events at t=${s.t.toFixed(2)}`);
        }
      }
    }
    prevScore = { a: s.score.a, b: s.score.b };

    // play must always resume
    if (s.phase === 'open' || s.phase === 'half_time' || s.phase === 'full_time') {
      if (deadSince != null) { maxDeadBall = Math.max(maxDeadBall, s.t - deadSince); deadSince = null; }
    } else if (deadSince == null) {
      deadSince = s.t;
    }
  }

  if (pendingOut) restartsCutOff++;          // the run stopped mid-restart
  return { match, state: match.state, log, byType, restartsResumed, restartsCutOff,
           minSeparation, overlaps, maxApex, techniques, curled, openBallBreaches,
           nanBreaches, unexplainedScore, matchRollovers, maxDeadBall, pendingOut };
}

// ---------------------------------------------------------------------------
// The Laws, unit-tested directly
// ---------------------------------------------------------------------------
function lawTests() {
  const R = LAWS.ballRadius;
  const m = marks(PITCH);
  const dir = { a: 1, b: -1 };            // a attacks +x, so a defends x = 0
  const out = [];
  const t = (name, ok, extra) => { checks++; if (!ok) fails.push(`law: ${name}${extra ? ` — ${extra}` : ''}`); out.push([name, ok]); };

  // Law 9 — the WHOLE ball must cross the line.
  const partly = checkOutOfPlay(
    { p: [40, -R * 0.5, R], lastTouchSide: 'a' }, { p: [40, 1, R] }, PITCH, { attackDir: dir });
  t('a ball on the line is still in play', partly === null);

  const wholly = checkOutOfPlay(
    { p: [40, -0.4, R], lastTouchSide: 'a' }, { p: [40, 1, R] }, PITCH, { attackDir: dir });
  t('a ball wholly over the touchline is out', wholly && wholly.type === 'throw_in');
  t('the throw-in goes to the other side', wholly && wholly.side === 'b');
  t('the throw-in is taken from where it crossed',
    wholly && near(wholly.spot[1], 0) && near(wholly.spot[0], 40, 1e-9),
    wholly && `[${wholly.spot}]`);

  // Law 10 — a goal, judged where the ball crossed the plane, not where the
  // ball ended up. 30 m/s in one 1/60 step is half a metre; this test jumps the
  // ball 4 m, well past the net, to prove there is no tunnelling.
  const goal = checkOutOfPlay(
    { p: [-3.5, 34, 1.0], lastTouchSide: 'a' }, { p: [0.6, 34, 1.0] }, PITCH, { attackDir: dir });
  t('a ball driven through the goal is a goal', goal && goal.type === 'goal');
  t('the goal is credited to the side attacking that end', goal && goal.side === 'b');

  const wide = checkOutOfPlay(
    { p: [-0.5, 34 + LAWS.goalWidth / 2 + 0.5, 1.0], lastTouchSide: 'b' },
    { p: [1, 34 + LAWS.goalWidth / 2 + 0.3, 1.0] }, PITCH, { attackDir: dir });
  t('outside the post is not a goal', wide && wide.type !== 'goal');
  t('an attacker putting it behind gives a goal kick', wide && wide.type === 'goal_kick' && wide.side === 'a');

  const overBar = checkOutOfPlay(
    { p: [-0.5, 34, LAWS.goalHeight + 0.4] }, { p: [1, 34, LAWS.goalHeight + 0.3] },
    PITCH, { attackDir: dir });
  t('over the bar is not a goal', overBar && overBar.type !== 'goal');

  const corner = checkOutOfPlay(
    { p: [-0.5, 20, 0.4], lastTouchSide: 'a' }, { p: [1, 20, 0.4] }, PITCH, { attackDir: dir });
  t('a defender putting it behind gives a corner', corner && corner.type === 'corner' && corner.side === 'b');
  t('the corner is taken from the nearest corner arc',
    corner && near(corner.spot[0], 0) && near(corner.spot[1], 0), corner && `[${corner.spot}]`);

  // Law 11 — offside.
  const mk = (id, side, x, y) => ({ id, side, position: 'MF', p: [x, y], v: [0, 0] });
  const base = {
    pitch: PITCH, rules: DEFAULTS, phase: 'open', restart: null,
    ball: { p: [60, 34, R] },
    players: [
      mk('A1', 'a', 60, 34),        // the passer
      mk('A2', 'a', 88, 30),        // beyond everyone
      mk('B1', 'b', 86, 20),        // last defender
      mk('B2', 'b', 84, 40),        // second last
      mk('BG', 'b', 100, 34),
    ],
  };
  const off = offsideOffence(base, 'A1', 'A2', 1);
  t('beyond the second-last defender is offside', off && off.playerId === 'A2');
  t('the offence is recorded where the receiver stood', off && near(off.at[0], 88));

  // Law 11 counts opponents from THEIR goal line. Here the defended goal is at
  // x = 105, so the order is BG (100, last), B1 (86, second-last), B2 (84).
  // The line is therefore 86, and "level" means level with 86 — not with the
  // furthest-upfield defender, which is what an earlier version of this test
  // asserted.
  const level = offsideOffence({ ...base, players: [
    mk('A1', 'a', 60, 34), mk('A2', 'a', 86, 30), mk('B1', 'b', 86, 20),
    mk('B2', 'b', 84, 40), mk('BG', 'b', 100, 34)] }, 'A1', 'A2', 1);
  t('level with the second-last defender is onside', level === null);

  const ownHalf = offsideOffence({ ...base, ball: { p: [20, 34, R] }, players: [
    mk('A1', 'a', 10, 34), mk('A2', 'a', 50, 30), mk('B1', 'b', 40, 20),
    mk('B2', 'b', 38, 40), mk('BG', 'b', 100, 34)] }, 'A1', 'A2', 1);
  t('in your own half you cannot be offside', ownHalf === null);

  const behindBall = offsideOffence({ ...base, ball: { p: [92, 34, R] } }, 'A1', 'A2', 1);
  t('behind the ball you cannot be offside', behindBall === null);

  const fromThrow = offsideOffence(
    { ...base, phase: 'throw_in', restart: { type: 'throw_in' } }, 'A1', 'A2', 1);
  t('no offside from a throw-in', fromThrow === null);

  t('the offside line is the second-last defender', near(offsideLine(base, 'a', 1), 86));

  // Law 12 — a foul in your own area is a penalty, from the penalty mark.
  const always = () => 0;               // an rng that always says "yes, a foul"
  const pk = foulCheck(
    { pitch: PITCH, rules: DEFAULTS, attackDir: dir, discipline: {}, players: [] },
    { side: 'a', offenderId: 'A3', victimId: 'B9', at: [8, 30], intensity: 0.5 }, always);
  t('a foul in your own area is a penalty', pk && pk.type === 'penalty');
  t('the penalty is taken from the mark 11 m out',
    pk && near(pk.spot[0], LAWS.penaltyMark) && near(pk.spot[1], 34), pk && `[${pk.spot}]`);
  t('the penalty is awarded to the other side', pk && pk.side === 'b');

  const second = foulCheck(
    { pitch: PITCH, rules: DEFAULTS, attackDir: dir, discipline: { A3: { y: 1, r: 0 } }, players: [] },
    { side: 'a', offenderId: 'A3', victimId: 'B9', at: [50, 30], intensity: 1, speed: 30 }, always);
  t('a second caution is a sending-off', second && second.card === 'r');

  // Laws 13–17 — restart geometry.
  const cs = restartSpec({ type: 'corner', side: 'b', spot: [0, 0] }, PITCH, { attackDir: dir });
  t('opponents retreat 9.15 m at a corner', near(cs.minOpponentDistance, 9.15));
  const fk = restartSpec({ type: 'foul', side: 'b', spot: [40, 20] }, PITCH, { attackDir: dir });
  t('opponents retreat 9.15 m at a free kick', near(fk.minOpponentDistance, 9.15));
  const ti = restartSpec({ type: 'throw_in', side: 'b', spot: [40, 0] }, PITCH, { attackDir: dir });
  t('opponents stand 2 m back at a throw-in', near(ti.minOpponentDistance, 2.0));
  const gk = restartSpec({ type: 'goal_kick', side: 'a' }, PITCH, { attackDir: dir });
  t('opponents leave the penalty area at a goal kick',
    gk.keepOut && near(gk.keepOut.x1, LAWS.penaltyAreaDepth));
  const ko = restartSpec({ type: 'kick_off', side: 'a' }, PITCH, { attackDir: dir });
  t('the kick-off is from the centre spot and the circle is cleared',
    near(ko.spot[0], 52.5) && near(ko.spot[1], 34) && near(ko.minOpponentDistance, 9.15));

  // Law 1 — the goal is the size it is.
  t('the goal is 7.32 m by 2.44 m', near(LAWS.goalWidth, 7.32) && near(LAWS.goalHeight, 2.44));
  t('the penalty area is 16.5 m by 40.32 m',
    near(m.penaltyArea.left.x1, 16.5) && near(m.penaltyArea.left.y1 - m.penaltyArea.left.y0, 40.32));

  return out;
}

// ---------------------------------------------------------------------------
console.log('KINESIS ALPHA — sim selftest');
console.log(`  ${MINUTES} min · dt=${DT.toFixed(5)} · ${STEPS} steps · pitch ${PITCH[0]}×${PITCH[1]} m`);
console.log(`  invariant run: ${RULES.periods}×${RULES.periodLength / 60}' periods, so half time,`);
console.log('  full time and the roll-over into a fresh match all fall inside it\n');

const laws = lawTests();

const t0 = Date.now();
const A = run(1337);
const wall = Date.now() - t0;
const B = run(1337);
const C = run(99);
// A separate run with real 45-minute halves, so the match report below is one
// continuous match rather than a roll-over.
const S = run(2024, { periodLength: 45 * 60, periods: 2 });

const st = S.state;

// --- invariants ------------------------------------------------------------
check(A.openBallBreaches === 0, "ball left the pitch while phase was 'open'", `${A.openBallBreaches} step(s)`);
check(S.openBallBreaches === 0, "ball left the pitch while phase was 'open' (45' run)", `${S.openBallBreaches} step(s)`);
check(A.nanBreaches === 0 && S.nanBreaches === 0, 'NaN reached a position/velocity');

const outs = (A.byType.out_touchline || 0) + (A.byType.out_goalline || 0);
check(outs > 0, 'the ball never went out of play in twenty minutes (nothing was tested)');
check(outs === A.restartsResumed + A.restartsCutOff,
  'out-of-play events and restarts do not pair 1:1',
  `${outs} outs, ${A.restartsResumed} restarts, ${A.restartsCutOff} cut off by a whistle`);

// --- collision, technique and aiming --------------------------------------
check(A.overlaps === 0, 'two players occupied the same space',
  `${A.overlaps} overlapping pairs, closest ${A.minSeparation.toFixed(3)} m`);
check(A.minSeparation > BODY - 0.02, 'players came closer than a body diameter',
  `${A.minSeparation.toFixed(3)} m vs ${BODY.toFixed(2)} m`);
check(A.maxApex > 1.5, 'the ball never left the ground in twenty minutes',
  `highest ${A.maxApex.toFixed(2)} m`);

const techTotal = TECHNIQUES.reduce((a, k) => a + A.techniques[k], 0);
check(techTotal > 50, 'too few passes to judge the technique mix', `${techTotal}`);
const aerial = (A.techniques.driven + A.techniques.lofted) / Math.max(1, techTotal);
// stage06b measured 39% of flights leaving the turf across every clip; the
// simulator is not required to hit that number, only to be in the same sport.
check(aerial > 0.12 && aerial < 0.70, 'the aerial share is not football',
  `${(aerial * 100).toFixed(0)}% off the ground (footage: 39%)`);
check(A.curled > 0, 'no pass was ever curled', `${A.curled} curled`);

// The launch solver puts the ball where it says it will, for every technique
// and over the whole range a footballer uses.
let solveWorst = 0;
let solveMissing = 0;
for (const technique of TECHNIQUES) {
  for (const d of [5, 10, 18, 27, 36]) {
    if (technique === 'lofted' && d < 8) continue;
    if (technique === 'ground' && d > 38) continue;
    const sol = solveLaunch([20, 34], [20 + d, 34], technique, {});
    if (!sol) { solveMissing++; continue; }
    solveWorst = Math.max(solveWorst, Math.abs(sol.error));
  }
}
check(solveMissing === 0, 'the launch solver returned nothing for a valid pass',
  `${solveMissing} case(s)`);
check(solveWorst < 1.5, 'the launch solver misses its target',
  `worst ${solveWorst.toFixed(2)} m`);

// A curled ball actually curls, and the sign is the one the doc string claims.
{
  const straight = solveLaunch([20, 34], [45, 34], 'driven', { aLat: 0 });
  const left = traceFlight([20, 34, BALL.radius], straight.v, 4, { dt: 0.01, maxT: straight.time });
  const right = traceFlight([20, 34, BALL.radius], straight.v, -4, { dt: 0.01, maxT: straight.time });
  check(left.p[1] > 34.5, 'a positive curve does not bend left', `y=${left.p[1].toFixed(2)}`);
  check(right.p[1] < 33.5, 'a negative curve does not bend right', `y=${right.p[1].toFixed(2)}`);
}

// The scoring field: an empty goal from 12 m is nearly all effective zone; the
// same shot with a keeper on his line is not; and the ideal zone is always a
// subset of the effective one.
{
  const goal = { x: 105, y: 34, halfWidth: LAWS.goalWidth / 2, height: LAWS.goalHeight };
  const open = scoringField({ from: [93, 34], goal, blockers: [], speed: 22 });
  const kept = scoringField({
    from: [93, 34], goal, speed: 22,
    blockers: [{ p: [104, 34], reach: 1.9, speed: 2.4, up: 2.6 }],
  });
  check(open.nGoal > 0 && kept.nGoal > 0, 'no launch direction scores from twelve metres');
  let subset = true;
  for (let k = 0; k < kept.ideal.length; k++) if (kept.ideal[k] && !kept.goal[k]) subset = false;
  check(subset, 'the ideal zone is not a subset of the effective zone');
  check(kept.best.clearance <= open.best.clearance,
    'a keeper on the line does not reduce the clearance',
    `${kept.best.clearance.toFixed(2)} vs ${open.best.clearance.toFixed(2)}`);

  // A precise striker aims into the corner; a wild one aims at the goalkeeper,
  // because that is where their spray still goes in. This is the single
  // behaviour the whole aiming model exists to produce.
  const sharp = chooseAim(kept, { az: 0.03, el: 0.03 });
  const wild = chooseAim(kept, { az: 0.20, el: 0.20 });
  check(Math.abs(sharp.az) > Math.abs(wild.az) + 0.02,
    'a precise striker does not aim wider than a wild one',
    `sharp ${sharp.az.toFixed(3)} vs wild ${wild.az.toFixed(3)}`);
  check(sharp.pGoal > wild.pGoal, 'accuracy does not raise the conversion',
    `${sharp.pGoal.toFixed(3)} vs ${wild.pGoal.toFixed(3)}`);
  check(sharp.pGoal <= sharp.pOnTarget + 1e-9,
    'scoring is reported as more likely than hitting the target');
}

// Dispersion grows with distance and with pressure, and a shot is looser than
// a pass — all three are claims the aiming model makes in prose.
{
  const sim = { aim_sigma: 0.08, press_resist: 0.4 };
  const near5 = aimSigma(sim, 'pass', 6, 0).az;
  const far = aimSigma(sim, 'pass', 30, 0).az;
  const pressed = aimSigma(sim, 'pass', 30, 1).az;
  const shot = aimSigma(sim, 'shot', 30, 0).az;
  check(far > near5, 'dispersion does not grow with distance');
  check(pressed > far, 'pressure does not widen the aim');
  check(shot > far, 'a shot is not looser than a pass');
  check(windowP(0.1, 0.05) > 0.9 && windowP(0.01, 0.5) < 0.05,
    'the aim window integral is wrong');
}

// Reception: a ball is harder to take the faster and the higher it arrives,
// and harder still under pressure.
{
  const sim = { receive: 0.7, control: 0.6, press_resist: 0.4 };
  const easy = receptionP(sim, { speed: 6, height: 0.11 }, 0);
  const fast = receptionP(sim, { speed: 22, height: 0.11 }, 0);
  const high = receptionP(sim, { speed: 6, height: 1.9 }, 0);
  const marked = receptionP(sim, { speed: 6, height: 0.11 }, 1);
  check(fast < easy, 'a fast ball is not harder to control');
  check(high < easy, 'a dropping ball is not harder to control');
  check(marked < easy, 'pressure does not make control harder');
  check(easy <= 1 && fast >= 0, 'reception probability left [0, 1]');
}

const poss = st.stats.a.possession + st.stats.b.possession;
check(Math.abs(poss - 100) < 0.05, 'possession does not sum to 100', poss.toFixed(4));

const logA = JSON.stringify(A.log);
const logB = JSON.stringify(B.log);
check(logA === logB, 'the same seed produced a different event log',
  `${A.log.length} vs ${B.log.length} events`);
check(logA !== JSON.stringify(C.log), 'a different seed produced an identical log');

check(A.unexplainedScore === 0 && S.unexplainedScore === 0,
  'the score changed without a validated goal event');
check(A.maxDeadBall < 40, 'play stalled at a dead ball', `${A.maxDeadBall.toFixed(1)} s`);
check((A.byType.pass || 0) > 200, 'the match barely played', `${A.byType.pass || 0} passes`);
check(A.matchRollovers >= 1, 'full time did not roll over into a new match');
check(Object.keys(st.perPlayer).length <= 96, 'perPlayer grew without bound');
check(st.recent.length <= 64, 'internal history grew without bound', `${st.recent.length}`);
check(A.match.drainEvents().length === 0, 'drainEvents did not clear the queue');

for (const p of st.players) {
  if (!check(p.stamina >= 0 && p.stamina <= 1, `stamina out of range for ${p.id}`, String(p.stamina))) break;
  if (!check(p.p[0] > -6 && p.p[0] < PITCH[0] + 6 && p.p[1] > -6 && p.p[1] < PITCH[1] + 6,
             `${p.id} left the stadium`, `[${p.p.map((v) => v.toFixed(1))}]`)) break;
  const st2 = st.perPlayer[p.id];
  if (!check(st2 && st2.topSpeed <= p.sim.v_max + 1e-6,
             `${p.id} exceeded their measured top speed`,
             st2 && `${st2.topSpeed.toFixed(2)} > ${p.sim.v_max.toFixed(2)}`)) break;
}

// --- summary ---------------------------------------------------------------
const pad = (s2, n) => String(s2).padEnd(n);
const num = (v, n = 8, d = 1) => String(typeof v === 'number' ? v.toFixed(d) : v).padStart(n);

console.log('  match report — one continuous match, 20 of 90 minutes played');
console.log(`    score            ${st.score.a}–${st.score.b}   (period ${st.period}, ${Math.floor(st.periodClock / 60)}′, phase ${st.phase})`);
console.log(`    wall time        ${wall} ms for ${MINUTES} min of football (${(MINUTES * 60000 / Math.max(1, wall)).toFixed(0)}× real time)\n`);

console.log('    team' + ' '.repeat(13) + '        a        b     per 90 (real)');
const rows = [
  ['possession %', 'possession', 1, '50'], ['passes', 'passes', 0, '450-600 ea'],
  ['pass accuracy %', 'passAccuracy', 1, '76-84'], ['shots', 'shots', 0, '11-15 ea'],
  ['on target', 'shotsOnTarget', 0, '4-5 ea'], ['xG', 'xg', 2, '1.3 ea'],
  ['goals', 'goals', 0, '1.3 ea'], ['saves', 'saves', 0, '3 ea'],
  ['corners', 'corners', 0, '5 ea'], ['throw-ins', 'throwIns', 0, '20 ea'],
  ['goal kicks', 'goalKicks', 0, '8 ea'], ['free kicks', 'freeKicks', 0, '11 ea'],
  ['offsides', 'offsides', 0, '2 ea'], ['fouls', 'fouls', 0, '11 ea'],
  ['yellow / red', null, 0, '2 / 0.2'], ['tackles', 'tackles', 0, '17 ea'],
  ['interceptions', 'interceptions', 0, '—'], ['distance km', 'distance', 2, '10-12 ea'],
];
for (const [label, key, d, real] of rows) {
  if (key === null) {
    console.log(`    ${pad(label, 17)}${num(`${st.stats.a.yellows}/${st.stats.a.reds}`, 9)}${num(`${st.stats.b.yellows}/${st.stats.b.reds}`, 9)}     ${real}`);
    continue;
  }
  const f = key === 'distance' ? (v) => v / 1000 : (v) => v;
  console.log(`    ${pad(label, 17)}${num(f(st.stats.a[key]), 9, d)}${num(f(st.stats.b[key]), 9, d)}     ${real}`);
}

console.log('\n  events (20 min)');
let line = '   ';
for (const k of Object.keys(S.byType).sort()) {
  const cell = ` ${k}=${S.byType[k]}`;
  if (line.length + cell.length > 76) { console.log(line); line = '   '; }
  line += cell;
}
if (line.trim()) console.log(line);
console.log(`    ${S.log.length} events, drained every step; queue capped at 512, history at 64`);

console.log('\n  players — measured ceilings against what the match asked of them');
const table = st.players
  .map((p) => ({ p, s: st.perPlayer[p.id] || {} }))
  .sort((u, v) => (v.s.distance || 0) - (u.s.distance || 0))
  .slice(0, 6);
console.log(`    ${pad('id', 12)}${pad('duty', 13)}${'v_max'.padStart(7)}${'top'.padStart(7)}` +
            `${'km'.padStart(7)}${'stam'.padStart(7)}${'pass_acc'.padStart(9)}${'passes'.padStart(9)}`);
for (const { p, s: ps } of table) {
  console.log(`    ${pad(p.id, 12)}${pad(p.role, 13)}${num(p.sim.v_max, 7, 2)}${num(ps.topSpeed, 7, 2)}` +
              `${num((ps.distance || 0) / 1000, 7, 2)}${num(p.stamina, 7, 2)}${num(p.sim.pass_acc, 9, 2)}` +
              `${String(`${ps.completed || 0}/${ps.passes || 0}`).padStart(9)}`);
}

console.log('\n  laws of the game');
for (const [name, ok] of laws) console.log(`    ${ok ? 'PASS' : 'FAIL'}  ${name}`);

console.log('\n  engine invariants');
const lines = [
  ['ball in bounds while open', A.openBallBreaches === 0 && S.openBallBreaches === 0, `${STEPS * 2} steps checked`],
  ['out of play → one restart', outs === A.restartsResumed + A.restartsCutOff,
   `${outs} outs, ${A.restartsResumed} restarts, ${A.restartsCutOff} cut off by a whistle`],
  ['play always resumes', A.maxDeadBall < 40, `longest dead ball ${A.maxDeadBall.toFixed(1)} s`],
  ['possession sums to 100', Math.abs(poss - 100) < 0.05, poss.toFixed(2)],
  ['same seed, same log', logA === logB, `${A.log.length} events, ${logA.length} bytes`],
  ['different seed, different log', logA !== JSON.stringify(C.log), `${C.log.length} events`],
  ['no NaN in any position', A.nanBreaches === 0 && S.nanBreaches === 0, ''],
  ['goals only via goal events', A.unexplainedScore === 0 && S.unexplainedScore === 0,
   `${st.stats.a.goals + st.stats.b.goals} goals`],
  ['nobody beats their v_max', !fails.some((f) => f.includes('top speed')), 'measured ceiling holds'],
  ['periods roll over', A.matchRollovers >= 1, `${A.matchRollovers} full-time roll-over(s)`],
  ['history is capped', st.recent.length <= 64, `${st.recent.length} kept`],
  ['nobody walks through anybody', A.overlaps === 0,
   `closest ${A.minSeparation.toFixed(3)} m of ${BODY.toFixed(2)} m`],
  ['the ball leaves the ground', A.maxApex > 1.5, `highest ${A.maxApex.toFixed(2)} m`],
  ['technique mix', techTotal > 50,
   `${A.techniques.ground}/${A.techniques.driven}/${A.techniques.lofted} ` +
   `ground/driven/lofted, ${(aerial * 100).toFixed(0)}% aerial (footage 39%)`],
];
for (const [label, ok, extra] of lines)
  console.log(`    ${ok ? 'PASS' : 'FAIL'}  ${pad(label, 32)}${extra}`);

if (notes.length) {
  console.log('\n  notes');
  for (const n of notes.slice(0, 6)) console.log(`    ${n}`);
}

console.log(`\n  ${fails.length ? 'FAILED' : 'OK'} — ${checks} checks, ${fails.length} failure(s)`);
for (const f of fails.slice(0, 12)) console.log(`    ✗ ${f}`);
process.exit(fails.length ? 1 : 0);
