// node src/sim/technique.probe.mjs
//
// What the match actually looks like, counted rather than asserted. Written
// because "players never pass through the air and never shoot" is a claim
// about frequencies, and frequencies are the one thing a unit test is bad at.
//
//   SEEDS=1,2,3   MINUTES=90   REAL=1 (use the priced book rather than clones)
//
// Reports, per 90 minutes: passes by technique, shots, goals, the ball's flight
// envelope, and the closest two players ever get to each other — which is the
// collision check, since two chess pieces at 0.3 m are one piece.
import { readFileSync } from 'node:fs';
import { Match, TUNING } from './engine.js';

const BODY = TUNING.bodyRadius * 2;   // two players touching, shoulder to shoulder

const MIN = Number(process.env.MINUTES || 90);
const SEEDS = (process.env.SEEDS || '1,2,3').split(',').map(Number);
const REAL = process.env.REAL !== '0';
const DT = 1 / 60;
const STEPS = Math.round((MIN * 60) / DT);

const BOOK = REAL
  ? JSON.parse(readFileSync(new URL('../../public/data/players.json', import.meta.url)))
      .players.filter((q) => q.sim && q.sim.v_max)
  : null;
const SHAPE = ['GK', 'DF', 'DF', 'DF', 'DF', 'MF', 'MF', 'MF', 'FW', 'FW', 'FW'];
const WANT = { GK: 1, DF: 4, MF: 3, FW: 3 };

function squad(side) {
  if (!BOOK) {
    return SHAPE.map((position, i) => ({
      id: `${side}${i + 1}`, label: `${side}${i + 1}`, position,
      sim: { v_max: 7.2, a_max: 3.6, d_max: 4.2, endurance: 0.6, pass_acc: 0.8,
             pass_range: 15, control: 0.55, vision: 0.5, agility: 0.5,
             press_resist: 0.45 },
    }));
  }
  const off = side === 'A' ? 0 : 1;
  const out = [];
  for (const [pos, n] of Object.entries(WANT)) {
    const pool = BOOK.filter((q) => q.position === pos);
    for (let i = 0; i < n; i++) {
      const q = pool[(i * 2 + off) % Math.max(1, pool.length)] || BOOK[0];
      out.push({ id: `${side}-${pos}${i}`, label: q.label, position: pos, sim: q.sim });
    }
  }
  return out;
}

const agg = {
  pass: 0, ground: 0, driven: 0, lofted: 0, complete: 0,
  shot: 0, onTarget: 0, goal: 0, save: 0, receiveFail: 0,
  apexSum: 0, apexN: 0, maxApex: 0, airborneSteps: 0, steps: 0,
  minSep: Infinity, overlapSamples: 0, samples: 0, xg: 0,
};

for (const seed of SEEDS) {
  const match = new Match({
    squads: { a: squad('A'), b: squad('B') },
    seed, pitch: [105, 68], rules: { periodLength: (MIN / 2) * 60 },
  });
  let flightApex = 0;
  let inFlight = false;
  for (let i = 0; i < STEPS; i++) {
    match.step(DT);
    const s = match.state;
    agg.steps++;
    if (s.ball.p[2] > 0.35) { agg.airborneSteps++; }
    if (s.ball.ownerId == null) {
      inFlight = true;
      if (s.ball.p[2] > flightApex) flightApex = s.ball.p[2];
    } else if (inFlight) {
      inFlight = false;
      if (flightApex > 0.2) {
        agg.apexSum += flightApex; agg.apexN++;
        if (flightApex > agg.maxApex) agg.maxApex = flightApex;
      }
      flightApex = 0;
    }
    for (const e of match.drainEvents()) {
      if (e.type === 'pass' || e.type === 'corner' || e.type === 'goal_kick' ||
          e.type === 'throw_in' || e.type === 'free_kick' || e.type === 'kick_off') {
        if (e.detail && e.detail.technique) {
          agg.pass++;
          agg[e.detail.technique] = (agg[e.detail.technique] || 0) + 1;
        }
      }
      if (e.type === 'pass_complete') agg.complete++;
      if (e.type === 'reception_failed') agg.receiveFail++;
    }
    if (i % 29 === 0) {
      const P = s.players;
      agg.samples++;
      for (let a = 0; a < P.length; a++) {
        for (let b = a + 1; b < P.length; b++) {
          const d = Math.hypot(P[a].p[0] - P[b].p[0], P[a].p[1] - P[b].p[1]);
          if (d < agg.minSep) agg.minSep = d;
          if (d < BODY - 0.02) agg.overlapSamples++;
        }
      }
    }
  }
  // Shots, target and goals come off the team stats rather than the event
  // stream: a `save` is emitted by two different paths and counting events
  // double-counts a blocked shot the keeper also got a hand to.
  for (const k of ['a', 'b']) {
    const st = match.state.stats[k];
    agg.shot += st.shots;
    agg.onTarget += st.shotsOnTarget;
    agg.goal += st.goals;
    agg.save += st.saves;
    agg.xg += st.xg;
  }
}

const per = (n) => (n / SEEDS.length).toFixed(1);
console.log(`${MIN} min x ${SEEDS.length} seeds   book=${REAL ? 'real' : 'synthetic'}`);
console.log(`  passes/90       ${per(agg.pass)}   complete ${per(agg.complete)}` +
            `   (${agg.pass ? ((agg.complete / agg.pass) * 100).toFixed(0) : 0}%)`);
console.log(`    ground        ${per(agg.ground || 0)}`);
console.log(`    driven        ${per(agg.driven || 0)}`);
console.log(`    lofted        ${per(agg.lofted || 0)}`);
console.log(`  shots/90        ${per(agg.shot)}   on target ${per(agg.onTarget)}` +
            ` (${agg.shot ? ((agg.onTarget / agg.shot) * 100).toFixed(0) : 0}%)   saves ${per(agg.save)}`);
console.log(`  goals/90        ${per(agg.goal)}   xG ${per(agg.xg)}` +
            `   conversion ${agg.shot ? ((agg.goal / agg.shot) * 100).toFixed(1) : 0}%`);
console.log(`  failed control  ${per(agg.receiveFail)}`);
console.log(`  ball airborne   ${((agg.airborneSteps / agg.steps) * 100).toFixed(1)}% of steps`);
console.log(`  flight apex     mean ${agg.apexN ? (agg.apexSum / agg.apexN).toFixed(2) : '—'} m` +
            `   max ${agg.maxApex.toFixed(2)} m   (${agg.apexN} flights)`);
console.log(`  min separation  ${agg.minSep.toFixed(3)} m (bodies touch at ${BODY.toFixed(2)})` +
            `   overlapping pairs: ${agg.overlapSamples} in ${agg.samples} snapshots`);
process.exit(0);
