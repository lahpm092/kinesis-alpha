// node src/sim/stall.probe.mjs
//
// Reproduces the goalkeeper deadlock the simulator scene mitigates, and tests
// whether the scene's post-step `syncBall()` push is what causes it.
//
// The engine already flushes its own kicks to the adapter (engine.js:411), so a
// second sync in the scene can only ever overwrite Rapier's authoritative state
// for a FREE ball with the copy the engine read back before Rapier stepped.
//
//   PUSH=1  emulate the scene's syncBall(): engine state wins on divergence
//   PUSH=0  trust the engine's own flush, never push from outside
import { Match } from './engine.js';
import { createPhysics } from './physics.js';

const MIN = Number(process.env.MINUTES || 20);
const DT = 1 / 60;
const STEPS = Math.round((MIN * 60) / DT);
const SEEDS = (process.env.SEEDS || '1,2,3,4,5,6').split(',').map(Number);
const PUSH = process.env.PUSH !== '0';
const PITCH = [105, 68];

// REAL=1 uses the actual book, which is the condition the simulator scene runs
// in and the one the deadlock was first reported under.
import { readFileSync } from 'node:fs';
const REAL = process.env.REAL === '1';
const BOOK = REAL
  ? JSON.parse(readFileSync(new URL('../../public/data/players.json', import.meta.url)))
      .players.filter((q) => q.sim && q.sim.v_max)
  : null;

const SHAPE = ['GK', 'DF', 'DF', 'DF', 'DF', 'MF', 'MF', 'MF', 'FW', 'FW', 'FW'];
const squad = (side) => (REAL ? realSquad(side) : SHAPE.map((position, i) => ({
  id: `${side}${i + 1}`, label: `${side}${i + 1}`, position,
  sim: { v_max: 7.2, a_max: 3.6, d_max: 4.2, endurance: 0.6, pass_acc: 0.8,
         pass_range: 15, control: 0.55, vision: 0.5, agility: 0.5,
         press_resist: 0.45 },
})));

function realSquad(side) {
  const want = { GK: 1, DF: 4, MF: 3, FW: 3 };
  const off = side === 'A' ? 0 : 1;
  const out = [];
  for (const [pos, n] of Object.entries(want)) {
    const pool = BOOK.filter((q) => q.position === pos);
    for (let i = 0; i < n; i++) {
      const q = pool[(i * 2 + off) % Math.max(1, pool.length)] || BOOK[0];
      out.push({ id: `${side}-${pos}${i}`, label: q.label, position: pos, sim: q.sim });
    }
  }
  return out;
}

const p = [0, 0, 0], v = [0, 0, 0];

async function run(seed) {
  const phys = await createPhysics({ pitch: PITCH });
  const match = new Match({
    squads: { a: squad('A'), b: squad('B') },
    seed, pitch: PITCH, rules: { periodLength: 45 * 60 },
    ball: {
      readP: (o) => phys.ball.readP(o), readV: (o) => phys.ball.readV(o),
      setPose: (pp, vv) => phys.ball.setPose(pp, vv),
      get p() { return phys.ball.p; }, get v() { return phys.ball.v; },
    },
  });
  const handles = new Map();
  for (const pl of match.state.players) handles.set(pl.id, phys.addPlayer(pl.id));

  let stillFor = 0, firstStall = null, last = null;
  for (let i = 0; i < STEPS; i++) {
    match.step(DT);
    const s = match.state;
    if (PUSH) {
      phys.ball.readP(p); phys.ball.readV(v);
      const dp = Math.abs(s.ball.p[0] - p[0]) + Math.abs(s.ball.p[1] - p[1])
               + Math.abs(s.ball.p[2] - p[2]);
      const dv = Math.abs(s.ball.v[0] - v[0]) + Math.abs(s.ball.v[1] - v[1])
               + Math.abs(s.ball.v[2] - v[2]);
      if (dp > 1e-4 || dv > 1e-3) phys.ball.setPose(s.ball.p, s.ball.v);
    }
    for (const pl of s.players) handles.get(pl.id)?.setPose(pl.p[0], pl.p[1], pl.heading);
    phys.step(DT);

    const now = [s.ball.p[0], s.ball.p[1]];
    if (last && s.phase === 'open'
        && Math.abs(now[0] - last[0]) + Math.abs(now[1] - last[1]) < 1e-3) {
      stillFor += DT;
      if (stillFor > 20 && firstStall == null) {
        firstStall = s.t;
        const near = s.players
          .map((q) => ({ id: q.id, pos: q.position, side: q.side,
                         d: Math.hypot(q.p[0] - s.ball.p[0], q.p[1] - s.ball.p[1]),
                         act: q.action }))
          .sort((x, y) => x.d - y.d).slice(0, 3);
        console.log(`    [stall] t=${s.t.toFixed(0)} phase=${s.phase} owner=${s.ball.ownerId}` +
          ` ball=(${s.ball.p.map((z) => z.toFixed(2)).join(',')}) v=(${s.ball.v.map((z) => z.toFixed(2)).join(',')})` +
          ` restart=${s.restart ? s.restart.type : 'none'}`);
        for (const n of near) console.log(`      ${n.id} ${n.pos} ${n.side} d=${n.d.toFixed(1)} action=${n.act}`);
      }
    } else stillFor = 0;
    last = now;
  }
  const st = match.state;
  phys.dispose?.();
  return { seed, firstStall, goals: st.score.a + st.score.b, t: st.t };
}

const rows = [];
for (const s of SEEDS) rows.push(await run(s));
const stalled = rows.filter((r) => r.firstStall != null);
console.log(`PUSH=${PUSH ? 1 : 0}  ${MIN} min x ${SEEDS.length} seeds`);
for (const r of rows) {
  console.log(`  seed ${r.seed}: ${r.firstStall == null ? 'no stall'
    : `STALL at ${r.firstStall.toFixed(0)}s`}   goals ${r.goals}`);
}
console.log(`  -> ${stalled.length}/${rows.length} stalled`);
process.exit(0);
