// sim/physics.selftest.mjs — boots the Rapier world headless and checks the
// things the rest of the simulator takes on trust: the ball settles, it rolls
// out over about the right distance, the goal sensor fires, the net stops the
// shot, bulges, and then goes quiet. Also prints the per-step cost of a full
// 22-player, two-net world so the frame budget can be argued from measurement.
//
//   cd web && node src/sim/physics.selftest.mjs
//
// The compat build inlines its WASM as base64, so it loads in node with no shim,
// no fetch, and no flags.

import { createPhysics, BALL_RADIUS, GOAL_WIDTH, GOAL_HEIGHT } from './physics.js';

let failures = 0;
const pad = (s, n) => String(s).padEnd(n);
const num = (v, d = 3) => (typeof v === 'number' ? v.toFixed(d) : String(v));

function check(name, ok, detail) {
  if (!ok) failures++;
  console.log(`  ${ok ? 'PASS' : 'FAIL'}  ${pad(name, 44)} ${detail ?? ''}`);
}
function head(t) { console.log(`\n${t}\n${'-'.repeat(t.length)}`); }

const DT = 1 / 60;
const run = (phys, seconds, each) => {
  const n = Math.round(seconds / DT);
  for (let i = 0; i < n; i++) { phys.step(DT); if (each) each(i); }
};

// ---------------------------------------------------------------------------
head('world');

const t0 = Date.now();
const phys = await createPhysics({ pitch: [105, 68] });
const [L, W] = phys.pitch;
const net = phys.nets.b;

console.log(`  build          ${Date.now() - t0} ms including the gravity hang`);
console.log(`  lattice        ${net.nodeCount} nodes (${net.dynamicCount} dynamic), ` +
            `${net.jointCount} joints per net`);
console.log(`  cell           ${num(net.tuning.cellHalfDiagonal)} m half-diagonal, ` +
            `node r ${net.tuning.nodeRadius} → probe r ${num(phys.ball.probeRadius)} m`);
console.log(`  springs        k=${net.tuning.stiffness} N/m  c=${net.tuning.damping} N·s/m  ` +
            `node=${net.tuning.nodeMass} kg  drag=${net.tuning.linearDamping}/s  ` +
            `pre=${net.tuning.preTension}  rope=${net.tuning.ropeSlack}`);
console.log(`  world          ${phys.stats.bodies} bodies, ${phys.stats.colliders} colliders, ` +
            `${phys.stats.joints} joints, ${phys.world.numSolverIterations} solver iterations`);

check('goal opening is 7.32 x 2.44 m',
  GOAL_WIDTH === 7.32 && GOAL_HEIGHT === 2.44, `${GOAL_WIDTH} x ${GOAL_HEIGHT}`);
check('goals sit on the two goal lines',
  Math.min(phys.goals.a.x, phys.goals.b.x) === 0 && Math.max(phys.goals.a.x, phys.goals.b.x) === L,
  `a@x=${phys.goals.a.x}  b@x=${phys.goals.b.x}`);
check('nets hang quiet before kickoff',
  net.bulge === 0 && phys.nets.a.bulge === 0, 'rebased');

// ---------------------------------------------------------------------------
head('drop from 3 m');

phys.ball.setPose([L / 2, W / 2, 3.0]);
let apex = 0, landed = false;
run(phys, 8, () => {
  const h = phys.ball.p[2];
  if (!landed && h < BALL_RADIUS + 0.02) landed = true;
  if (landed) apex = Math.max(apex, h);
});
const rest = phys.ball.p;
const restSpeed = phys.ball.speed;
console.log(`  first rebound  ${num(apex)} m from 3.00 m  (e ≈ ${num(Math.sqrt(apex / 3), 2)})`);
check('ball settles on the turf', Math.abs(rest[2] - BALL_RADIUS) < 0.01,
  `h = ${num(rest[2])} m (radius ${BALL_RADIUS})`);
check('ball comes to rest', restSpeed < 0.12, `|v| = ${num(restSpeed)} m/s`);
check('ball stays where it was dropped',
  Math.hypot(rest[0] - L / 2, rest[1] - W / 2) < 0.35,
  `drift ${num(Math.hypot(rest[0] - L / 2, rest[1] - W / 2))} m`);
check('onGround agrees', phys.ball.onGround === true, String(phys.ball.onGround));
check('rebound is football-like, not a superball', apex > 0.4 && apex < 1.4, `${num(apex)} m`);

// ---------------------------------------------------------------------------
head('roll-out');

phys.ball.setPose([20, W / 2, BALL_RADIUS]);
phys.ball.kick([phys.ball.mass * 10, 0, 0]);      // 10 m/s: a firm pass
let stopped = 0;
run(phys, 40, () => { if (!stopped && phys.ball.speed < 0.10) stopped = phys.ball.p[0]; });
const rolled = (stopped || phys.ball.p[0]) - 20;
check('a 10 m/s pass dies after about 25 m', rolled > 21 && rolled < 30, `${num(rolled, 2)} m`);

// ---------------------------------------------------------------------------
head('spin');

phys.ball.setPose([40, W / 2, 0.3], [22, 0, 4]);
phys.ball.applySpin([0, 0, 60]);                  // ~10 rev/s about the vertical
run(phys, 1.0);
const bend = phys.ball.p[1] - W / 2;
console.log(`  after 1 s      x ${num(phys.ball.p[0], 1)} m, lateral ${num(bend, 2)} m`);
check('sidespin bends the flight', Math.abs(bend) > 0.8 && Math.abs(bend) < 6,
  `${num(bend, 2)} m off the straight line`);

// ---------------------------------------------------------------------------
head('shot: sensor, catch, bulge, settle');

phys.drainGoals();
phys.ball.setPose([88, W / 2 + 1.2, 0.40]);
phys.ball.kick([phys.ball.mass * 27, phys.ball.mass * -1.5, phys.ball.mass * 2.0]);
phys.ball.applySpin([0, 0, 40]);

let peakBulge = 0, peakMotion = 0;
run(phys, 1.6, () => {
  peakBulge = Math.max(peakBulge, net.bulge);
  peakMotion = Math.max(peakMotion, net.motion);
});
const scored = phys.drainGoals();
const resting = phys.ball.p;
console.log(`  goal events    ${JSON.stringify(scored.map((g) => ({
  goal: g.goal, by: g.scoringSide, t: +g.t.toFixed(2), v: +g.speed.toFixed(1),
})))}`);
console.log(`  ball ends at   x ${num(resting[0], 2)}, y ${num(resting[1], 2)}, h ${num(resting[2], 2)}`);
console.log(`  peak bulge     ${num(peakBulge)} m,  peak node speed ${num(peakMotion, 2)} m/s`);

check('sensor reports exactly one goal', scored.length === 1, `${scored.length} event(s)`);
check('scored in goal b, credited to side a',
  scored.length === 1 && scored[0].goal === 'b' && scored[0].scoringSide === 'a',
  scored.length ? `${scored[0].goal} / ${scored[0].scoringSide}` : '—');
check('the net keeps the ball in the goal',
  resting[0] > L && resting[0] < L + 2.6 && resting[2] > -0.1,
  `x = ${num(resting[0], 2)} m (goal line ${L}, net back ${L + 1.9})`);
check('the far net was untouched', phys.nets.a.bulge < 0.01, `${num(phys.nets.a.bulge)} m`);
check('net visibly deforms (> 15 cm)', peakBulge > 0.15, `${num(peakBulge)} m`);
check('bulge stays inside the goal box', peakBulge < 1.0, `${num(peakBulge)} m`);

// Take the ball out and watch it recover: a net that keeps its dent, or that
// never stops ringing, is a tuning failure.
phys.ball.setPose([L / 2, W / 2, BALL_RADIUS]);
let settled = -1;
run(phys, 4.0, (i) => {
  if (settled < 0 && net.bulge < 0.03 && net.motion < 0.02) settled = i * DT;
});
const asleep = net.handles.filter((b) => b.isDynamic() && b.isSleeping()).length;
console.log(`  recovery       settled after ${settled < 0 ? 'never' : num(settled, 2) + ' s'}, ` +
            `${asleep}/${net.dynamicCount} nodes asleep`);
check('net settles back within 3 s', settled >= 0 && settled < 3.0,
  settled < 0 ? 'still moving' : `${num(settled, 2)} s`);
check('net goes to sleep', asleep === net.dynamicCount, `${asleep}/${net.dynamicCount}`);
check('positions are a live Float32Array',
  net.positions instanceof Float32Array && net.positions.length === net.nodeCount * 3,
  `${net.positions.length} floats`);
check('lineIndices are Uint16 pairs',
  net.lineIndices instanceof Uint16Array && net.lineIndices.length % 2 === 0,
  `${net.lineIndices.length / 2} segments`);
check('every line index is in range',
  net.lineIndices.every((v) => v < net.nodeCount), 'ok');

// ---------------------------------------------------------------------------
head('shots at every speed');

const speeds = [12, 18, 24, 30, 36];
const kept = [];
for (const v of speeds) {
  phys.drainGoals();
  phys.ball.setPose([96, W / 2 + ((v % 7) - 3) * 0.4, 0.35 + (v % 5) * 0.3]);
  phys.ball.kick([phys.ball.mass * v, 0, 0]);
  let out = false;
  run(phys, 1.5, () => { if (phys.ball.p[0] > L + 3.0 || phys.ball.p[2] < -0.4) out = true; });
  kept.push({ v, ok: !out && phys.drainGoals().length >= 0, x: phys.ball.p[0] });
  phys.ball.setPose([L / 2, W / 2, BALL_RADIUS]);
  run(phys, 1.5);
}
console.log(`  final x        ${kept.map((k) => `${k.v}→${num(k.x, 1)}`).join('  ')}`);
check('no shot punches through the net', kept.every((k) => k.ok),
  kept.filter((k) => !k.ok).map((k) => `${k.v} m/s`).join(', ') || 'all held');

// ---------------------------------------------------------------------------
head('sub-stepping');

const before = phys.stats.steps;
phys.step(1 / 20);                                 // a 50 ms frame
check('a long frame is caught up in whole steps', phys.stats.steps - before === 3,
  `${phys.stats.steps - before} substeps for 50 ms`);
const capped = phys.stats.steps;
phys.step(1.0);                                    // a one-second stall
check('a stall is capped, not spiralled', phys.stats.steps - capped <= 4,
  `${phys.stats.steps - capped} substeps for 1000 ms`);

phys.dispose();

// ---------------------------------------------------------------------------
head('timing: 22 players + 2 nets + ball');

const sim = await createPhysics({ pitch: [105, 68] });
const squad = [];
for (let s = 0; s < 2; s++) {
  for (let i = 0; i < 11; i++) {
    const h = sim.addPlayer(`${s ? 'b' : 'a'}${i}`);
    const x = s ? 60 + (i % 4) * 8 : 45 - (i % 4) * 8;
    const y = 6 + (i / 11) * 56;
    h.setPose(x, y, 0);
    squad.push({ h, x, y, ph: (i / 11) * Math.PI * 2 + s });
  }
}
console.log(`  world          ${sim.stats.bodies} bodies, ${sim.stats.colliders} colliders, ` +
            `${sim.stats.joints} joints`);

// Everyone jogs a circuit so the capsules are genuinely kinematic-moving every
// step; parked capsules would flatter the numbers.
let clock = 0;
const drive = () => {
  clock += DT;
  for (const p of squad) {
    const a = p.ph + clock * 0.8;
    p.h.setPose(p.x + Math.cos(a) * 3, p.y + Math.sin(a) * 3, a);
  }
};

const bench = (label, seconds, prep) => {
  if (prep) prep();
  const n = Math.round(seconds / DT);
  let total = 0, worst = 0;
  for (let i = 0; i < n; i++) {
    drive();
    const t = performance.now();
    sim.step(DT);
    const ms = performance.now() - t;
    total += ms;
    if (ms > worst) worst = ms;
  }
  const avg = total / n;
  console.log(`  ${pad(label, 28)} ${num(avg, 3)} ms/step avg, ${num(worst, 3)} ms worst`);
  return { avg, worst };
};

bench('warm-up', 1.0);
const idle = bench('nets asleep, ball rolling', 3.0, () => {
  sim.ball.setPose([30, 34, BALL_RADIUS], [6, 0.5, 0]);
});
const hot = bench('a net taking a shot', 1.5, () => {
  sim.ball.setPose([92, 34, 0.6]);
  sim.ball.kick([sim.ball.mass * 30, 0, sim.ball.mass * 1.5]);
});
console.log(`  budget         a 60 Hz frame is 16.67 ms; physics uses ` +
            `${num((idle.avg / 16.67) * 100, 1)}% idle, ${num((hot.worst / 16.67) * 100, 1)}% at worst`);

check('idle world is effectively free', idle.avg < 2.0, `${num(idle.avg, 3)} ms/step`);
check('a shot fits comfortably in one frame', hot.worst < 8.0, `${num(hot.worst, 3)} ms worst step`);
sim.dispose();

// ---------------------------------------------------------------------------
console.log(`\n${failures ? `${failures} FAILURE(S)` : 'all checks passed'}\n`);
process.exit(failures ? 1 : 0);
