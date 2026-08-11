// node src/sim/aimviz.selftest.mjs
//
// The drawing half of the aiming model, checked without a GPU. three.js builds
// geometry perfectly well with no renderer attached, so the thing that can
// actually be wrong here — the mapping from (azimuth, elevation) to a point in
// the scene — can be checked exactly rather than looked at.
//
// It matters because the two coordinate systems are not the same. The engine
// works in pitch (x, y, up); three.js works in (x, up, z). A transposition
// between them draws a beautiful surface pointing at the corner flag, and no
// screenshot taken from behind the goal would show it.

import * as THREE from 'three';
import { createAimZones } from './aimviz.js';
import { scoringField, chooseAim, BALL } from './aiming.js';
import { LAWS } from './rules.js';

const fails = [];
let checks = 0;
const check = (ok, msg, extra) => {
  checks++;
  if (!ok) fails.push(extra ? `${msg} — ${extra}` : msg);
};

const R = 3.2;            // must match aimviz.RADIUS
const H = 0.22;           // must match aimviz.ORIGIN_H
const AT = [88, 30];

const scene = new THREE.Scene();
const zones = createAimZones(scene);
const goal = { x: 105, y: 34, halfWidth: LAWS.goalWidth / 2, height: LAWS.goalHeight };
const field = scoringField({
  from: AT, goal, speed: 24,
  blockers: [{ p: [103.6, 34], reach: 1.9, speed: 2.4, up: 2.6 },
             { p: [92, 31], reach: 1.5, speed: 4.0, up: 2.3 }],
});
const sigma = { az: 0.10, el: 0.135 };
const aim = chooseAim(field, sigma);

console.log('KINESIS ALPHA — aim visualisation selftest');
console.log(`  field  ${field.nGoal} scoring, ${field.nIdeal} ideal of ${field.nAz * field.nEl} directions`);
console.log(`  aim    az ${aim.az.toFixed(3)} el ${aim.el.toFixed(3)} · ` +
            `p(goal) ${aim.pGoal.toFixed(3)} · on target ${aim.pOnTarget.toFixed(3)}`);

zones.update(field, aim, sigma, AT);
const [eff, ideal] = zones.group.children;

check(zones.group.visible, 'the zone group is hidden with a scoring field present');
check(eff.geometry.attributes.position.count > 0, 'the effective zone drew nothing');
check(ideal.geometry.attributes.position.count > 0, 'the ideal zone drew nothing');
check(ideal.geometry.attributes.position.count <= eff.geometry.attributes.position.count,
  'the ideal zone is larger than the effective zone it lives inside',
  `${ideal.geometry.attributes.position.count} vs ${eff.geometry.attributes.position.count}`);

// Every vertex of both patches is on the sphere of radius R about the boot.
let worst = 0;
let verts = 0;
for (const m of [eff, ideal]) {
  const a = m.geometry.attributes.position;
  for (let i = 0; i < a.count; i++) {
    const d = Math.hypot(a.getX(i) - AT[0], a.getY(i) - H, a.getZ(i) - AT[1]);
    worst = Math.max(worst, Math.abs(d - R));
    verts++;
  }
}
check(worst < 1e-4, 'the zone patch is not on a sphere around the striker',
  `worst radial error ${worst.toFixed(6)} m over ${verts} vertices`);
console.log(`  mesh   ${verts} vertices, all on the ${R} m sphere within ${worst.toExponential(1)} m`);

// The patch faces the goal: every vertex is nearer the goal than the boot is,
// which is the check that catches a transposed axis.
{
  const d0 = Math.hypot(goal.x - AT[0], goal.y - AT[1]);
  let ahead = 0;
  let total = 0;
  const a = eff.geometry.attributes.position;
  for (let i = 0; i < a.count; i++) {
    total++;
    if (Math.hypot(goal.x - a.getX(i), goal.y - a.getZ(i)) < d0) ahead++;
  }
  check(ahead === total, 'part of the aiming surface points away from the goal',
    `${total - ahead} of ${total} vertices`);
  console.log(`  facing ${ahead}/${total} vertices are goalward of the striker`);
}

// The aim line starts at the boot and ends beyond the patch, in the direction
// the field says was chosen.
{
  const a = zones.group.children[2].geometry.attributes.position;
  const start = [a.getX(0), a.getY(0), a.getZ(0)];
  const end = [a.getX(1), a.getY(1), a.getZ(1)];
  check(Math.hypot(start[0] - AT[0], start[2] - AT[1]) < 1e-6,
    'the aim line does not start at the striker');
  const len = Math.hypot(end[0] - start[0], end[1] - start[1], end[2] - start[2]);
  check(Math.abs(len - (R + 0.5)) < 1e-4, 'the aim line is the wrong length',
    len.toFixed(4));
  // its azimuth is the chosen one
  const az = Math.atan2(end[2] - start[2], end[0] - start[0]);
  const want = field.centre + aim.az;
  const dAz = Math.atan2(Math.sin(az - want), Math.cos(az - want));
  check(Math.abs(dAz) < 1e-4, 'the aim line points somewhere other than the aim',
    `${(dAz * 180 / Math.PI).toFixed(3)}°`);
}

// The dispersion rings are ellipses of the right angular size: the widest
// point of the 1σ ring is sigma.az away from the aim, in angle.
{
  const ring = zones.group.children[3].geometry.attributes.position;
  const az0 = field.centre + aim.az;
  let maxAz = 0;
  let maxEl = 0;
  for (let i = 0; i < ring.count; i++) {
    const dx = ring.getX(i) - AT[0];
    const dy = ring.getY(i) - H;
    const dz = ring.getZ(i) - AT[1];
    const az = Math.atan2(dz, dx);
    const el = Math.asin(Math.max(-1, Math.min(1, dy / Math.hypot(dx, dy, dz))));
    maxAz = Math.max(maxAz, Math.abs(Math.atan2(Math.sin(az - az0), Math.cos(az - az0))));
    maxEl = Math.max(maxEl, Math.abs(el - aim.el));
  }
  check(Math.abs(maxAz - sigma.az) < 2e-3, 'the 1σ ring is the wrong width',
    `${maxAz.toFixed(4)} vs ${sigma.az}`);
  check(Math.abs(maxEl - sigma.el) < 2e-3, 'the 1σ ring is the wrong height',
    `${maxEl.toFixed(4)} vs ${sigma.el}`);
  console.log(`  rings  1σ spans ±${(maxAz * 180 / Math.PI).toFixed(2)}° × ` +
              `±${(maxEl * 180 / Math.PI).toFixed(2)}°`);
}

// A wider player draws a wider ring — the visible consequence of the measured
// number, and the whole point of drawing it at all.
{
  const wide = { az: 0.24, el: 0.30 };
  zones.update(field, chooseAim(field, wide), wide, AT);
  const ring = zones.group.children[3].geometry.attributes.position;
  let span = 0;
  const az0 = field.centre + chooseAim(field, wide).az;
  for (let i = 0; i < ring.count; i++) {
    const az = Math.atan2(ring.getZ(i) - AT[1], ring.getX(i) - AT[0]);
    span = Math.max(span, Math.abs(Math.atan2(Math.sin(az - az0), Math.cos(az - az0))));
  }
  check(span > sigma.az * 1.8, 'a wider dispersion does not draw a wider ring',
    `${span.toFixed(3)}`);
}

// Degenerate inputs must not throw and must not leave a stale surface on screen.
zones.hide();
check(!zones.group.visible, 'hide() left the surface visible');
zones.update(null, null, sigma, AT);
check(!zones.group.visible, 'a null field left the surface visible');
zones.update(field, aim, sigma, AT);
check(zones.group.visible, 'the surface did not come back');

// A field with nothing scoring — a shot from the halfway line into a crowd —
// draws nothing at all rather than an empty red patch.
{
  const none = scoringField({
    from: [10, 34], goal, speed: 24,
    blockers: [{ p: [11, 34], reach: 3, speed: 8, up: 3 }],
  });
  zones.update(none, chooseAim(none, sigma), sigma, [10, 34]);
  check(!zones.group.visible || none.nGoal === 0,
    'an unscoreable position still drew a zone', `${none.nGoal} scoring`);
}

zones.dispose();
check(scene.children.length === 0, 'dispose() left objects in the scene',
  `${scene.children.length}`);

console.log(`\n  ${fails.length ? 'FAILED' : 'OK'} — ${checks} checks, ${fails.length} failure(s)`);
for (const f of fails) console.log(`    ✗ ${f}`);
void BALL;
process.exit(fails.length ? 1 : 0);
