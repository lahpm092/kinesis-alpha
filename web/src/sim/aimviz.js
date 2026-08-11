// sim/aimviz.js — the geodesic aiming surface, drawn.
//
// sim/aiming.js computes, for the player on the ball, which launch directions
// end in the net and which of those nobody can reach. That is a function on the
// sphere of directions around them, and this module draws it as one: a patch of
// sphere standing on the carrier's boot, RED where a shot both goes in and gets
// past everybody, AMBER where it goes in but somebody is in range.
//
// Over the top of it goes the player's own aim: a cross at the direction they
// have chosen and two rings at one and two standard deviations of their
// measured angular dispersion. The relationship between the rings and the red
// patch IS their finishing — a tight ring inside the red is a goal, a ring
// three times the size of it is a shot into the stands — and it is the same
// arithmetic the engine spends to decide the outcome, not an illustration of it.
//
// Nothing here computes anything. It is given a field and it draws it.

import * as THREE from 'three';
import { T } from '../core/theme.js';

const RADIUS = 3.2;          // where the patch is drawn, metres from the boot
const ORIGIN_H = 0.22;       // ball height at the boot
const RING_SEGMENTS = 48;

const COL_IDEAL = new THREE.Color(T.down2);      // red — in, and unreachable
const COL_EFFECT = new THREE.Color(T.amber);     // amber — in, but contested
const COL_AIM = new THREE.Color(T.bone);

/**
 * @param {THREE.Scene} scene
 * @returns {{update: Function, hide: Function, dispose: Function}}
 */
export function createAimZones(scene) {
  const group = new THREE.Group();
  group.name = 'aimZones';
  group.visible = false;
  group.renderOrder = 8;
  scene.add(group);

  // Two meshes rather than one with vertex colours: the zones are drawn with
  // different opacities, and an ideal cell should read as solid even where it
  // overlaps the effective patch behind it.
  const mk = (color, opacity) => {
    const geo = new THREE.BufferGeometry();
    const mat = new THREE.MeshBasicMaterial({
      color, transparent: true, opacity, depthWrite: false,
      side: THREE.DoubleSide, blending: THREE.AdditiveBlending,
    });
    const mesh = new THREE.Mesh(geo, mat);
    mesh.frustumCulled = false;
    group.add(mesh);
    return { geo, mat, mesh };
  };
  const effect = mk(COL_EFFECT, 0.20);
  const ideal = mk(COL_IDEAL, 0.42);

  // The aim: a line from the boot along the chosen direction, and the two
  // dispersion rings around it.
  const aimGeo = new THREE.BufferGeometry();
  aimGeo.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6), 3));
  const aimLine = new THREE.Line(aimGeo, new THREE.LineBasicMaterial({
    color: COL_AIM, transparent: true, opacity: 0.85, depthWrite: false,
  }));
  aimLine.frustumCulled = false;
  group.add(aimLine);

  const rings = [1, 2].map((k) => {
    const geo = new THREE.BufferGeometry();
    geo.setAttribute('position',
      new THREE.BufferAttribute(new Float32Array((RING_SEGMENTS + 1) * 3), 3));
    const line = new THREE.Line(geo, new THREE.LineBasicMaterial({
      color: COL_AIM, transparent: true, opacity: k === 1 ? 0.8 : 0.35,
      depthWrite: false,
    }));
    line.frustumCulled = false;
    group.add(line);
    return { geo, line, k };
  });

  // Scratch, reused: this runs several times a second inside the render loop.
  const dir = new THREE.Vector3();
  const origin = new THREE.Vector3();

  /** Unit direction for (absolute azimuth, elevation), in three.js axes. */
  function toWorldDir(az, el, out) {
    const ce = Math.cos(el);
    // pitch (x, y) maps to world (x, z); elevation is world y
    return out.set(Math.cos(az) * ce, Math.sin(el), Math.sin(az) * ce);
  }

  function buildZone(target, field, mask, positions) {
    const { nAz, nEl, az, el, centre } = field;
    let n = 0;
    for (let j = 0; j < nEl - 1; j++) {
      for (let i = 0; i < nAz - 1; i++) {
        // A quad is drawn when any of its four corners is in the mask, so the
        // zone reads as a region rather than as a scatter of dots.
        const k00 = j * nAz + i;
        if (!(mask[k00] || mask[k00 + 1] || mask[k00 + nAz] || mask[k00 + nAz + 1])) continue;
        const corners = [[i, j], [i + 1, j], [i + 1, j + 1], [i, j + 1]];
        const p = [];
        for (const [ci, cj] of corners) {
          toWorldDir(centre + az[ci], el[cj], dir).multiplyScalar(RADIUS);
          p.push(dir.x + origin.x, dir.y + origin.y, dir.z + origin.z);
        }
        for (const t of [0, 1, 2, 0, 2, 3]) {
          positions[n++] = p[t * 3];
          positions[n++] = p[t * 3 + 1];
          positions[n++] = p[t * 3 + 2];
        }
      }
    }
    target.geo.setAttribute('position',
      new THREE.BufferAttribute(positions.subarray(0, n), 3));
    target.geo.setDrawRange(0, n / 3);
    target.mesh.visible = n > 0;
  }

  let buf = new Float32Array(0);
  let idealBuf = new Float32Array(0);

  /**
   * @param {object} field     from aiming.scoringField
   * @param {object} aim       from aiming.chooseAim
   * @param {{az: number, el: number}} sigma
   * @param {number[]} at      the striker's pitch position [x, y]
   */
  function update(field, aim, sigma, at) {
    if (!field || !aim || field.nGoal === 0) { group.visible = false; return; }
    group.visible = true;
    origin.set(at[0], ORIGIN_H, at[1]);

    const need = (field.nAz - 1) * (field.nEl - 1) * 18;
    if (buf.length < need) buf = new Float32Array(need);
    buildZone(effect, field, field.goal, buf);
    // The ideal patch is rebuilt into its own buffer, because both draw ranges
    // are live at once.
    if (idealBuf.length < need) idealBuf = new Float32Array(need);
    buildZone(ideal, field, field.ideal, idealBuf);

    const az = field.centre + aim.az;
    toWorldDir(az, aim.el, dir);
    const pos = aimGeo.attributes.position.array;
    pos[0] = origin.x; pos[1] = origin.y; pos[2] = origin.z;
    pos[3] = origin.x + dir.x * (RADIUS + 0.5);
    pos[4] = origin.y + dir.y * (RADIUS + 0.5);
    pos[5] = origin.z + dir.z * (RADIUS + 0.5);
    aimGeo.attributes.position.needsUpdate = true;

    for (const r of rings) {
      const arr = r.geo.attributes.position.array;
      for (let s = 0; s <= RING_SEGMENTS; s++) {
        const th = (s / RING_SEGMENTS) * Math.PI * 2;
        // An ellipse in the tangent plane: the two axes are the two angular
        // standard deviations, which is exactly what the engine draws from.
        const da = Math.cos(th) * sigma.az * r.k;
        const de = Math.sin(th) * sigma.el * r.k;
        toWorldDir(az + da, aim.el + de, dir).multiplyScalar(RADIUS);
        arr[s * 3] = origin.x + dir.x;
        arr[s * 3 + 1] = origin.y + dir.y;
        arr[s * 3 + 2] = origin.z + dir.z;
      }
      r.geo.attributes.position.needsUpdate = true;
    }
  }

  function hide() { group.visible = false; }

  function dispose() {
    scene.remove(group);
    for (const z of [effect, ideal]) { z.geo.dispose(); z.mat.dispose(); }
    aimGeo.dispose();
    aimLine.material.dispose();
    for (const r of rings) { r.geo.dispose(); r.line.material.dispose(); }
  }

  return { update, hide, dispose, group };
}

/**
 * The same field, drawn on the 2D fallback: the azimuth fan of scoring
 * directions, projected onto the plan view. Elevation is collapsed — a cell
 * counts if any elevation at that azimuth scores — which is the honest
 * projection of a sphere onto a map.
 *
 * @param {CanvasRenderingContext2D} g
 * @param {object} field
 * @param {(x: number, y: number) => number[]} project pitch -> canvas
 * @param {number[]} at striker pitch position
 * @param {number} scale pixels per metre
 */
export function drawAimFan(g, field, at, project, scale) {
  if (!field || field.nGoal === 0) return;
  const { nAz, nEl, az, el, centre } = field;
  const R = 6.5 * scale;
  const [cx, cy] = project(at[0], at[1]);
  const colAt = new Array(nAz).fill(0);
  for (let i = 0; i < nAz; i++) {
    for (let j = 0; j < nEl; j++) {
      const k = j * nAz + i;
      if (field.ideal[k]) { colAt[i] = 2; break; }
      if (field.goal[k]) colAt[i] = Math.max(colAt[i], 1);
    }
  }
  const half = (az.length > 1 ? (az[1] - az[0]) : 0.02) / 2;
  g.save();
  for (let i = 0; i < nAz; i++) {
    if (!colAt[i]) continue;
    const a0 = centre + az[i] - half;
    const a1 = centre + az[i] + half;
    g.beginPath();
    g.moveTo(cx, cy);
    const [x0, y0] = project(at[0] + Math.cos(a0) * 6.5, at[1] + Math.sin(a0) * 6.5);
    const [x1, y1] = project(at[0] + Math.cos(a1) * 6.5, at[1] + Math.sin(a1) * 6.5);
    g.lineTo(x0, y0);
    g.lineTo(x1, y1);
    g.closePath();
    g.fillStyle = colAt[i] === 2 ? 'rgba(201,99,76,0.55)' : 'rgba(255,180,84,0.22)';
    g.fill();
  }
  g.restore();
  void R;
}
