// The pitch, in metres, in the KINESIS darkroom.
//
// One coordinate system, declared here, used everywhere: pitch x runs 0..105
// along the length, pitch y runs 0..68 across the width, origin at a corner —
// the same convention stage01 writes into calib.json. In three.js world
// x = pitch x, world z = pitch y, world y is up. Every other module imports the
// mapping and the marking dimensions from this file rather than restating them,
// because two copies of 40.32 is how a penalty area quietly stops matching the
// one the rules module is testing against.
//
// Markings are drawn as 12 cm ribbons, which is what the Laws specify, not as
// 1 px lines: at the camera distances the simulator uses, a hairline reads as a
// rendering artefact while a real-width line reads as paint.

import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { T } from '../core/theme.js';
import { makeLabelSprite } from './pieces.js';
import { LAWS } from './rules.js';

export const PITCH = { length: 105, width: 68 };

/**
 * Every dimension in the Laws that we draw, in metres — read from sim/rules.js,
 * which is where the Laws live and which the engine judges against. A drawn
 * penalty area and an adjudicated one cannot then disagree. Only the quantities
 * that are *not* Laws are stated here.
 */
export const MARKS = {
  lineWidth: 0.12,               // Law 1: markings no wider than 12 cm
  centreCircle: LAWS.centreCircle,
  spotRadius: 0.11,              // how big we paint a spot, not a Law
  penaltyArea: { depth: LAWS.penaltyAreaDepth, width: LAWS.penaltyAreaWidth },
  goalArea: { depth: LAWS.goalAreaDepth, width: LAWS.goalAreaWidth },
  penaltySpot: LAWS.penaltyMark,
  penaltyArc: LAWS.penaltyArcRadius,
  cornerArc: LAWS.cornerArc,
  goal: {
    width: LAWS.goalWidth, height: LAWS.goalHeight, postRadius: LAWS.postRadius,
    // Depth and back height are the net's shape, which no Law fixes.
    depth: 2.0, backHeight: 1.05,
  },
  /** Grass beyond the touchlines. Not a Law — it stops the pitch reading as a
   *  slab floating in space, and gives corner takers somewhere to stand. */
  runoff: 6,
};

export const CENTRE = [PITCH.length / 2, PITCH.width / 2];

/** Pitch [x, y] → three.js world position at height h. */
export const toWorld = ([x, y], h = 0) => new THREE.Vector3(x, h, y);

/** three.js world position → pitch [x, y]. */
export const toPitch = (v) => [v.x, v.z];

/** Heading is atan2(dy, dx) in pitch coordinates; world z is pitch y, so a
 *  rotation about world +y is its negation. */
export const headingToYaw = (rad) => -rad;

const ends = { left: 0, right: 1 };
const endIndex = (end) =>
  typeof end === 'number' ? (end ? 1 : 0) : (ends[end] ?? (end === 'b' ? 1 : 0));

/** The goal line x for an end. `end` is 'left' | 'right' (calib.json's labels)
 *  or 0 | 1. */
export const goalLineX = (end) => (endIndex(end) ? PITCH.length : 0);

/** Pitch coordinates of the penalty spot at an end. */
export const penaltySpot = (end) => {
  const i = endIndex(end);
  return [i ? PITCH.length - MARKS.penaltySpot : MARKS.penaltySpot, CENTRE[1]];
};

/** Pitch coordinates of the two goalposts at an end, inner faces 7.32 m apart. */
export const goalPosts = (end) => {
  const x = goalLineX(end), h = MARKS.goal.width / 2;
  return [[x, CENTRE[1] - h], [x, CENTRE[1] + h]];
};

/** Is a pitch point inside the penalty area at an end? Used by the rules module
 *  for goal-kick retreat lines and for penalty adjudication. */
export function inPenaltyArea([x, y], end) {
  const { depth, width } = MARKS.penaltyArea;
  const i = endIndex(end);
  const inX = i ? x >= PITCH.length - depth : x <= depth;
  return inX && Math.abs(y - CENTRE[1]) <= width / 2;
}

/** The corner a ball at [x, y] went out nearest — the spot for a corner kick. */
export function nearestCorner([x, y]) {
  return [x < PITCH.length / 2 ? 0 : PITCH.length, y < PITCH.width / 2 ? 0 : PITCH.width];
}

/**
 * The goal frame in world space, for sim/net.js to pin a soft body to without
 * re-deriving post spacing or bar height.
 * @returns {{postL, postR, barL, barR, backTopL, backTopR, backBaseL, backBaseR,
 *            inward: number}} Vector3s; `inward` is the sign toward the pitch.
 */
export function goalAnchors(end) {
  const i = endIndex(end);
  const { width, height, postRadius: pr, depth, backHeight } = MARKS.goal;
  const x = goalLineX(end);
  const out = i ? 1 : -1;                    // away from the pitch, into the net
  const zL = CENTRE[1] - (width / 2 + pr);
  const zR = CENTRE[1] + (width / 2 + pr);
  const barY = height + pr;
  const bx = x + out * depth;
  return {
    postL: new THREE.Vector3(x, 0, zL), postR: new THREE.Vector3(x, 0, zR),
    barL: new THREE.Vector3(x, barY, zL), barR: new THREE.Vector3(x, barY, zR),
    backTopL: new THREE.Vector3(bx, backHeight, zL),
    backTopR: new THREE.Vector3(bx, backHeight, zR),
    backBaseL: new THREE.Vector3(bx, 0, zL), backBaseR: new THREE.Vector3(bx, 0, zR),
    inward: -out,
  };
}

// ------------------------------------------------------------- ground

/**
 * Coal ground with a mown stripe variation, painted once into a canvas.
 * Everything that is not a marking lives in this texture: the stripes, the
 * worn patches a real pitch has at the goalmouths and the centre, the fall-off
 * past the touchlines and the corner vignette. Baking it means the ground is
 * one unlit-ish standard material and one draw call, and the darkroom look does
 * not depend on how the host scene tone-maps.
 */
function groundTexture({ stripes, runoff }) {
  const L = PITCH.length, W = PITCH.width;
  const totalL = L + runoff * 2, totalW = W + runoff * 2;
  const CW = 1024, CH = Math.round((CW * totalW) / totalL);
  const px = CW / totalL;                    // canvas pixels per metre
  const toX = (x) => (x + runoff) * px;
  const toY = (y) => (y + runoff) * px;

  const c = document.createElement('canvas');
  c.width = CW; c.height = CH;
  const g = c.getContext('2d');

  // base coal, a shade above the scene background so the ground has a body
  g.fillStyle = '#191309';
  g.fillRect(0, 0, CW, CH);

  // mown stripes, aligned so a band edge lands exactly on the goal line
  const bw = L / stripes;
  for (let k = Math.floor(-runoff / bw) - 1; k <= Math.ceil((L + runoff) / bw); k++) {
    g.fillStyle = k % 2 === 0 ? '#1C1610' : '#161006';
    g.fillRect(toX(k * bw), 0, bw * px + 1, CH);
  }

  // wear: a real pitch is scuffed at the goalmouths and the centre circle
  const wear = (x, y, r, a) => {
    const rad = g.createRadialGradient(toX(x), toY(y), 0, toX(x), toY(y), r * px);
    rad.addColorStop(0, `rgba(0,0,0,${a})`);
    rad.addColorStop(1, 'rgba(0,0,0,0)');
    g.fillStyle = rad;
    g.fillRect(0, 0, CW, CH);
  };
  wear(CENTRE[0], CENTRE[1], 11, 0.1);
  wear(5.5, CENTRE[1], 9, 0.12);
  wear(L - 5.5, CENTRE[1], 9, 0.12);
  wear(MARKS.penaltySpot, CENTRE[1], 4, 0.08);
  wear(L - MARKS.penaltySpot, CENTRE[1], 4, 0.08);

  // beyond the touchlines the ground falls away — the lit area is the pitch
  const fade = (x0, y0, x1, y1, rx, ry, rw, rh) => {
    const lin = g.createLinearGradient(x0, y0, x1, y1);
    lin.addColorStop(0, 'rgba(0,0,0,0)');
    lin.addColorStop(1, 'rgba(0,0,0,0.5)');
    g.fillStyle = lin;
    g.fillRect(rx, ry, rw, rh);
  };
  fade(toX(0), 0, 0, 0, 0, 0, toX(0), CH);                       // west run-off
  fade(toX(L), 0, CW, 0, toX(L), 0, CW - toX(L), CH);            // east
  fade(0, toY(0), 0, 0, 0, 0, CW, toY(0));                       // north
  fade(0, toY(W), 0, CH, 0, toY(W), CW, CH - toY(W));            // south

  // corner vignette
  const vig = g.createRadialGradient(CW / 2, CH / 2, CH * 0.25, CW / 2, CH / 2, CW * 0.62);
  vig.addColorStop(0, 'rgba(0,0,0,0)');
  vig.addColorStop(1, 'rgba(0,0,0,0.42)');
  g.fillStyle = vig;
  g.fillRect(0, 0, CW, CH);

  // fine grain, warm — the tooth that keeps the coal from banding
  const img = g.getImageData(0, 0, CW, CH);
  const d = img.data;
  for (let i = 0; i < d.length; i += 4) {
    const n = (Math.random() - 0.5) * 13;
    d[i] += n; d[i + 1] += n * 0.88; d[i + 2] += n * 0.7;
  }
  g.putImageData(img, 0, 0);

  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 8;
  tex.wrapS = tex.wrapT = THREE.ClampToEdgeWrapping;
  return tex;
}

// ----------------------------------------------------------- markings

/** Accumulates the markings as flat ribbons of the true painted width, all in
 *  one indexed buffer so the whole set of lines is a single draw call. */
class Ribbon {
  constructor(width) { this.w = width; this.pos = []; this.idx = []; }

  _v(x, z) { this.pos.push(x, 0, z); return this.pos.length / 3 - 1; }
  _quad(a, b, c, d) { this.idx.push(a, b, c, a, c, d); }

  /** A straight run, squared off half a line-width past each end so that
   *  corners between runs fill instead of notching. */
  seg(x1, z1, x2, z2) {
    const dx = x2 - x1, dz = z2 - z1;
    const len = Math.hypot(dx, dz) || 1;
    const ux = dx / len, uz = dz / len;
    const e = this.w / 2;
    const ax = x1 - ux * e, az = z1 - uz * e;
    const bx = x2 + ux * e, bz = z2 + uz * e;
    const nx = -uz * e, nz = ux * e;
    this._quad(
      this._v(ax - nx, az - nz), this._v(bx - nx, bz - nz),
      this._v(bx + nx, bz + nz), this._v(ax + nx, az + nz));
  }

  /** An annulus strip, so an arc has no notches on its outer edge. */
  arc(cx, cz, r, a0, a1, steps) {
    const ri = Math.max(0, r - this.w / 2), ro = r + this.w / 2;
    let pi = null, po = null;
    for (let k = 0; k <= steps; k++) {
      const a = a0 + ((a1 - a0) * k) / steps;
      const ca = Math.cos(a), sa = Math.sin(a);
      const i = this._v(cx + ri * ca, cz + ri * sa);
      const o = this._v(cx + ro * ca, cz + ro * sa);
      if (pi !== null) this._quad(pi, po, o, i);
      pi = i; po = o;
    }
  }

  /** A filled mark — the centre spot and the two penalty spots. */
  disc(cx, cz, r, steps = 22) {
    const c = this._v(cx, cz);
    let prev = null;
    for (let k = 0; k <= steps; k++) {
      const a = (k / steps) * Math.PI * 2;
      const p = this._v(cx + r * Math.cos(a), cz + r * Math.sin(a));
      if (prev !== null) this.idx.push(c, prev, p);
      prev = p;
    }
  }

  geometry() {
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(this.pos, 3));
    g.setIndex(this.idx);
    return g;
  }
}

function buildMarkings() {
  const L = PITCH.length, W = PITCH.width, cy = CENTRE[1];
  const r = new Ribbon(MARKS.lineWidth);

  // touchlines and goal lines
  r.seg(0, 0, L, 0); r.seg(L, 0, L, W); r.seg(L, W, 0, W); r.seg(0, W, 0, 0);

  // halfway line, centre circle, centre spot
  r.seg(L / 2, 0, L / 2, W);
  r.arc(L / 2, cy, MARKS.centreCircle, 0, Math.PI * 2, 160);
  r.disc(L / 2, cy, MARKS.spotRadius);

  // penalty areas — 16.5 deep, 40.32 wide, three sides each
  const pd = MARKS.penaltyArea.depth, ph = MARKS.penaltyArea.width / 2;
  r.seg(0, cy - ph, pd, cy - ph); r.seg(pd, cy - ph, pd, cy + ph); r.seg(pd, cy + ph, 0, cy + ph);
  r.seg(L, cy - ph, L - pd, cy - ph); r.seg(L - pd, cy - ph, L - pd, cy + ph);
  r.seg(L - pd, cy + ph, L, cy + ph);

  // goal areas — 5.5 deep, 18.32 wide
  const gd = MARKS.goalArea.depth, gh = MARKS.goalArea.width / 2;
  r.seg(0, cy - gh, gd, cy - gh); r.seg(gd, cy - gh, gd, cy + gh); r.seg(gd, cy + gh, 0, cy + gh);
  r.seg(L, cy - gh, L - gd, cy - gh); r.seg(L - gd, cy - gh, L - gd, cy + gh);
  r.seg(L - gd, cy + gh, L, cy + gh);

  // penalty spots, and the arcs clipped to the part of the 9.15 m circle about
  // each spot that falls outside the penalty area: cos(a) = (16.5 - 11) / 9.15
  const ps = MARKS.penaltySpot;
  r.disc(ps, cy, MARKS.spotRadius);
  r.disc(L - ps, cy, MARKS.spotRadius);
  const a = Math.acos((pd - ps) / MARKS.penaltyArc);
  r.arc(ps, cy, MARKS.penaltyArc, -a, a, 64);
  r.arc(L - ps, cy, MARKS.penaltyArc, Math.PI - a, Math.PI + a, 64);

  // corner arcs, 1 m, quarter circles turned into the pitch
  const ca = MARKS.cornerArc;
  r.arc(0, 0, ca, 0, Math.PI / 2, 20);
  r.arc(L, 0, ca, Math.PI / 2, Math.PI, 20);
  r.arc(L, W, ca, Math.PI, Math.PI * 1.5, 20);
  r.arc(0, W, ca, Math.PI * 1.5, Math.PI * 2, 20);

  return r.geometry();
}

// --------------------------------------------------------------- goals

/** A cylinder spanning two points — the whole frame is built from these and
 *  then merged, so a goal is one geometry and one material. */
const UP = new THREE.Vector3(0, 1, 0);
function rod(a, b, radius, segments = 10) {
  const dir = new THREE.Vector3().subVectors(b, a);
  const len = dir.length();
  const g = new THREE.CylinderGeometry(radius, radius, len, segments, 1);
  g.applyQuaternion(new THREE.Quaternion().setFromUnitVectors(UP, dir.clone().normalize()));
  g.translate(a.x + dir.x / 2, a.y + dir.y / 2, a.z + dir.z / 2);
  return g;
}

function buildGoal(end) {
  const A = goalAnchors(end);
  const pr = MARKS.goal.postRadius;
  const parts = [
    rod(A.postL, A.barL, pr, 14),            // posts
    rod(A.postR, A.barR, pr, 14),
    rod(A.barL, A.barR, pr, 14),             // crossbar
    rod(A.backBaseL, A.backTopL, pr * 0.6, 8),   // rear stanchions
    rod(A.backBaseR, A.backTopR, pr * 0.6, 8),
    rod(A.barL, A.backTopL, pr * 0.55, 8),   // sloping side rails
    rod(A.barR, A.backTopR, pr * 0.55, 8),
    rod(A.backTopL, A.backTopR, pr * 0.55, 8),   // rear top rail
    rod(A.postL, A.backBaseL, pr * 0.5, 8),  // ground rails
    rod(A.postR, A.backBaseR, pr * 0.5, 8),
    rod(A.backBaseL, A.backBaseR, pr * 0.5, 8),
  ];
  const merged = mergeGeometries(parts, false);
  for (const p of parts) p.dispose();
  return merged;
}

// ------------------------------------------------------------- labels

/** What the annotation layer says. Dimensions only — this is a scale drawing,
 *  and the numbers are the Laws', not ours, so they carry no provenance chip. */
const LABELS = [
  { at: [CENTRE[0], CENTRE[1] - 4.6], text: '9.15 M' },
  { at: [MARKS.penaltyArea.depth / 2, CENTRE[1] - MARKS.penaltyArea.width / 2 - 2.4], text: '16.5 M' },
  { at: [MARKS.penaltyArea.depth + 3.4, CENTRE[1]], text: '40.32 M' },
  { at: [MARKS.penaltySpot, CENTRE[1] + 2.2], text: '11 M' },
  { at: [PITCH.length - MARKS.goalArea.depth / 2, CENTRE[1] - MARKS.goalArea.width / 2 - 2.2], text: '5.5 M' },
  { at: [-2.6, CENTRE[1]], text: '7.32 × 2.44 M' },
  { at: [CENTRE[0], -3.2], text: '105 × 68 M' },
];

// -------------------------------------------------------- createPitch

/**
 * @param {THREE.Scene|null} scene   the pitch adds itself to it; null for tests
 * @param {object} [opts]
 * @param {number} [opts.opacity]      master opacity for markings and frames
 * @param {number} [opts.lineOpacity]  base opacity of the painted markings
 * @param {boolean} [opts.showLabels]  the dimension annotation layer
 * @param {number} [opts.stripes]      mown bands across the length
 * @param {boolean} [opts.goals]       goal frames
 * @param {boolean} [opts.lights]      the darkroom rig, parented to the group
 * @param {boolean} [opts.atmosphere]  set scene background and fog
 * @returns {{group, lights, setOpacity, setLabels, dispose}}
 */
export function createPitch(scene, opts = {}) {
  const {
    opacity = 1,
    lineOpacity = 0.86,
    showLabels = false,
    stripes = 6,
    goals = true,
    lights = true,
    atmosphere = true,
    runoff = MARKS.runoff,
  } = opts;

  const group = new THREE.Group();
  group.name = 'pitch';
  const managed = [];                  // { mat, base } for setOpacity
  const owned = { geometries: [], materials: [], textures: [] };

  // ---- ground ----
  const tex = groundTexture({ stripes, runoff });
  const groundGeo = new THREE.PlaneGeometry(
    PITCH.length + runoff * 2, PITCH.width + runoff * 2);
  const groundMat = new THREE.MeshStandardMaterial({
    map: tex, roughness: 0.96, metalness: 0,
  });
  const ground = new THREE.Mesh(groundGeo, groundMat);
  ground.rotation.x = -Math.PI / 2;
  ground.position.set(PITCH.length / 2, 0, PITCH.width / 2);
  ground.receiveShadow = false;
  group.add(ground);
  owned.geometries.push(groundGeo);
  owned.materials.push(groundMat);
  owned.textures.push(tex);

  // ---- markings ----
  const markGeo = buildMarkings();
  const markMat = new THREE.MeshBasicMaterial({
    color: T.bone, transparent: true, opacity: lineOpacity * opacity,
    side: THREE.DoubleSide, depthWrite: false,
    polygonOffset: true, polygonOffsetFactor: -2, polygonOffsetUnits: -2,
  });
  const markings = new THREE.Mesh(markGeo, markMat);
  markings.position.y = 0.02;          // paint sits on the grass, not in it
  markings.renderOrder = 4;
  group.add(markings);
  owned.geometries.push(markGeo);
  owned.materials.push(markMat);
  managed.push({ mat: markMat, base: lineOpacity });

  // ---- goal frames ----
  if (goals) {
    const goalMat = new THREE.MeshStandardMaterial({
      color: T.bone, roughness: 0.42, metalness: 0.18,
      emissive: T.amber2, emissiveIntensity: 0.12,
      transparent: true, opacity,
    });
    owned.materials.push(goalMat);
    managed.push({ mat: goalMat, base: 1 });
    for (const end of ['left', 'right']) {
      const geo = buildGoal(end);
      const mesh = new THREE.Mesh(geo, goalMat);
      mesh.name = `goal:${end}`;
      group.add(mesh);
      owned.geometries.push(geo);
    }
  }

  // ---- darkroom rig ----
  // Deliberately not a stadium: one low warm key, two amber pools over the
  // thirds, and enough hemisphere to keep the coal from going flat black. No
  // shadow maps — the pieces carry their own contact shadow, and a 105 m
  // shadow camera costs more than it returns at this contrast.
  let rig = null;
  if (lights) {
    rig = new THREE.Group();
    rig.name = 'pitch:lights';
    rig.add(new THREE.HemisphereLight('#4a3f2e', '#0a0703', 0.55));
    const key = new THREE.DirectionalLight('#e8c98f', 0.85);
    key.position.set(-40, 90, 70);
    key.target.position.set(PITCH.length / 2, 0, PITCH.width / 2);
    rig.add(key, key.target);
    const rim = new THREE.DirectionalLight('#7d8fa8', 0.2);
    rim.position.set(150, 22, -70);
    rim.target.position.set(PITCH.length / 2, 0, PITCH.width / 2);
    rig.add(rim, rim.target);
    const poolA = new THREE.PointLight(T.amber2, 900, 0, 2);
    poolA.position.set(PITCH.length * 0.28, 26, PITCH.width / 2);
    const poolB = new THREE.PointLight(T.amber2, 900, 0, 2);
    poolB.position.set(PITCH.length * 0.72, 26, PITCH.width / 2);
    rig.add(poolA, poolB);
    group.add(rig);
  }

  // ---- dimension labels, built on first use ----
  let labelGroup = null;
  const buildLabels = () => {
    if (labelGroup) return labelGroup;
    labelGroup = new THREE.Group();
    labelGroup.name = 'pitch:labels';
    for (const l of LABELS) {
      const s = makeLabelSprite(l.text, { color: T.bone2, height: 1.5, opacity: 0.75 });
      s.position.copy(toWorld(l.at, 1.15));
      labelGroup.add(s);
    }
    group.add(labelGroup);
    return labelGroup;
  };
  if (showLabels) buildLabels();

  // ---- attach ----
  let prevFog = null, prevBg = null, touchedScene = false;
  if (scene) {
    scene.add(group);
    if (atmosphere) {
      touchedScene = true;
      prevFog = scene.fog; prevBg = scene.background;
      scene.background = new THREE.Color(T.coal);
      scene.fog = new THREE.Fog(T.coal, 120, 340);
    }
  }

  const setOpacity = (v) => {
    for (const m of managed) {
      m.mat.opacity = m.base * v;
      m.mat.visible = m.mat.opacity > 0.002;
    }
  };

  const setLabels = (on) => {
    if (!on && !labelGroup) return;
    buildLabels().visible = !!on;
  };

  const dispose = () => {
    if (labelGroup) for (const s of labelGroup.children) s.dispose?.();
    if (scene) scene.remove(group);
    group.clear();
    for (const g of owned.geometries) g.dispose();
    for (const m of owned.materials) m.dispose();
    for (const t of owned.textures) t.dispose();
    if (touchedScene) { scene.fog = prevFog; scene.background = prevBg; }
  };

  return { group, lights: rig, setOpacity, setLabels, dispose };
}
