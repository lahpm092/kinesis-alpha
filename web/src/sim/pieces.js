// The players are chess pieces. Not a stylistic joke: a piece has a silhouette
// that survives being 2 m tall on a 105 m pitch seen from a low camera, which a
// humanoid at that scale does not, and the six ranks give us a free visual
// encoding of tactical position that needs no legend.
//
// Two geometry sources, one contract. If /models/pieces.glb has been authored
// in Blender we use it; otherwise we lathe the same six profiles at runtime.
// Both paths are pushed through normalise() so every piece — whatever its
// source — has the same footprint radius and a height in the readable band.
// That is what lets the asset build land later without moving anything.

import * as THREE from 'three';
import { mergeGeometries } from 'three/examples/jsm/utils/BufferGeometryUtils.js';
import { T, sideColor } from '../core/theme.js';

/** Footprint radius, metres. Every piece is exactly this wide at the base, so
 *  two pieces at a given separation always overlap by the same amount and the
 *  engine's collision radius is one number rather than six. */
export const BASE_RADIUS = 0.45;

/** How far past the base a piece may overhang, as a multiple of BASE_RADIUS.
 *  The knight uses about 1.03 of it; the rest is headroom for the GLB. */
const MAX_OVERHANG = 1.15;

export const KINDS = ['pawn', 'knight', 'bishop', 'rook', 'queen', 'king'];

/**
 * Position → piece. Stated here and nowhere else.
 *
 *   GK  king    the one that cannot be replaced
 *   DF  rook    a fixed line
 *   MF  knight / bishop
 *   FW  queen   the piece that scores
 *   —   pawn    unclassified: a track we could not resolve to a position
 *
 * Midfield deliberately splits. A midfield rendered as eight identical knights
 * reads as a wall; alternating on a stable hash of the player id gives a mixed
 * rank that is still the same piece for the same player in every session.
 */
export const PIECE_FOR_POSITION = {
  GK: 'king', DF: 'rook', MF: 'knight', FW: 'queen',
};

/** Canonical heights, metres. Ordered by rank, all inside 1.7–2.2 m: below
 *  1.7 the piece is lost against the markings, above 2.2 the crowns start to
 *  occlude each other in a defensive block. */
const SPEC = {
  pawn:   { height: 1.72, bandY: 0.93 },
  rook:   { height: 1.80, bandY: 0.76 },
  knight: { height: 1.90, bandY: 0.74 },
  bishop: { height: 1.98, bandY: 0.89 },
  queen:  { height: 2.08, bandY: 0.94 },
  king:   { height: 2.20, bandY: 1.00 },
};

// ---------------------------------------------------------------- profiles

/** A 2D profile in (radius, height) for THREE.LatheGeometry. Beziers rather
 *  than raw point lists because a chess profile is all fillets and coves, and
 *  a control point is the thing you actually want to nudge. */
class Profile {
  constructor() { this.pts = []; }

  _push(r, y) {
    const last = this.pts[this.pts.length - 1];
    if (last && Math.abs(last.x - r) < 1e-4 && Math.abs(last.y - y) < 1e-4) return;
    this.pts.push(new THREE.Vector2(Math.max(0, r), y));
  }

  at(r, y) { this._push(r, y); return this; }

  quad(cr, cy, er, ey, n = 10) {
    const s = this.pts[this.pts.length - 1];
    for (let i = 1; i <= n; i++) {
      const t = i / n, u = 1 - t;
      this._push(u * u * s.x + 2 * u * t * cr + t * t * er,
                 u * u * s.y + 2 * u * t * cy + t * t * ey);
    }
    return this;
  }

  cubic(c1r, c1y, c2r, c2y, er, ey, n = 16) {
    const s = this.pts[this.pts.length - 1];
    for (let i = 1; i <= n; i++) {
      const t = i / n, u = 1 - t;
      const a = u * u * u, b = 3 * u * u * t, c = 3 * u * t * t, d = t * t * t;
      this._push(a * s.x + b * c1r + c * c2r + d * er,
                 a * s.y + b * c1y + c * c2y + d * ey);
    }
    return this;
  }

  arc(cr, cy, rad, a0, a1, n = 14) {
    for (let i = 0; i <= n; i++) {
      const a = a0 + (a1 - a0) * (i / n);
      this._push(cr + rad * Math.cos(a), cy + rad * Math.sin(a));
    }
    return this;
  }

  lathe(segments = 48) { return new THREE.LatheGeometry(this.pts, segments); }
}

/** The foot every piece shares: flat sole out to the footprint radius, a
 *  vertical rim, then a round-over into the stem. Shared so the six pieces sit
 *  on the pitch as one family. */
function foot(p, { rim = 0.085, round = 0.11 } = {}) {
  p.at(0, 0).at(BASE_RADIUS, 0).at(BASE_RADIUS, rim);
  p.arc(BASE_RADIUS - round, rim, round, 0, Math.PI / 2, 8);
  return p;                           // ends at (0.34, 0.195)
}

const PROFILE = {
  pawn: () => foot(new Profile())
    .quad(0.24, 0.30, 0.155, 0.62)        // cove into the stem
    .at(0.140, 0.82)
    .quad(0.235, 0.86, 0.245, 0.945)      // collar
    .at(0.235, 0.99)
    .quad(0.185, 1.04, 0.132, 1.062)
    .arc(0, 1.36, 0.32, -1.222, Math.PI / 2, 20),   // ball head

  rook: () => foot(new Profile())
    .quad(0.300, 0.26, 0.285, 0.42)
    .at(0.272, 0.98)                      // column, barely tapered
    .quad(0.285, 1.16, 0.300, 1.30)
    .quad(0.335, 1.38, 0.395, 1.50)       // flare to the battlement
    .at(0.395, 1.60)
    .at(0.340, 1.62)                      // rim
    .at(0.310, 1.52)
    .at(0.300, 1.44)
    .at(0, 1.42),                         // hollow top

  bishop: () => foot(new Profile())
    .quad(0.245, 0.30, 0.165, 0.60)
    .at(0.150, 0.74)
    .quad(0.280, 0.78, 0.285, 0.86)       // collar
    .at(0.275, 0.92)
    .quad(0.200, 0.95, 0.175, 1.02)
    .cubic(0.290, 1.14, 0.278, 1.44, 0.150, 1.68)   // mitre
    .quad(0.115, 1.72, 0.090, 1.76)                 // neck, no reversal: a
    .arc(0, 1.85, 0.098, -1.0, Math.PI / 2, 16),    // notch here reads as dirt

  knight: () => foot(new Profile())
    .quad(0.290, 0.28, 0.255, 0.46)
    .at(0.250, 0.62)
    .quad(0.325, 0.66, 0.325, 0.74)       // collar the head sits on
    .at(0.305, 0.79)
    .quad(0.220, 0.82, 0.200, 0.86)
    .at(0, 0.86),

  queen: () => foot(new Profile())
    .quad(0.250, 0.30, 0.165, 0.62)
    .at(0.145, 0.80)
    .quad(0.265, 0.84, 0.265, 0.93)       // collar
    .at(0.250, 0.99)
    .quad(0.185, 1.02, 0.175, 1.10)
    .cubic(0.200, 1.30, 0.300, 1.44, 0.355, 1.62)   // flare into the coronet
    .at(0.365, 1.72)
    .at(0.305, 1.745)
    .at(0.285, 1.66)
    .at(0.270, 1.60)
    .at(0.100, 1.58)
    .at(0.075, 1.70)
    .arc(0, 1.83, 0.135, -1.047, Math.PI / 2, 14),  // finial

  king: () => foot(new Profile())
    .quad(0.255, 0.30, 0.175, 0.64)
    .at(0.155, 0.84)
    .quad(0.275, 0.88, 0.275, 0.97)       // collar
    .at(0.260, 1.03)
    .quad(0.190, 1.06, 0.185, 1.14)
    .cubic(0.210, 1.36, 0.300, 1.48, 0.340, 1.66)
    .at(0.350, 1.78)                      // crown band
    .at(0.300, 1.82)
    .at(0.285, 1.74)
    .at(0.120, 1.72)
    .at(0.085, 1.80)
    .at(0, 1.84),
};

// ------------------------------------------------------ non-lathed detail

/** The rook's crenellations. A lathed rook is a cylinder; the notches are the
 *  whole silhouette, so they are worth six extra boxes. */
function rookMerlons(n = 6) {
  const out = [];
  for (let k = 0; k < n; k++) {
    const g = new THREE.BoxGeometry(0.13, 0.21, 0.17);
    g.translate(0.35, 1.705, 0);
    g.rotateY((k / n) * Math.PI * 2);
    out.push(g);
  }
  return out;
}

/** The knight's head, in profile, extruded across the piece — the one shape a
 *  lathe cannot make. Local +x is the direction the piece faces; the outline is
 *  wound counter-clockwise so ExtrudeGeometry's caps face outward. */
const KNIGHT_HEAD = [
  [0.11, 0.00],   // front of the neck, at the pedestal
  [0.07, 0.10],
  [0.05, 0.24],   // throat
  [0.14, 0.38],
  [0.24, 0.45],   // jaw
  [0.38, 0.44],
  [0.43, 0.53],   // muzzle
  [0.39, 0.65],
  [0.29, 0.80],   // nose bridge
  [0.15, 0.93],   // brow
  [0.09, 1.10],   // near ear
  [0.00, 0.97],   // between the ears
  [-0.09, 1.12],  // far ear
  [-0.11, 1.00],
  [-0.20, 0.96],  // mane
  [-0.19, 0.86],
  [-0.27, 0.80],
  [-0.25, 0.72],
  [-0.30, 0.52],
  [-0.31, 0.26],
  [-0.27, 0.00],  // back of the neck
];

function knightHead() {
  const shape = new THREE.Shape(KNIGHT_HEAD.map(([x, y]) => new THREE.Vector2(x, y)));
  const g = new THREE.ExtrudeGeometry(shape, {
    depth: 0.30, curveSegments: 4,
    bevelEnabled: true, bevelThickness: 0.022, bevelSize: 0.022, bevelSegments: 2,
  });
  g.translate(0, 0.78, -0.15);          // sit on the collar, centred across z
  return g;
}

/** The queen's coronet: eight points, splayed. */
function queenCoronet(n = 8) {
  const out = [];
  for (let k = 0; k < n; k++) {
    const g = new THREE.ConeGeometry(0.06, 0.26, 6);
    g.rotateZ(-0.18);                   // splay outward before it is swung round
    g.translate(0.325, 1.83, 0);
    g.rotateY((k / n) * Math.PI * 2);
    out.push(g);
  }
  return out;
}

/** The king's cross. It is the only thing that separates him from the queen at
 *  distance, so it is deliberately heavier than a real piece's would be — at
 *  a 60 m camera a scale-accurate cross is two pixels of nothing. */
function kingCross() {
  const t = 0.115;                       // limb thickness, both across and deep
  const stem = new THREE.BoxGeometry(t, 0.46, t);
  stem.translate(0, 1.97, 0);            // 1.74 → 2.20
  const arm = new THREE.BoxGeometry(0.40, t, t);
  arm.translate(0, 2.03, 0);
  const knop = new THREE.SphereGeometry(0.10, 14, 10);
  knop.translate(0, 1.78, 0);
  return [stem, arm, knop];
}

const EXTRAS = {
  rook: rookMerlons,
  knight: () => [knightHead()],
  queen: queenCoronet,
  king: kingCross,
};

// -------------------------------------------------------------- normalise

/** Bounds of the part of a piece that stands on the ground. Used both to find
 *  the axis and to measure the footprint, because the base — not the widest
 *  point — is what occupies space on the pitch. */
function baseBounds(geo, minY, height) {
  const pos = geo.attributes.position;
  const slab = minY + height * 0.2;
  let x0 = Infinity, x1 = -Infinity, z0 = Infinity, z1 = -Infinity, r = 0;
  for (let i = 0; i < pos.count; i++) {
    if (pos.getY(i) > slab) continue;
    const x = pos.getX(i), z = pos.getZ(i);
    if (x < x0) x0 = x; if (x > x1) x1 = x;
    if (z < z0) z0 = z; if (z > z1) z1 = z;
  }
  if (!Number.isFinite(x0)) return null;
  // Radius about the base's own centre, so an off-axis model is measured fairly.
  const cx = (x0 + x1) / 2, cz = (z0 + z1) / 2;
  for (let i = 0; i < pos.count; i++) {
    if (pos.getY(i) > slab) continue;
    r = Math.max(r, Math.hypot(pos.getX(i) - cx, pos.getZ(i) - cz));
  }
  return { cx, cz, r };
}

/**
 * Force a piece — lathed here or authored in Blender — onto the shared
 * contract: base on y = 0, axis through the origin, exactly `spec.height`
 * tall, base exactly BASE_RADIUS across. Height is set with a uniform scale so
 * the modelled proportions survive; the residual footprint error is then taken
 * out in xz alone, a fraction of a percent for our own profiles and the price
 * of a GLB dropping in later without moving anything.
 *
 * The *base* is normalised, not the widest point: the knight's muzzle reaches
 * further from the axis than his plinth does, as it does on a real piece, and
 * matching overall width instead would leave him standing on a visibly smaller
 * foot than the other five. Gross overhang is still capped — a third-party
 * asset does not get to be twice as wide as everything else.
 */
function normalise(geo, spec) {
  geo.computeBoundingBox();
  const bb = geo.boundingBox;
  const h = (bb.max.y - bb.min.y) || 1;
  const pos = geo.attributes.position;

  const base = baseBounds(geo, bb.min.y, h) ||
    { cx: (bb.min.x + bb.max.x) / 2, cz: (bb.min.z + bb.max.z) / 2, r: BASE_RADIUS };
  geo.translate(-base.cx, -bb.min.y, -base.cz);

  const s = spec.height / h;
  geo.scale(s, s, s);

  const rBase = base.r * s;
  if (rBase > 1e-4) {
    const k = BASE_RADIUS / rBase;
    geo.scale(k, 1, k);
  }

  let rMax = 0;
  for (let i = 0; i < pos.count; i++) rMax = Math.max(rMax, Math.hypot(pos.getX(i), pos.getZ(i)));
  const ceiling = BASE_RADIUS * MAX_OVERHANG;
  if (rMax > ceiling) {
    const k = ceiling / rMax;
    geo.scale(k, 1, k);
  }

  geo.computeBoundingBox();
  geo.computeBoundingSphere();
  return geo;
}

/** Widest horizontal extent within a slab at height `y` — how the team band
 *  finds the surface to hug without either source declaring its own radius. */
function radiusAt(geo, y) {
  const pos = geo.attributes.position;
  for (const tol of [0.05, 0.10, 0.18, 0.30]) {
    let r = 0;
    for (let i = 0; i < pos.count; i++) {
      if (Math.abs(pos.getY(i) - y) > tol) continue;
      r = Math.max(r, Math.hypot(pos.getX(i), pos.getZ(i)));
    }
    if (r > 0.02) return r;
  }
  return 0.2;
}

/** mergeGeometries refuses a mix of indexed and non-indexed inputs, and
 *  ExtrudeGeometry — the knight's head — is the one primitive that comes back
 *  non-indexed. A pass-through index costs nothing and avoids mergeVertices,
 *  which would weld the head's hard edges. */
function ensureIndexed(geo) {
  if (geo.index) return geo;
  const n = geo.attributes.position.count;
  const idx = n > 65535 ? new Uint32Array(n) : new Uint16Array(n);
  for (let i = 0; i < n; i++) idx[i] = i;
  geo.setIndex(new THREE.BufferAttribute(idx, 1));
  return geo;
}

function buildProcedural(kind) {
  const spec = SPEC[kind];
  const parts = [PROFILE[kind]().lathe(48)];
  if (EXTRAS[kind]) parts.push(...EXTRAS[kind]());
  for (const p of parts) ensureIndexed(p);
  const merged = parts.length === 1 ? parts[0] : mergeGeometries(parts, false);
  if (merged !== parts[0]) for (const p of parts) p.dispose();
  merged.name = `piece:${kind}`;
  return normalise(merged, spec);
}

// --------------------------------------------------------------- registry

// One geometry per kind for the whole app: a match is 22 pieces and six
// geometries. Filled lazily by makePiece, or up front by loadPieces.
const REGISTRY = new Map();     // kind -> { geo, band: { y, r }, source }
let LOAD = null;                // in-flight/settled loadPieces promise, per url
let LOADED_URL = null;

function register(kind, geo, source) {
  const prev = REGISTRY.get(kind);
  if (prev) prev.geo.dispose();
  const spec = SPEC[kind];
  REGISTRY.set(kind, {
    geo, source,
    band: { y: spec.bandY, r: radiusAt(geo, spec.bandY) + 0.008 },
    bandGeo: null,
  });
  return REGISTRY.get(kind);
}

function entryFor(kind) {
  const k = SPEC[kind] ? kind : 'pawn';
  return REGISTRY.get(k) || register(k, buildProcedural(k), 'procedural');
}

/** The geometry a scene should render for `kind`. Never blocks: if loadPieces
 *  has not run or the GLB is absent, the lathed piece is built on demand. */
export function geometryFor(kind) { return entryFor(kind).geo; }

/**
 * Try the Blender-authored asset, fall back to the lathe.
 * @returns {Promise<{get(kind): THREE.BufferGeometry, source: string,
 *                    sources: Record<string,string>}>}
 *
 * A missing GLB is a normal state, not an error — the app ships before the
 * asset build does — so this resolves either way and reports which source each
 * kind actually came from.
 */
// Same base-relative resolution as core/data.js, inlined so that sim/ keeps no
// dependency on core/ and stays importable from the node selftests.
const BASE = (import.meta.env && import.meta.env.BASE_URL) || '/';
const PIECES_URL = BASE.replace(/\/$/, '') + '/models/pieces.glb';

export async function loadPieces(url = PIECES_URL) {
  if (LOAD && LOADED_URL === url) return LOAD;
  LOADED_URL = url;
  LOAD = (async () => {
    try {
      const res = await fetch(url);
      if (res.ok) {
        const buf = await res.arrayBuffer();
        // A dev server that falls back to index.html for unknown paths answers
        // 200 with HTML; only a real binary glTF starts with the glTF magic.
        if (buf.byteLength > 12 && new DataView(buf).getUint32(0, true) === 0x46546C67) {
          const { GLTFLoader } = await import('three/examples/jsm/loaders/GLTFLoader.js');
          const gltf = await new Promise((ok, no) =>
            new GLTFLoader().parse(buf, '', ok, no));
          adoptGltf(gltf.scene);
        }
      }
    } catch (_) {
      // fall through to the lathe
    }
    for (const kind of KINDS) entryFor(kind);
    const sources = {};
    for (const kind of KINDS) sources[kind] = REGISTRY.get(kind).source;
    const distinct = new Set(Object.values(sources));
    return {
      get: geometryFor,
      sources,
      source: distinct.size === 1 ? [...distinct][0] : 'mixed',
    };
  })();
  return LOAD;
}

/** Pull one mesh per kind out of a loaded scene, baking its world transform in
 *  so however the piece was parented in Blender it lands the same way here. */
function adoptGltf(root) {
  root.updateMatrixWorld(true);
  const found = new Map();
  root.traverse((o) => {
    if (!o.isMesh || !o.geometry) return;
    const name = (o.name || '').toLowerCase();
    const kind = KINDS.find((k) => name === k || name.includes(k));
    if (!kind || found.has(kind)) return;
    const geo = o.geometry.clone();
    geo.applyMatrix4(o.matrixWorld);
    for (const attr of Object.keys(geo.attributes))
      if (attr !== 'position' && attr !== 'normal' && attr !== 'uv')
        geo.deleteAttribute(attr);
    found.set(kind, geo);
  });
  for (const [kind, geo] of found) register(kind, normalise(geo, SPEC[kind]), 'glb');
}

// ------------------------------------------------------- shared resources

const SHARED = {};

function radialTexture(stops, size = 128) {
  const c = document.createElement('canvas');
  c.width = c.height = size;
  const x = c.getContext('2d');
  const h = size / 2;
  const g = x.createRadialGradient(h, h, 0, h, h, h);
  for (const [t, col] of stops) g.addColorStop(t, col);
  x.fillStyle = g;
  x.fillRect(0, 0, size, size);
  const tex = new THREE.CanvasTexture(c);
  tex.colorSpace = THREE.SRGBColorSpace;
  return tex;
}

function shared() {
  if (SHARED.ready) return SHARED;
  SHARED.shadowTex = radialTexture([
    [0, 'rgba(0,0,0,0.58)'], [0.45, 'rgba(0,0,0,0.34)'], [1, 'rgba(0,0,0,0)']]);
  SHARED.shadowGeo = new THREE.PlaneGeometry(1.55, 1.55);
  SHARED.shadowMat = new THREE.MeshBasicMaterial({
    map: SHARED.shadowTex, transparent: true, depthWrite: false, color: 0x000000,
  });
  SHARED.ringGeo = new THREE.RingGeometry(0.60, 0.75, 48);
  SHARED.ringMat = new THREE.MeshBasicMaterial({
    color: T.amber, transparent: true, opacity: 0.9,
    side: THREE.DoubleSide, depthWrite: false,
  });
  // The ring alone turned out to read fine even from the simulator's low
  // camera, so the second cue is a soft bloom rather than a column of light: a
  // cylinder of glow silhouettes as a hard-edged box at grazing angles, and a
  // camera-facing sprite cannot.
  SHARED.glowTex = radialTexture([
    [0, 'rgba(255,255,255,0.85)'], [0.35, 'rgba(255,255,255,0.3)'],
    [1, 'rgba(255,255,255,0)']]);
  SHARED.glowMat = new THREE.SpriteMaterial({
    map: SHARED.glowTex, color: T.amber, transparent: true, opacity: 0.5,
    depthWrite: false, blending: THREE.AdditiveBlending,
  });
  SHARED.ready = true;
  return SHARED;
}

// ------------------------------------------------------------- text label

const LABEL_W = 512, LABEL_H = 128;

/**
 * Camera-facing mono caption. Shared with sim/pitch.js so the pitch dimensions
 * and the players' numbers are set in the same face at the same weight.
 * The canvas is only repainted when the string actually changes.
 */
export function makeLabelSprite(text = '', {
  color = T.bone, height = 1.05, opacity = 0.92,
} = {}) {
  const canvas = document.createElement('canvas');
  canvas.width = LABEL_W; canvas.height = LABEL_H;
  const ctx = canvas.getContext('2d');
  const tex = new THREE.CanvasTexture(canvas);
  tex.colorSpace = THREE.SRGBColorSpace;
  tex.anisotropy = 2;
  const mat = new THREE.SpriteMaterial({
    map: tex, transparent: true, opacity, depthWrite: false,
  });
  const sprite = new THREE.Sprite(mat);
  sprite.scale.set(height * (LABEL_W / LABEL_H), height, 1);
  sprite.renderOrder = 12;

  let last = null;
  sprite.setText = (s) => {
    const str = s == null ? '' : String(s);
    if (str === last) return sprite;
    last = str;
    ctx.clearRect(0, 0, LABEL_W, LABEL_H);
    ctx.font = '500 46px ui-monospace, "SF Mono", Menlo, monospace';
    try { ctx.letterSpacing = '7px'; } catch (_) { /* older engines */ }
    ctx.textAlign = 'center';
    ctx.textBaseline = 'middle';
    ctx.fillStyle = color;
    ctx.fillText(str, LABEL_W / 2, LABEL_H / 2 + 2);
    tex.needsUpdate = true;
    sprite.visible = str.length > 0;
    return sprite;
  };
  sprite.dispose = () => { tex.dispose(); mat.dispose(); };
  sprite.setText(text);
  return sprite;
}

// -------------------------------------------------------------- makePiece

const mix = (a, b, t) => new THREE.Color(a).lerp(new THREE.Color(b), t);

/**
 * @param {string} kind  one of KINDS
 * @param {object} opts
 * @param {string} [opts.color]  the player's kit colour — carried by the band
 * @param {'a'|'b'} [opts.side]  a is the light set, b the dark set
 * @param {string} [opts.label]  floating caption, usually the shirt number
 * @returns {THREE.Group} with setHighlight / setLabel / setHeading / dispose
 *
 * Light-and-dark bodies with a kit-coloured band, rather than two fully
 * kit-coloured sets: at pitch scale a saturated body loses its own silhouette
 * in the darkroom, whereas bone-against-coal separates the sides at any
 * distance and the band still says which club.
 */
export function makePiece(kind, { color, side = 'a', label = '', highlight = false } = {}) {
  const k = SPEC[kind] ? kind : 'pawn';
  const entry = entryFor(k);
  const spec = SPEC[k];
  const S = shared();
  const kit = new THREE.Color(color || sideColor(side));

  const g = new THREE.Group();
  g.name = `piece:${k}:${side}`;

  // ---- body ----
  const light = side === 'a';
  const bodyMat = new THREE.MeshStandardMaterial({
    color: light ? mix(T.bone, kit, 0.16) : mix(T.coal3, kit, 0.22),
    roughness: light ? 0.58 : 0.5,
    metalness: 0.04,
    emissive: kit,
    // The dark set needs a little self-light or it disappears between the
    // amber pools; the light set is already carrying the key.
    emissiveIntensity: light ? 0.045 : 0.11,
  });
  const body = new THREE.Mesh(entry.geo, bodyMat);
  body.name = 'body';
  g.add(body);

  // ---- team band ----
  if (!entry.bandGeo) {
    entry.bandGeo = new THREE.TorusGeometry(entry.band.r, 0.042, 8, 30);
    entry.bandGeo.rotateX(-Math.PI / 2);
  }
  const bandMat = new THREE.MeshStandardMaterial({
    color: kit, emissive: kit, emissiveIntensity: 0.35,
    roughness: 0.38, metalness: 0.1,
  });
  const band = new THREE.Mesh(entry.bandGeo, bandMat);
  band.name = 'band';
  band.position.y = entry.band.y;
  g.add(band);

  // ---- contact shadow ----
  const shadow = new THREE.Mesh(S.shadowGeo, S.shadowMat);
  shadow.rotation.x = -Math.PI / 2;
  shadow.position.y = 0.012;
  shadow.renderOrder = 2;
  g.add(shadow);

  // ---- selection / on-ball cue ----
  const ring = new THREE.Mesh(S.ringGeo, S.ringMat);
  ring.rotation.x = -Math.PI / 2;
  ring.position.y = 0.03;
  ring.renderOrder = 8;
  ring.visible = false;
  const glow = new THREE.Sprite(S.glowMat);
  glow.scale.set(2.0, 1.25, 1);
  glow.position.y = 0.5;
  glow.renderOrder = 7;
  glow.visible = false;
  g.add(ring, glow);

  // ---- label slot ----
  const labelSlot = new THREE.Object3D();
  labelSlot.position.y = spec.height + 0.55;
  g.add(labelSlot);

  let sprite = null;
  g.setLabel = (text) => {
    if (!sprite) {
      sprite = makeLabelSprite('', { color: light ? T.bone : T.bone2, height: 0.95 });
      labelSlot.add(sprite);
    }
    sprite.setText(text);
    return g;
  };

  let on = false;
  g.setHighlight = (v) => {
    v = !!v;
    if (v === on) return g;
    on = v;
    ring.visible = glow.visible = v;
    bandMat.emissiveIntensity = v ? 0.95 : 0.35;
    bodyMat.emissiveIntensity = v ? (light ? 0.16 : 0.30) : (light ? 0.045 : 0.11);
    return g;
  };

  // Heading is atan2(dy, dx) in pitch coordinates and world z is pitch y, so
  // the rotation about world +y is negated. Done here so no scene re-derives it.
  g.setHeading = (rad) => { g.rotation.y = -rad; return g; };

  /** Frees only what this piece owns. Geometry is shared between every piece
   *  of the same kind; call disposeShared() when the whole scene goes away. */
  g.dispose = () => {
    bodyMat.dispose();
    bandMat.dispose();
    if (sprite) sprite.dispose();
  };

  g.userData = {
    kind: k, side, color: `#${kit.getHexString()}`,
    height: spec.height, radius: BASE_RADIUS,
    source: entry.source, labelSlot,
  };

  if (label) g.setLabel(label);
  if (highlight) g.setHighlight(true);
  return g;
}

/** Stable 32-bit hash of a player id — the midfield knight/bishop coin toss
 *  has to give the same answer in every session and on every machine. */
function hash(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < str.length; i++) {
    h ^= str.charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}

/**
 * @param {string} position  GK | DF | MF | FW, or anything else
 * @param {string} [seed]    the player id; only used to split midfield
 */
export function pieceForPosition(position, seed = '') {
  const kind = PIECE_FOR_POSITION[position];
  if (!kind) return 'pawn';
  if (kind === 'knight' && seed && hash(seed) % 2 === 1) return 'bishop';
  return kind;
}

/** Frees the per-kind geometry and the resources every piece borrows. Call it
 *  when the simulator scene tears down, after disposing the pieces themselves. */
export function disposeShared() {
  for (const entry of REGISTRY.values()) {
    entry.geo.dispose();
    if (entry.bandGeo) entry.bandGeo.dispose();
  }
  REGISTRY.clear();
  LOAD = null;
  LOADED_URL = null;
  if (!SHARED.ready) return;
  SHARED.shadowGeo.dispose();
  SHARED.shadowMat.dispose();
  SHARED.shadowTex.dispose();
  SHARED.ringGeo.dispose();
  SHARED.ringMat.dispose();
  SHARED.glowMat.dispose();
  SHARED.glowTex.dispose();
  SHARED.ready = false;
  SHARED.shadowTex = null;
  SHARED.glowTex = null;
}
