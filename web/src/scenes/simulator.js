// The Simulator — the section that owns a three.js scene, a Rapier world and a
// Match, and puts measured players inside all three.
//
// The division of labour is the one in docs/SIM-CONTRACT.md and it is strict:
// sim/engine.js decides the football, sim/physics.js owns the ball and the
// nets, sim/pitch.js and sim/pieces.js draw. This file is UI and glue. It never
// computes a performance number — it spends the ones stage07 wrote into
// `player.sim`, and says where each of them came from.
//
// Three things here are worth reading before changing anything:
//
//  1. The match is fixed-stepped at 1/60 off an accumulator, decoupled from
//     rAF. 16× runs sixteen times as many steps, never a step sixteen times as
//     large, because a large dt is a different match, not a faster one.
//
//  2. The engine and Rapier share one ball. engine.js owns that handover: it
//     reads the adapter while the ball is free and nobody has kicked it, and
//     pushes whenever it has authored the ball itself — a pass, a shot, a
//     save, a restart. `syncBall()` below is the belt-and-braces check that the
//     two agree at the end of every step; it should push almost nothing.
//
//  3. Anything on the pitch that is not a measured person is marked. A squad
//     short of 22 profiles is filled from the cohort median, those pieces are
//     labelled SYN, coloured with the modelled violet, and every figure they
//     carry wears a modelled chip.

import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

import { Match } from '../sim/engine.js';
import { aimSigma, chooseAim } from '../sim/aiming.js';
import { LAWS } from '../sim/rules.js';
import { createPhysics, initRapier, BALL_RADIUS } from '../sim/physics.js';
import { createPitch, PITCH, MARKS } from '../sim/pitch.js';
import { loadPieces, makePiece, pieceForPosition, disposeShared } from '../sim/pieces.js';
import { createAimZones, drawAimFan } from '../sim/aimviz.js';

import { el, clear, panel, prov, chipRow, metricRow } from '../core/ui.js';
import { emptyNotice } from '../core/data.js';
import { T, sideColor } from '../core/theme.js';

// ---------------------------------------------------------------------------
// Constants
// ---------------------------------------------------------------------------

/** The simulation's own timestep. The same figure as sim/physics.js's fixedDt,
 *  so one engine step is exactly one Rapier step. */
const FIXED = 1 / 60;

/** Mirrors the set engine.js's assertSim() demands. A profile missing any of
 *  these cannot be fielded, so the gap is filled and the fill is recorded. */
const SIM_KEYS = ['v_max', 'a_max', 'd_max', 'endurance', 'pass_acc', 'pass_range',
                  'control', 'vision', 'agility', 'press_resist'];

/** The formation engine.js fields (its SLOTS table): 4-3-3 with a keeper.
 *  Stated here so the auto-pick asks for the positions the engine will use. */
const FORMATION_NEED = { GK: 1, DF: 4, MF: 3, FW: 3 };
const XI = 11;

const SPEEDS = [0.5, 1, 4, 16];

/** Period lengths offered. A real 45 minutes is on the list because the laws
 *  and the stamina model are written for it; the short options exist so a
 *  reader can watch a whole match inside a web page. */
const PERIODS = [
  { value: 180, label: '3 min' },
  { value: 300, label: '5 min' },
  { value: 45 * 60, label: '45 min' },
];

/** Wall-clock budget for stepping inside one animation frame. At 16× the match
 *  asks for sixteen steps a frame; when that costs more than this the frame
 *  stops early and the HUD reports the speed actually achieved. */
const STEP_BUDGET_MS = 11;
const MAX_STEPS_PER_FRAME = 40;

// The stall watchdog.
//
// A liveness backstop, not a workaround for a known bug. The two deadlocks that
// used to fire here — the engine reading the Rapier ball over its own kick, and
// a keeper with no pass inside `pass_range` holding the ball forever — are
// fixed in sim/engine.js (`_ballDirty`, and the `!best` clearance in
// `_carryDecide`). Measured after the fix: six seeds, 45 minutes of match time
// each, longest dead ball 2.7 s. This stays because a motionless pitch is the
// one failure a reader cannot diagnose, and because the pipeline can hand the
// engine parameter combinations nobody has run yet.
//
// Both thresholds are far outside anything lawful: Law 12 gives a keeper six
// seconds, and no restart in rules.js waits longer than `restartTimeout` plus
// its delay.
const AIM_PERIOD = 0.18;      // seconds between recomputations of the aim field
const AIM_DRAW_RANGE = 36;    // m — a little beyond where the engine will shoot
const STALL_SECONDS = 25;
const STALL_MOVE = 0.25;      // metres the ball must cover to count as alive

/** A reference senior outfield athlete, used only when the pipeline has
 *  produced nothing at all and there is no cohort to take a median from. These
 *  are not measurements and are never presented as any person's numbers: every
 *  piece built from them is synthetic, labelled SYN and chipped modelled. */
const REFERENCE_SIM = Object.freeze({
  v_max: 7.6, a_max: 4.4, d_max: 5.0, endurance: 0.62, pass_acc: 0.80,
  pass_range: 17.0, control: 0.55, vision: 0.55, agility: 0.55, press_resist: 0.50,
});

/** UI names for the ten simulator parameters. The catalogue owns the label of
 *  the *metric* each is drawn from; this is only the name of the knob. */
const SIM_LABEL = {
  v_max: 'Top speed', a_max: 'Acceleration ceiling', d_max: 'Braking ceiling',
  endurance: 'Endurance', pass_acc: 'Pass accuracy', pass_range: 'Pass range',
  control: 'First touch', vision: 'Scan rate', agility: 'Agility',
  press_resist: 'Press resistance',
};

/** The three ceilings a bench row has room for, and their short captions. */
const BENCH_KEYS = ['v_max', 'a_max', 'pass_acc'];
const BENCH_SHORT = { v_max: 'top speed', a_max: 'accel', pass_acc: 'pass acc' };

const GLYPH = { king: '♚', queen: '♛', rook: '♜',
                bishop: '♝', knight: '♞', pawn: '♟' };

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const lerp = (a, b, t) => a + (b - a) * t;
const wrapPi = (a) => {
  let r = a;
  while (r > Math.PI) r -= 2 * Math.PI;
  while (r < -Math.PI) r += 2 * Math.PI;
  return r;
};
const lerpAngle = (a, b, t) => a + wrapPi(b - a) * t;

// ---------------------------------------------------------------------------
// Styles. Scoped to .sim-* so nothing here can reach another scene.
// ---------------------------------------------------------------------------

const CSS = `
.sim-bar { display: flex; flex-wrap: wrap; align-items: flex-end; gap: 18px;
  padding-bottom: 16px; margin-bottom: 16px;
  border-bottom: 1px solid var(--coal-hair); }
.sim-group { display: grid; gap: 6px; }
.sim-group > label { font-family: var(--mono); font-size: 9px; letter-spacing: 0.2em;
  text-transform: uppercase; color: var(--bone-2); }
.sim-btns { display: flex; gap: 8px; align-items: center; }
.sim-seed { width: 94px; }
.sim-pending { font-family: var(--mono); font-size: 9.5px; letter-spacing: 0.12em;
  text-transform: uppercase; color: var(--amber); max-width: 12em; line-height: 1.4; }

.sim-grid { display: grid; grid-template-columns: minmax(252px, 23%) 1fr;
  gap: clamp(14px, 1.6vw, 22px); align-items: start; }
@media (max-width: 1100px) { .sim-grid { grid-template-columns: 1fr; } }

/* ---- bench ---- */
.sim-bench { border: 1px solid var(--coal-hair); background: var(--coal); }
.sim-bench-head { padding: 12px; border-bottom: 1px solid var(--coal-hair); }
.sim-bench-count { font-family: var(--mono); font-size: 10px; color: var(--bone-2);
  letter-spacing: 0.1em; margin-bottom: 9px; display: flex; justify-content: space-between; }
.sim-bench-count b { color: var(--bone); font-weight: 400; }
.sim-bench-list { max-height: 540px; overflow-y: auto; }
.sim-row { display: grid; grid-template-columns: 20px minmax(0,1fr) 26px;
  column-gap: 9px; row-gap: 7px; align-items: center; width: 100%; text-align: left;
  padding: 9px 12px; background: transparent; border: 0;
  border-bottom: 1px solid var(--coal-hair); cursor: pointer; color: var(--bone);
  font-family: var(--serif); transition: background 0.15s; }
.sim-row:hover { background: var(--coal-2); }
.sim-row.sel { background: color-mix(in srgb, var(--amber) 12%, transparent); }
.sim-row-glyph { font-size: 16px; line-height: 1; color: var(--bone-2); }
.sim-row-name { min-width: 0; }
.sim-row-name b { display: block; font-weight: 400; font-size: 14px;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.sim-row-name i { display: block; font-style: normal; font-family: var(--mono);
  font-size: 9px; letter-spacing: 0.1em; text-transform: uppercase; color: var(--bone-2);
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
/* Each ceiling carries its own chip, directly under its own figure: on this
   footage v_max and a_max are measured while pass_acc is a pipeline default,
   and one chip for the row would have quietly demoted the two real ones. */
.sim-nums { grid-column: 2 / -1; display: flex; flex-wrap: wrap; gap: 6px; }
.sim-num { display: grid; justify-items: start; gap: 2px; }
.sim-num i { font-style: normal; font-family: var(--mono); font-size: 8px;
  letter-spacing: 0.12em; text-transform: uppercase; color: var(--bone-2); }
.sim-num b { font-family: var(--mono); font-size: 12px; font-weight: 400;
  font-variant-numeric: tabular-nums; border-bottom: 2px solid var(--flat);
  padding-bottom: 1px; }
.sim-num.src-measured b { border-bottom-color: var(--up-2); }
.sim-num.src-derived  b { border-bottom-color: var(--amber-2); }
.sim-num.src-modelled b { border-bottom-color: #A99BD4; }
.sim-side { font-family: var(--mono); font-size: 10px; text-align: center;
  border: 1px solid var(--coal-hair); padding: 2px 0; color: var(--bone-2); }
.sim-side.on-a { color: var(--side-a); border-color: var(--side-a); }
.sim-side.on-b { color: var(--side-b); border-color: var(--side-b); }
.sim-key { display: flex; flex-wrap: wrap; gap: 4px 12px; padding: 9px 12px;
  border-top: 1px solid var(--coal-hair); font-family: var(--mono);
  font-size: 9px; letter-spacing: 0.1em; text-transform: uppercase; color: var(--bone-2); }
.sim-key i { font-style: normal; border-bottom: 2px solid; padding-bottom: 1px; }

/* ---- viewer + HUD ---- */
.sim-view { aspect-ratio: 16 / 9; min-height: 360px; }
.sim-view canvas { width: 100%; height: 100%; display: block; }
.sim-hud-top, .sim-hud-bot { position: absolute; left: 0; right: 0; z-index: 2;
  display: flex; justify-content: space-between; gap: 14px;
  padding: 12px 14px; pointer-events: none; }
.sim-hud-top { top: 0; align-items: flex-start; }
.sim-hud-bot { bottom: 0; align-items: flex-end; }
.sim-phase { font-family: var(--mono); font-size: 10px; letter-spacing: 0.2em;
  text-transform: uppercase; color: var(--amber); }
.sim-law { font-family: var(--mono); font-size: 10px; color: var(--bone-2);
  max-width: 22em; margin-top: 4px; line-height: 1.5; }
.sim-score { text-align: center; font-family: var(--mono);
  font-variant-numeric: tabular-nums; }
.sim-score .s { font-size: 26px; letter-spacing: 0.04em; color: var(--bone);
  display: flex; gap: 9px; align-items: baseline; justify-content: center; }
.sim-score .s u { text-decoration: none; font-size: 10px; letter-spacing: 0.18em;
  text-transform: uppercase; }
.sim-score .s u.a { color: var(--side-a); }
.sim-score .s u.b { color: var(--side-b); }
.sim-score .c { font-size: 10.5px; color: var(--bone-2); letter-spacing: 0.12em;
  margin-top: 3px; }
.sim-aim { font-family: var(--mono); font-size: 9.5px; line-height: 1.6;
  color: var(--bone-2); text-align: right; margin-bottom: 6px; min-height: 1.6em; }
.sim-aim b { color: var(--bone); font-weight: 500; }
.sim-aim i { font-style: normal; }
.sim-aim i.ideal { color: #C9634C; }
.sim-aim i.eff { color: #FFB454; }
.sim-diag { font-family: var(--mono); font-size: 9.5px; line-height: 1.6;
  color: var(--bone-2); text-align: right; letter-spacing: 0.05em;
  white-space: pre; }
.sim-poss { width: min(220px, 40%); }
.sim-poss-bar { height: 3px; background: var(--side-b); position: relative;
  margin-top: 5px; }
.sim-poss-bar i { position: absolute; inset: 0 auto 0 0; background: var(--side-a); }
.sim-poss-k { font-family: var(--mono); font-size: 9.5px; color: var(--bone-2);
  display: flex; justify-content: space-between; gap: 8px; letter-spacing: 0.1em; }
.sim-ticker { width: min(360px, 52%); display: flex; flex-direction: column;
  gap: 3px; max-height: 52%; overflow: hidden; }
.sim-ev { font-family: var(--mono); font-size: 10px; line-height: 1.45;
  color: var(--bone-2); border-left: 2px solid var(--coal-hair);
  padding: 2px 0 2px 7px;
  background: color-mix(in srgb, var(--coal) 66%, transparent); }
.sim-ev.a { border-left-color: var(--side-a); }
.sim-ev.b { border-left-color: var(--side-b); }
.sim-ev b { color: var(--bone); font-weight: 400; }
.sim-ev em { font-style: normal; color: var(--amber-2); }
.sim-ev.big { color: var(--bone); }
.sim-ev.big em { color: var(--amber); }

/* ---- under the viewer ---- */
.sim-under { display: grid; grid-template-columns: 1fr minmax(272px, 33%);
  gap: clamp(14px, 1.6vw, 22px); margin-top: 16px; align-items: start; }
@media (max-width: 900px) { .sim-under { grid-template-columns: 1fr; } }
.sim-card-head { display: flex; align-items: baseline; gap: 10px;
  flex-wrap: wrap; margin-bottom: 12px; }
.sim-card-head h4 { font-size: 21px; font-weight: 400; }
.sim-card-head .pos { font-family: var(--mono); font-size: 9.5px;
  letter-spacing: 0.14em; text-transform: uppercase; color: var(--bone-2); }
.sim-two { display: grid; grid-template-columns: 1fr 1fr; gap: 22px; }
@media (max-width: 760px) { .sim-two { grid-template-columns: 1fr; } }
.sim-sub { font-family: var(--mono); font-size: 9px; letter-spacing: 0.2em;
  text-transform: uppercase; color: var(--bone-2); margin: 0 0 9px;
  display: flex; gap: 8px; align-items: center; }
.sim-kv { display: flex; justify-content: space-between; gap: 12px;
  font-family: var(--mono); font-size: 11.5px; padding: 5px 0;
  border-bottom: 1px solid var(--coal-hair); color: var(--bone-2); }
.sim-kv:last-child { border-bottom: 0; }
.sim-kv b { color: var(--bone); font-weight: 400; font-variant-numeric: tabular-nums; }
.sim-stat { display: grid; grid-template-columns: 52px 1fr 52px; gap: 8px;
  align-items: baseline; font-family: var(--mono); font-size: 11.5px;
  font-variant-numeric: tabular-nums; padding: 5px 0 2px; }
.sim-stat .l { color: var(--side-a); text-align: right; }
.sim-stat .r { color: var(--side-b); }
.sim-stat .m { text-align: center; font-size: 9px; letter-spacing: 0.14em;
  text-transform: uppercase; color: var(--bone-2); }
.sim-stat-bar { height: 2px; background: var(--coal-3); position: relative; }
.sim-stat-bar i { position: absolute; inset: 0 auto 0 0; background: var(--side-a); }
.sim-stat-bar u { position: absolute; inset: 0 0 0 auto; background: var(--side-b);
  text-decoration: none; }
.sim-sheet { display: grid; gap: 3px; margin-bottom: 14px; }
.sim-sheet button { display: grid; grid-template-columns: 16px minmax(0,1fr) auto;
  gap: 8px; align-items: center; width: 100%; text-align: left;
  font-family: var(--mono); font-size: 10.5px; color: var(--bone-2);
  background: transparent; border: 0; padding: 1px 0; cursor: pointer; }
.sim-sheet button:hover b { color: var(--amber); }
.sim-sheet b { color: var(--bone); font-weight: 400; overflow: hidden;
  text-overflow: ellipsis; white-space: nowrap; }
.sim-sheet .syn { color: #A99BD4; }
`;

// ---------------------------------------------------------------------------
// Roster: turning pipeline profiles into things the engine will accept
// ---------------------------------------------------------------------------

/**
 * The median of each simulator parameter across everybody we have profiled.
 * This is not a measurement of anyone — it is the filler a short squad is made
 * of — so everything built from it is tagged modelled and marked synthetic.
 */
function cohortMedianSim(pool) {
  const out = {};
  for (const k of SIM_KEYS) {
    const vals = pool.map((r) => r.sim[k]).filter((v) => Number.isFinite(v)).sort((x, y) => x - y);
    if (!vals.length) { out[k] = REFERENCE_SIM[k]; continue; }
    const mid = vals.length >> 1;
    out[k] = vals.length % 2 ? vals[mid] : (vals[mid - 1] + vals[mid]) / 2;
  }
  return out;
}

/**
 * Every profiled player the engine can field. A profile missing a parameter is
 * not dropped — the gap is filled from the cohort and recorded in `defaulted`,
 * which is what turns that one figure's chip modelled while the rest stay
 * measured. stage07 records its own fills in `sim_defaulted`; both are merged.
 */
function buildPool(data) {
  const raw = (data.simReady || []).filter((p) => p && p.sim).map((p) => ({
    id: p.id,
    label: p.label || p.id,
    position: p.position || 'MF',
    club: p.club || '',
    profile: p,
    sim: { ...p.sim },
    defaulted: Array.isArray(p.sim_defaulted) ? [...p.sim_defaulted] : [],
    synthetic: false,
    ppi: Number.isFinite(p.ppi) ? p.ppi : 0,
  }));
  const complete = raw.filter((r) => SIM_KEYS.every((k) => Number.isFinite(r.sim[k])));
  const median = complete.length ? cohortMedianSim(complete) : { ...REFERENCE_SIM };
  for (const r of raw) {
    for (const k of SIM_KEYS) {
      if (!Number.isFinite(r.sim[k]) || (k === 'v_max' && r.sim[k] <= 0)) {
        r.sim[k] = median[k];
        if (!r.defaulted.includes(k)) r.defaulted.push(k);
      }
    }
  }
  return { pool: raw, median };
}

/** A filler piece. Identical parameters for every synthetic player on purpose:
 *  inventing a spread between them would be inventing measurements. */
function makeSynthetic(side, n, position, median) {
  return {
    id: `SYN-${side.toUpperCase()}${String(n).padStart(2, '0')}`,
    label: `Synthetic ${position}`,
    position,
    club: 'cohort median',
    profile: null,
    sim: { ...median },
    defaulted: [...SIM_KEYS],
    synthetic: true,
    ppi: 0,
  };
}

/**
 * Two balanced XIs. Within each position the pool is ranked by PPI and dealt to
 * whichever side is behind on total PPI, so the sides differ by about one
 * player's worth of index rather than by the whole top half.
 */
function autoPick(pool) {
  const assign = new Map();
  const total = { a: 0, b: 0 };
  const count = { a: 0, b: 0 };
  for (const pos of ['GK', 'DF', 'MF', 'FW']) {
    const ranked = pool.filter((r) => r.position === pos).sort((x, y) => y.ppi - x.ppi);
    const need = { a: FORMATION_NEED[pos], b: FORMATION_NEED[pos] };
    for (const r of ranked.slice(0, FORMATION_NEED[pos] * 2)) {
      let side = total.a <= total.b ? 'a' : 'b';
      if (!need[side]) side = side === 'a' ? 'b' : 'a';
      if (!need[side]) break;
      need[side] -= 1;
      assign.set(r.id, side);
      total[side] += r.ppi;
      count[side] += 1;
    }
  }
  // Anyone left over fills whichever XI is still short, position be damned —
  // the engine's slot allocator sorts affinity out from there.
  for (const r of pool.filter((x) => !assign.has(x.id)).sort((x, y) => y.ppi - x.ppi)) {
    const side = count.a <= count.b ? 'a' : 'b';
    if (count[side] >= XI) break;
    assign.set(r.id, side);
    count[side] += 1;
  }
  return assign;
}

/** The two squads, with the shortfall filled from the median and marked. */
function materialise(pool, assign, median) {
  const byId = new Map(pool.map((r) => [r.id, r]));
  const squads = { a: [], b: [] };
  for (const [id, side] of assign) {
    const r = byId.get(id);
    if (r && (side === 'a' || side === 'b') && squads[side].length < XI) squads[side].push(r);
  }
  for (const side of ['a', 'b']) {
    const have = {};
    for (const r of squads[side]) have[r.position] = (have[r.position] || 0) + 1;
    let n = 1;
    for (const pos of ['GK', 'DF', 'MF', 'FW']) {
      while (squads[side].length < XI && (have[pos] || 0) < FORMATION_NEED[pos]) {
        squads[side].push(makeSynthetic(side, n++, pos, median));
        have[pos] = (have[pos] || 0) + 1;
      }
    }
    while (squads[side].length < XI) squads[side].push(makeSynthetic(side, n++, 'MF', median));
  }
  return squads;
}

// ---------------------------------------------------------------------------
// Provenance
// ---------------------------------------------------------------------------

/**
 * Where one simulator parameter for one player came from. The catalogue owns
 * the answer for a measured profile; a defaulted key or a synthetic piece is
 * modelled, and an unknown parameter is modelled too — never over-claim.
 */
function simSrc(data, rec, key) {
  if (rec.synthetic || rec.defaulted.includes(key)) return 'modelled';
  const sp = data.simParams && data.simParams[key];
  return (sp && sp.src) || 'modelled';
}

/** The catalogue entry the parameter is drawn from, so a metric row can show
 *  the real definition, citation and cohort percentile, not a paraphrase. */
function sourceMetric(data, key) {
  const sp = data.simParams && data.simParams[key];
  return sp && sp.from ? (data.metricByKey.get(sp.from) || null) : null;
}

const SIM_FMT = {
  v_max: (v) => v.toFixed(2), a_max: (v) => v.toFixed(2), d_max: (v) => v.toFixed(2),
  pass_range: (v) => v.toFixed(1),
};
const fmtSim = (key, v) =>
  (!Number.isFinite(v) ? '—' : SIM_FMT[key] ? SIM_FMT[key](v) : `${Math.round(v * 100)}%`);
const unitSim = (data, key) => {
  const sp = data.simParams && data.simParams[key];
  return (sp && sp.unit) || '';
};

// ---------------------------------------------------------------------------
// The 3D renderer
// ---------------------------------------------------------------------------

/**
 * @returns {null|object} null when WebGL is unavailable, in which case the
 *   caller falls back to the 2D top-down renderer rather than showing nothing.
 */
function create3D(host) {
  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'high-performance' });
    if (!renderer.getContext()) return null;
  } catch (err) {
    console.warn('[simulator] WebGL unavailable:', err);
    return null;
  }

  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure = 1.05;
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  host.prepend(renderer.domElement);          // under the absolutely-placed HUD

  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(38, 16 / 9, 0.5, 640);
  camera.position.set(PITCH.length / 2 - 30, 28, -28);

  const pitch = createPitch(scene, { showLabels: false, goals: true, lights: true });

  const controls = new OrbitControls(camera, renderer.domElement);
  controls.enableDamping = true;
  controls.dampingFactor = 0.08;
  controls.minDistance = 8;
  controls.maxDistance = 280;
  controls.maxPolarAngle = Math.PI * 0.495;    // never underneath the turf
  controls.target.set(PITCH.length / 2, 0, PITCH.width / 2);
  controls.enabled = false;

  // The ball is drawn from the Rapier body, so it is a bare sphere with no
  // animation of its own: everything it does is physics.
  const ballGeo = new THREE.SphereGeometry(BALL_RADIUS, 20, 14);
  const ballMat = new THREE.MeshStandardMaterial({
    color: T.bone, roughness: 0.42, metalness: 0.05,
    emissive: T.amber, emissiveIntensity: 0.22,
  });
  const ballMesh = new THREE.Mesh(ballGeo, ballMat);
  ballMesh.name = 'ball';
  scene.add(ballMesh);

  const pieceRoot = new THREE.Group();
  pieceRoot.name = 'pieces';
  scene.add(pieceRoot);

  const aimZones = createAimZones(scene);

  const nets = [];            // { mesh, geo }
  const pieces = new Map();   // id -> THREE.Group
  const pickList = [];

  const raycaster = new THREE.Raycaster();
  const ndc = new THREE.Vector2();
  const camTarget = new THREE.Vector3(PITCH.length / 2, 0, PITCH.width / 2);
  const camWant = new THREE.Vector3();
  const lookWant = new THREE.Vector3();
  let mode = 'broadcast';
  let snapCamera = true;

  /** Attach the soft-body nets. `positions` is written in place by net.step(),
   *  so the attribute wraps that same Float32Array and the per-frame cost is a
   *  single needsUpdate — no allocation, ever. */
  function attachNets(physics) {
    for (const key of ['a', 'b']) {
      const net = physics.nets && physics.nets[key];
      if (!net) continue;
      const geo = new THREE.BufferGeometry();
      geo.setAttribute('position', new THREE.BufferAttribute(net.positions, 3));
      geo.setIndex(new THREE.BufferAttribute(net.lineIndices, 1));
      const mesh = new THREE.LineSegments(geo, new THREE.LineBasicMaterial({
        color: T.bone2, transparent: true, opacity: 0.30, depthWrite: false,
      }));
      mesh.frustumCulled = false;    // the bounds move every time it is hit
      mesh.renderOrder = 6;
      scene.add(mesh);
      nets.push({ mesh, geo });
    }
  }

  function setSquads(squads) {
    for (const g of pieces.values()) { pieceRoot.remove(g); g.dispose(); }
    pieces.clear();
    pickList.length = 0;
    for (const side of ['a', 'b']) {
      for (const rec of squads[side]) {
        // Team identity has to win over club identity here: a squad is drawn
        // from several source clubs, so the band says which side. A synthetic
        // filler wears the modelled violet and a SYN label, so it cannot be
        // mistaken for a measured person at any distance.
        const g = makePiece(pieceForPosition(rec.position, rec.id), {
          side,
          color: rec.synthetic ? T.modelled : sideColor(side),
          label: rec.synthetic ? 'SYN' : '',
        });
        g.userData.playerId = rec.id;
        g.visible = false;
        pieceRoot.add(g);
        pieces.set(rec.id, g);
        pickList.push(g);
      }
    }
  }

  function setCamera(next) {
    mode = next;
    controls.enabled = next === 'free';
  }

  function updateCamera(dt, ball) {
    const L = PITCH.length, W = PITCH.width;
    if (mode === 'free') { controls.update(); return; }
    if (mode === 'broadcast') {
      // A gantry camera that tracks along one touchline and never crosses the
      // pitch, so the two sides never swap over on screen.
      camWant.set(lerp(L / 2, ball[0], 0.55), 27, -27);
      lookWant.set(lerp(L / 2, ball[0], 0.85), 1.2, W / 2);
    } else if (mode === 'tactical') {
      // Not exactly overhead: a few degrees of tilt keeps the pieces readable
      // as pieces and keeps the camera's up-vector off the view axis.
      camWant.set(L / 2, 84, W / 2 + 17);
      lookWant.set(L / 2, 0, W / 2);
    } else {
      camWant.set(ball[0] - 17, 9.5, ball[1] - 15);
      lookWant.set(ball[0], 0.6, ball[1]);
    }
    const k = snapCamera ? 1 : 1 - Math.exp(-(mode === 'follow' ? 5 : 2.6) * dt);
    snapCamera = false;
    camera.position.lerp(camWant, k);
    camTarget.lerp(lookWant, k);
    camera.lookAt(camTarget);
    controls.target.copy(camTarget);
  }

  function frame(view, dt) {
    for (const [id, g] of pieces) {
      const s = view.poses.get(id);
      if (!s || !s.present) { g.visible = false; continue; }
      g.visible = true;
      g.position.set(s.rx, 0, s.ry);
      g.setHeading(s.rh);
      g.setHighlight(id === view.selectedId || id === view.carrierId);
    }
    ballMesh.position.set(view.ball[0], Math.max(BALL_RADIUS, view.ball[2]), view.ball[1]);
    // The aiming surface, redrawn from whatever the engine last computed. It is
    // the engine's own field object, not a copy: what is drawn in red is the
    // set of directions the engine will actually pick from.
    if (view.aim && view.showAim) {
      aimZones.update(view.aim.field, view.aim.aim, view.aim.sigma, view.aim.at);
    } else {
      aimZones.hide();
    }
    for (const n of nets) n.geo.attributes.position.needsUpdate = true;
    updateCamera(dt, view.ball);
    renderer.render(scene, camera);
  }

  function pick(clientX, clientY) {
    const r = renderer.domElement.getBoundingClientRect();
    if (!r.width || !r.height) return null;
    ndc.x = ((clientX - r.left) / r.width) * 2 - 1;
    ndc.y = -((clientY - r.top) / r.height) * 2 + 1;
    raycaster.setFromCamera(ndc, camera);
    for (const hit of raycaster.intersectObjects(pickList, true)) {
      let o = hit.object;
      while (o && !o.userData.playerId) o = o.parent;
      if (o && o.userData.playerId) return o.userData.playerId;
    }
    return null;
  }

  function resize() {
    const w = host.clientWidth || 1;
    const h = host.clientHeight || Math.round((w * 9) / 16);
    renderer.setSize(w, h, false);
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
  }

  function dispose() {
    aimZones.dispose();
    for (const n of nets) { scene.remove(n.mesh); n.geo.dispose(); n.mesh.material.dispose(); }
    nets.length = 0;
    for (const g of pieces.values()) g.dispose();
    pieces.clear();
    controls.dispose();
    pitch.dispose();
    ballGeo.dispose();
    ballMat.dispose();
    disposeShared();
    renderer.dispose();
    renderer.domElement.remove();
  }

  resize();
  return { kind: '3d', frame, pick, resize, dispose, setSquads, setCamera, attachNets };
}

// ---------------------------------------------------------------------------
// The 2D fallback. Same Match, same numbers, drawn top-down on a canvas — the
// section degrades to a plan view rather than to an apology.
// ---------------------------------------------------------------------------

function create2D(host) {
  const canvas = document.createElement('canvas');
  canvas.style.width = '100%';
  canvas.style.height = '100%';
  canvas.style.display = 'block';
  host.prepend(canvas);
  const g = canvas.getContext('2d');
  const L = PITCH.length, W = PITCH.width;
  const margin = 4;
  let sc = 1, ox = 0, oy = 0, dpr = 1;
  const recs = new Map();
  let poses = new Map();

  function resize() {
    dpr = Math.min(window.devicePixelRatio || 1, 2);
    const w = host.clientWidth || 1;
    const h = host.clientHeight || Math.round((w * 9) / 16);
    canvas.width = Math.max(1, Math.round(w * dpr));
    canvas.height = Math.max(1, Math.round(h * dpr));
    sc = Math.min(w / (L + margin * 2), h / (W + margin * 2));
    ox = (w - L * sc) / 2;
    oy = (h - W * sc) / 2;
  }
  const X = (x) => ox + x * sc;
  const Y = (y) => oy + y * sc;

  function markings() {
    const cy = W / 2;
    const hair = Math.max(0.7, MARKS.lineWidth * sc);
    g.strokeStyle = T.bone2;
    g.lineWidth = hair;
    g.globalAlpha = 0.6;
    g.strokeRect(X(0), Y(0), L * sc, W * sc);
    g.beginPath(); g.moveTo(X(L / 2), Y(0)); g.lineTo(X(L / 2), Y(W)); g.stroke();
    g.beginPath(); g.arc(X(L / 2), Y(cy), MARKS.centreCircle * sc, 0, Math.PI * 2); g.stroke();
    for (const far of [0, 1]) {
      const px = far ? L - MARKS.penaltyArea.depth : 0;
      const gx = far ? L - MARKS.goalArea.depth : 0;
      g.strokeRect(X(px), Y(cy - MARKS.penaltyArea.width / 2),
                   MARKS.penaltyArea.depth * sc, MARKS.penaltyArea.width * sc);
      g.strokeRect(X(gx), Y(cy - MARKS.goalArea.width / 2),
                   MARKS.goalArea.depth * sc, MARKS.goalArea.width * sc);
      const spot = far ? L - MARKS.penaltySpot : MARKS.penaltySpot;
      g.beginPath(); g.arc(X(spot), Y(cy), Math.max(1, 0.22 * sc), 0, Math.PI * 2);
      g.fillStyle = T.bone2; g.fill();
      // the goal mouth, at the real 7.32 m
      g.beginPath();
      g.moveTo(X(far ? L : 0), Y(cy - LAWS.goalWidth / 2));
      g.lineTo(X(far ? L : 0), Y(cy + LAWS.goalWidth / 2));
      g.strokeStyle = T.amber2; g.lineWidth = Math.max(1.5, 0.34 * sc); g.stroke();
      g.strokeStyle = T.bone2; g.lineWidth = hair;
    }
    g.globalAlpha = 1;
  }

  function frame(view) {
    poses = view.poses;
    g.setTransform(dpr, 0, 0, dpr, 0, 0);
    g.fillStyle = T.coal;
    g.fillRect(0, 0, canvas.width / dpr, canvas.height / dpr);
    markings();

    const r = Math.max(3, 0.95 * sc);
    for (const [id, s] of poses) {
      if (!s.present) continue;
      const rec = recs.get(id);
      g.globalAlpha = s.side === 'a' ? 0.95 : 0.85;
      g.beginPath(); g.arc(X(s.rx), Y(s.ry), r, 0, Math.PI * 2);
      g.fillStyle = rec && rec.synthetic ? T.modelled : sideColor(s.side);
      g.fill();
      g.globalAlpha = 1;
      if (id === view.selectedId || id === view.carrierId) {
        g.strokeStyle = T.amber; g.lineWidth = 2;
        g.beginPath(); g.arc(X(s.rx), Y(s.ry), r + 3, 0, Math.PI * 2); g.stroke();
      }
      // heading, so the plan view still says which way a player is facing
      g.strokeStyle = T.coal; g.lineWidth = Math.max(1, r * 0.35);
      g.beginPath();
      g.moveTo(X(s.rx), Y(s.ry));
      g.lineTo(X(s.rx + Math.cos(s.rh) * 1.5), Y(s.ry + Math.sin(s.rh) * 1.5));
      g.stroke();
    }
    g.beginPath();
    g.arc(X(view.ball[0]), Y(view.ball[1]), Math.max(2, 0.45 * sc), 0, Math.PI * 2);
    g.fillStyle = T.bone;
    g.fill();
  }

  function pick(clientX, clientY) {
    const rect = canvas.getBoundingClientRect();
    const mx = (clientX - rect.left - ox) / sc;
    const my = (clientY - rect.top - oy) / sc;
    let best = null;
    let bd = 2.4;
    for (const [id, s] of poses) {
      if (!s.present) continue;
      const d = Math.hypot(mx - s.rx, my - s.ry);
      if (d < bd) { bd = d; best = id; }
    }
    return best;
  }

  resize();
  return {
    kind: '2d',
    frame,
    pick,
    resize,
    setSquads(squads) {
      recs.clear();
      for (const side of ['a', 'b']) for (const rec of squads[side]) recs.set(rec.id, rec);
    },
    setCamera() { /* a plan view has one camera */ },
    attachNets() { /* nets are three-dimensional; the plan view omits them */ },
    dispose() { canvas.remove(); },
  };
}

// ---------------------------------------------------------------------------
// The event ticker: an event, in words, with the law that produced it
// ---------------------------------------------------------------------------

const SIDE_NAME = { a: 'Side A', b: 'Side B' };

/**
 * @returns {null|{law:string, text:string, side:?string, big:boolean}}
 *   null for the events the ticker deliberately does not carry.
 */
function describe(ev, nameOf, showPasses) {
  const who = ev.playerId ? nameOf(ev.playerId) : null;
  const d = ev.detail || {};
  switch (ev.type) {
    case 'kick_off':
      return { law: 'Law 8', text: `${who} restarts from the centre spot.`, side: ev.side, big: false };
    case 'goal':
      return {
        law: 'Law 10',
        text: `GOAL — ${who}. The whole ball crossed the whole line between the posts. ${d.score || ''}`
              + (d.xg != null ? ` (xG ${Number(d.xg).toFixed(2)})` : ''),
        side: ev.side, big: true,
      };
    case 'out_touchline':
      return {
        law: 'Law 15',
        text: `${who || 'A touch'} sent it wholly over the touchline — throw-in to `
              + `${SIDE_NAME[d.awardedTo] || 'the other side'}, taken where it crossed.`,
        side: d.awardedTo, big: false,
      };
    case 'out_goalline':
      return d.restart === 'corner'
        ? { law: 'Law 17',
            text: `Over the goal line, last touched by ${who || 'a defender'} defending it — `
                  + `corner to ${SIDE_NAME[d.awardedTo] || 'the attackers'}, opponents 9.15 m back.`,
            side: d.awardedTo, big: false }
        : { law: 'Law 16',
            text: `Over the goal line off ${who || 'an attacker'} — goal kick, opponents outside `
                  + 'the penalty area.',
            side: d.awardedTo, big: false };
    case 'corner':
      return { law: 'Law 17', text: `${who} takes the corner.`, side: ev.side, big: false };
    case 'throw_in':
      return { law: 'Law 15', text: `${who} takes the throw-in.`, side: ev.side, big: false };
    case 'goal_kick':
      return { law: 'Law 16', text: `${who} takes the goal kick.`, side: ev.side, big: false };
    case 'free_kick':
      return { law: 'Law 13',
               text: `${who} takes the free kick${d.outcome === 'shot' ? ' and shoots' : ''}.`,
               side: ev.side, big: false };
    case 'penalty':
      return { law: 'Law 14', text: `${who} steps up from the penalty mark.`, side: ev.side, big: true };
    case 'offside':
      return { law: 'Law 11',
               text: `${who} was ahead of the second-last defender when the ball was played — `
                     + `indirect free kick against ${SIDE_NAME[ev.side] || 'them'}.`,
               side: ev.side === 'a' ? 'b' : 'a', big: false };
    case 'foul':
      return { law: 'Law 12',
               text: `${who} fouls${ev.targetId ? ` ${nameOf(ev.targetId)}` : ''} — `
                     + `${d.reason || 'careless'}${d.penalty ? '. Penalty.' : '.'}`,
               side: ev.side === 'a' ? 'b' : 'a', big: Boolean(d.penalty) };
    case 'card':
      return { law: 'Law 12',
               text: `${d.card === 'r' ? 'Red' : 'Yellow'} card — ${who}: ${d.reason || ''}.`,
               side: ev.side, big: d.card === 'r' };
    case 'shot':
      return { law: '',
               text: `${who} shoots from ${Math.round(d.distance || 0)} m `
                     + `(xG ${Number(d.xg || 0).toFixed(2)}).`,
               side: ev.side, big: false };
    case 'save':
      return { law: '',
               text: `${who} ${d.blocked ? 'blocks' : 'saves'} from `
                     + `${d.shooterId ? nameOf(d.shooterId) : 'the shot'}.`,
               side: ev.side, big: false };
    case 'tackle':
      return { law: '',
               text: `${who} dispossesses ${ev.targetId ? nameOf(ev.targetId) : 'the carrier'}.`,
               side: ev.side, big: false };
    case 'interception':
      return { law: '', text: `${who} reads the pass.`, side: ev.side, big: false };
    case 'period_end':
      return { law: 'Law 7',
               text: d.abandoned
                 ? `Match abandoned — ${d.reason}. ${d.score || ''}`
                 : `${d.full_time ? 'Full time' : 'Half time'}. ${d.score || ''}`,
               side: null, big: true };
    case 'pass':
      return showPasses
        ? { law: '',
            text: `${who} → ${ev.targetId ? nameOf(ev.targetId) : '—'} `
                  + `(${Math.round(d.distance || 0)} m${d.lofted ? ', lofted' : ''}).`,
            side: ev.side, big: false }
        : null;
    case 'pass_incomplete':
      return showPasses ? { law: '', text: `${who} loses it.`, side: ev.side, big: false } : null;
    default:
      return null;
  }
}

const PHASE_LABEL = {
  kickoff: 'kick-off', open: 'in play', throw_in: 'throw-in', corner: 'corner',
  goal_kick: 'goal kick', free_kick: 'free kick', penalty: 'penalty',
  goal: 'goal', half_time: 'half time', full_time: 'full time',
};

const PHASE_LAW = {
  kickoff: 'Law 8 — opponents outside the centre circle and in their own half.',
  throw_in: 'Law 15 — taken from where it crossed; opponents 2 m back.',
  corner: 'Law 17 — from the corner arc; opponents 9.15 m back.',
  goal_kick: 'Law 16 — from the goal area; opponents outside the penalty area.',
  free_kick: 'Law 13 — opponents 9.15 m back until the ball is in play.',
  penalty: 'Law 14 — from the mark; everyone else outside the area and the arc.',
  goal: 'Law 10 — the whole ball over the whole line.',
  half_time: 'Law 7 — the interval. Sides change ends.',
  full_time: 'Law 7 — the match is over.',
  open: '',
};

const STAT_ROWS = [
  ['possession', 'possession', (v) => `${v.toFixed(0)}%`],
  ['passes', 'passes', (v) => String(v)],
  ['passAccuracy', 'pass acc', (v) => `${v.toFixed(0)}%`],
  ['shots', 'shots', (v) => String(v)],
  ['xg', 'xG', (v) => v.toFixed(2)],
  ['saves', 'saves', (v) => String(v)],
  ['corners', 'corners', (v) => String(v)],
  ['throwIns', 'throw-ins', (v) => String(v)],
  ['offsides', 'offside', (v) => String(v)],
  ['fouls', 'fouls', (v) => String(v)],
  ['yellows', 'yellow', (v) => String(v)],
  ['reds', 'red', (v) => String(v)],
  ['distance', 'distance', (v) => `${(v / 1000).toFixed(1)} km`],
];

// ---------------------------------------------------------------------------
// init
// ---------------------------------------------------------------------------

export function init({ data, mount, bus, fmt }) {
  if (!mount) return null;
  if (!document.getElementById('sim-css')) {
    document.head.append(el('style', { id: 'sim-css', text: CSS }));
  }
  clear(mount);

  const { pool, median } = buildPool(data);

  // One pitch, three consumers: sim/pitch.js draws it, sim/physics.js builds
  // colliders on it, sim/rules.js judges against whatever the Match was handed.
  // They are all given PITCH below, so the only way they can disagree is if the
  // pipeline measured on different dimensions — in which case every position in
  // players.json is in a different frame from the one being drawn, and that is
  // worth saying out loud rather than rendering silently.
  const dp = data.pitch || [PITCH.length, PITCH.width];
  const pitchMismatch = Math.abs(dp[0] - PITCH.length) > 0.5 || Math.abs(dp[1] - PITCH.width) > 0.5
    ? `pipeline measured on ${dp[0]} × ${dp[1]} m; this section draws and judges `
      + `${PITCH.length} × ${PITCH.width} m`
    : null;
  if (pitchMismatch) console.warn('[simulator] pitch mismatch —', pitchMismatch);

  // The empty state is a real state. The section still runs — on twenty-two
  // pieces that say what they are — and says plainly that nothing is measured.
  if (!data.ready || !pool.length) {
    const notice = emptyNotice('The simulator squad');
    notice.style.marginBottom = '18px';
    mount.append(notice);
  }
  if (pitchMismatch) {
    mount.append(el('p', { class: 'note', style: { marginBottom: '18px', color: 'var(--amber)' },
                           text: `Pitch mismatch — ${pitchMismatch}. Positions are being drawn in `
                                 + 'a frame the pipeline did not measure in.' }));
  }

  const S = {
    assign: autoPick(pool),
    filter: 'ALL',
    speed: 1,
    playing: false,
    seed: 1,
    periodLength: PERIODS[1].value,
    camera: 'broadcast',
    selected: null,
    showPasses: false,
  };

  const cleanup = [];
  let match = null;
  let phys = null;
  let renderer = null;
  let squads = { a: [], b: [] };
  let recById = new Map();
  let handles = new Map();       // playerId -> physics kinematic handle
  const onPitch = new Map();     // playerId -> was on the pitch last step
  const poses = new Map();       // playerId -> interpolation record
  const view = {
    poses,
    ball: [PITCH.length / 2, PITCH.width / 2, BALL_RADIUS],
    selectedId: null,
    carrierId: null,
    aim: null,
    showAim: true,
  };
  const ticker = [];
  const diag = { fps: 60, steps: 0, achieved: 1, physMs: 0, bulge: 0,
                 lawGoals: 0, sensorGoals: 0, stalls: 0 };
  const ballRead = [0, 0, 0];
  const velRead = [0, 0, 0];
  const stall = { for: 0, at: [0, 0], tripped: false };

  const nameOf = (id) => {
    const rec = recById.get(id);
    if (!rec) return id;
    return rec.synthetic ? `${rec.label} (synthetic)` : rec.label;
  };

  // ---- DOM --------------------------------------------------------------
  const statusEl = el('span', { class: 'mono', text: 'booting…' });
  const bench = el('div', { class: 'sim-bench' });
  const viewHost = el('div', { class: 'viewer sim-view' });
  const hudPhase = el('div', { class: 'sim-phase', text: '—' });
  const hudLaw = el('div', { class: 'sim-law', text: '' });
  const hudScore = el('div', { class: 's' });
  const hudClock = el('div', { class: 'c', text: '00:00' });
  const hudDiag = el('div', { class: 'sim-diag' });
  const hudAim = el('div', { class: 'sim-aim' });
  const possBar = el('i');
  const possK = el('div', { class: 'sim-poss-k' });
  const tickerEl = el('div', { class: 'sim-ticker' });
  const inspector = el('div');
  const statsEl = el('div');
  const sheetsEl = el('div');
  const benchList = el('div', { class: 'sim-bench-list' });
  const benchCount = el('div', { class: 'sim-bench-count' });

  viewHost.append(
    el('div', { class: 'sim-hud-top' },
      el('div', {}, hudPhase, hudLaw),
      el('div', { class: 'sim-score' }, hudScore, hudClock),
      hudDiag),
    el('div', { class: 'sim-hud-bot' },
      el('div', { class: 'sim-poss' }, possK, el('div', { class: 'sim-poss-bar' }, possBar)),
      el('div', {}, hudAim, tickerEl)));

  const bar = el('div', { class: 'sim-bar' });

  mount.append(panel('Match simulator', statusEl,
    el('div', {},
      bar,
      el('div', { class: 'sim-grid' },
        bench,
        el('div', {},
          viewHost,
          el('div', { class: 'sim-under' },
            el('div', { class: 'panel' },
              el('div', { class: 'panel-head' },
                el('span', { text: 'Piece inspector' }),
                el('span', { text: 'click a piece · shift-click a bench row' })),
              el('div', { class: 'panel-body' }, inspector)),
            el('div', { class: 'panel' },
              el('div', { class: 'panel-head' },
                el('span', { text: 'Match' }), prov('modelled')),
              el('div', { class: 'panel-body' }, statsEl,
                el('div', { class: 'hairline' }), sheetsEl))))))));

  mount.append(el('p', {
    class: 'note', style: { marginTop: '12px' }, html:
      'Pieces run on the ceilings the pipeline measured; the match runs under the laws in '
      + '<span class="mono">sim/rules.js</span>, and the ball and nets under Rapier. Match '
      + 'outcomes are <span class="prov prov--modelled">modelled</span> — they are what this '
      + 'engine did with those inputs, not something observed. Periods are shortened by default '
      + 'so a match finishes inside the page; the stamina model is written for 45 minutes, so '
      + 'endurance only bites on the 45-minute setting. This footage yielded no passing '
      + 'measurements at all, so every piece carries the pipeline\'s default 9.5 m passing '
      + 'range — the match you are watching is played by short passers because that is what '
      + `was measurable, not because anyone chose it. If the ball goes ${STALL_SECONDS}s without `
      + 'moving in open play the section says so and restarts on the next seed rather than '
      + 'showing a dead pitch.',
  }));

  // ---- controls ---------------------------------------------------------
  const playBtn = el('button', {
    class: 'btn btn--sm btn--primary', text: 'Kick off',
    onclick: () => setPlaying(!S.playing),
  });
  const seedInput = el('input', {
    type: 'number', class: 'sim-seed', value: String(S.seed), min: '1', step: '1',
    onchange: (e) => {
      S.seed = Math.max(1, Math.round(Number(e.target.value) || 1));
      e.target.value = String(S.seed);
      markPending();
    },
  });
  const resetBtn = el('button', { class: 'btn btn--sm', text: 'Reset', onclick: () => rebuild() });
  const pendingEl = el('span', { class: 'sim-pending', text: '' });

  bar.append(
    el('div', { class: 'sim-group' },
      el('label', { text: 'run' }),
      el('div', { class: 'sim-btns' }, playBtn, resetBtn, pendingEl)),
    el('div', { class: 'sim-group' },
      el('label', { text: 'seed' }),
      el('div', { class: 'sim-btns' }, seedInput)),
    el('div', { class: 'sim-group' },
      el('label', { text: 'speed' }),
      chipRow(SPEEDS.map((v) => ({ value: String(v), label: `${v}×` })),
              { active: String(S.speed), onPick: (v) => { S.speed = Number(v); } })),
    el('div', { class: 'sim-group' },
      el('label', { text: 'period' }),
      chipRow(PERIODS.map((p) => ({ value: String(p.value), label: p.label })),
              { active: String(S.periodLength),
                onPick: (v) => { S.periodLength = Number(v); markPending(); } })),
    el('div', { class: 'sim-group' },
      el('label', { text: 'camera' }),
      chipRow([
        { value: 'broadcast', label: 'broadcast' },
        { value: 'tactical', label: 'top-down' },
        { value: 'follow', label: 'follow ball' },
        { value: 'free', label: 'free' },
      ], { active: S.camera,
           onPick: (v) => { S.camera = v; if (renderer) renderer.setCamera(v); } })),
    el('div', { class: 'sim-group' },
      el('label', { text: 'squads' }),
      el('div', { class: 'sim-btns' },
        el('button', { class: 'btn btn--sm', text: 'Auto-fill',
                       onclick: () => { S.assign = autoPick(pool); markPending(); renderBench(); } }),
        el('button', { class: 'btn btn--sm', text: 'Clear',
                       onclick: () => { S.assign = new Map(); markPending(); renderBench(); } }))),
    el('div', { class: 'sim-group' },
      el('label', { text: 'aim zones' }),
      chipRow([{ value: 'on', label: 'show' }, { value: 'off', label: 'hide' }],
              { active: 'on',
                onPick: (v) => { view.showAim = v === 'on'; if (v !== 'on') view.aim = null; } })),
    el('div', { class: 'sim-group' },
      el('label', { text: 'ticker' }),
      chipRow([{ value: 'notable', label: 'notable' }, { value: 'all', label: 'every pass' }],
              { active: 'notable', onPick: (v) => { S.showPasses = v === 'all'; } })));

  function markPending() {
    pendingEl.textContent = 'applies on reset';
    resetBtn.textContent = 'Reset · apply';
  }
  function clearPending() {
    pendingEl.textContent = '';
    resetBtn.textContent = 'Reset';
  }

  // ---- bench ------------------------------------------------------------
  bench.append(
    el('div', { class: 'sim-bench-head' },
      benchCount,
      chipRow([
        { value: 'ALL', label: 'all' }, { value: 'GK', label: 'gk' },
        { value: 'DF', label: 'df' }, { value: 'MF', label: 'mf' },
        { value: 'FW', label: 'fw' },
      ], { active: 'ALL', onPick: (v) => { S.filter = v; renderBench(); } })),
    benchList,
    el('div', { class: 'sim-key' },
      el('span', { text: 'ceiling source' }),
      el('i', { style: { borderColor: 'var(--up-2)' }, text: 'measured' }),
      el('i', { style: { borderColor: 'var(--amber-2)' }, text: 'derived' }),
      el('i', { style: { borderColor: '#A99BD4' }, text: 'modelled' })));

  function renderBench() {
    const na = [...S.assign.values()].filter((v) => v === 'a').length;
    const nb = [...S.assign.values()].filter((v) => v === 'b').length;
    clear(benchCount).append(
      el('span', {}, 'A ', el('b', { text: String(na) }), ' · B ', el('b', { text: String(nb) })),
      el('span', {}, el('b', { text: String(Math.max(0, XI * 2 - na - nb)) }), ' synthetic'));

    const shown = pool.filter((r) => S.filter === 'ALL' || r.position === S.filter);
    clear(benchList);
    if (!shown.length) {
      benchList.append(el('p', {
        class: 'note', style: { padding: '14px 12px' },
        text: pool.length
          ? 'No profiled player in this position.'
          : 'No profiled players yet. Both XIs are synthetic, built from the reference athlete '
            + 'and marked SYN on the pitch.',
      }));
      return;
    }
    for (const rec of shown) {
      const side = S.assign.get(rec.id) || null;
      const srcs = BENCH_KEYS.map((k) => simSrc(data, rec, k));
      benchList.append(el('button', {
        class: `sim-row${S.selected === rec.id ? ' sel' : ''}`,
        title: BENCH_KEYS.map((k, i) => `${SIM_LABEL[k]} — ${srcs[i]}`).join('\n')
               + '\nclick to cycle side · shift-click to inspect',
        onclick: (e) => {
          if (e.shiftKey) { select(rec.id); return; }
          const cur = S.assign.get(rec.id) || null;
          if (cur === null) S.assign.set(rec.id, 'a');
          else if (cur === 'a') S.assign.set(rec.id, 'b');
          else S.assign.delete(rec.id);
          markPending();
          renderBench();
        },
      },
        el('span', { class: 'sim-row-glyph',
                     text: GLYPH[pieceForPosition(rec.position, rec.id)] || GLYPH.pawn }),
        el('span', { class: 'sim-row-name' },
          el('b', { text: rec.label }),
          el('i', { text: `${rec.position} · ${rec.club || '—'}` })),
        el('span', { class: `sim-side${side ? ` on-${side}` : ''}`,
                     text: side ? side.toUpperCase() : '—' }),
        el('span', { class: 'sim-nums' },
          ...BENCH_KEYS.map((k, i) => el('span', {
            class: `sim-num src-${srcs[i]}`,
            title: `${SIM_LABEL[k]} ${fmtSim(k, rec.sim[k])} ${unitSim(data, k)} — ${srcs[i]}`,
          },
            el('i', { text: BENCH_SHORT[k] }),
            el('b', { text: fmtSim(k, rec.sim[k]) }),
            prov(srcs[i]))))));
    }
  }

  // ---- the match --------------------------------------------------------

  /**
   * The bridge between engine.js and the Rapier ball. The engine reads it while
   * the ball is loose and writes through it when the ball is carried or dead.
   */
  function ballAdapter() {
    if (!phys) return null;
    return {
      get p() { return phys.ball.readP(ballRead); },
      get v() { return phys.ball.readV(velRead); },
      setPose(p, v) { phys.ball.setPose(p, v); },
    };
  }

  /**
   * The agreement check. engine.js pushes its own kicks to the adapter (see
   * `_ballDirty` there), so this should find the two balls already identical on
   * almost every step; when it does not, the engine's state wins, because the
   * engine is the thing that knows the Laws. Measured on the current build:
   * about twenty pushes per 45 minutes of match time, all of them the step in
   * which a restart is struck.
   */
  function syncBall() {
    if (!phys || !match) return;
    const b = match.state.ball;
    phys.ball.readP(ballRead);
    phys.ball.readV(velRead);
    const dp = Math.abs(b.p[0] - ballRead[0]) + Math.abs(b.p[1] - ballRead[1])
             + Math.abs(b.p[2] - ballRead[2]);
    const dv = Math.abs(b.v[0] - velRead[0]) + Math.abs(b.v[1] - velRead[1])
             + Math.abs(b.v[2] - velRead[2]);
    if (dp > 1e-4 || dv > 1e-3) phys.ball.setPose(b.p, b.v);
  }

  function rebuild() {
    squads = materialise(pool, S.assign, median);
    recById = new Map();
    for (const side of ['a', 'b']) for (const r of squads[side]) recById.set(r.id, r);

    if (phys) {
      for (const h of handles.values()) h.remove();
      handles = new Map();
    }

    match = new Match({
      squads: {
        a: squads.a.map((r) => ({ id: r.id, label: r.label, position: r.position, sim: r.sim })),
        b: squads.b.map((r) => ({ id: r.id, label: r.label, position: r.position, sim: r.sim })),
      },
      seed: S.seed,
      pitch: [PITCH.length, PITCH.width],
      ball: ballAdapter(),
      rules: { periodLength: S.periodLength },
    });

    if (phys) {
      for (const id of recById.keys()) handles.set(id, phys.addPlayer(id));
      phys.ball.setPose(match.state.ball.p, match.state.ball.v);
      phys.drainGoals();
    }
    if (renderer) { renderer.setSquads(squads); renderer.setCamera(S.camera); }

    poses.clear();
    onPitch.clear();
    ticker.length = 0;
    diag.lawGoals = 0;
    diag.sensorGoals = 0;
    stall.for = 0;
    stall.tripped = false;
    stall.at[0] = match.state.ball.p[0];
    stall.at[1] = match.state.ball.p[1];
    S.selected = null;
    view.selectedId = null;
    snapshot(true);
    clearPending();
    renderBench();
    renderTicker();
    renderSheets();
    renderStats();
    renderInspector();
    renderHud();
    // Leaderboard marks the fielded players with the side they are on. It may
    // not be mounted yet; the bus retains the payload for whoever subscribes
    // next (core/bus.js), so this fires once per rebuild and nothing polls.
    bus.emit('squad', {
      a: squads.a.filter((r) => !r.synthetic).map((r) => r.id),
      b: squads.b.filter((r) => !r.synthetic).map((r) => r.id),
    });
  }

  /**
   * Shift the interpolation buffers and read the new fixed-step state. Called
   * *after* the step, so `p*` holds the previous step and the bare fields hold
   * the current one; the renderer lerps between them.
   */
  function snapshot(hard) {
    if (!match) return;
    for (const rec of poses.values()) rec.present = false;
    for (const a of match.state.players) {
      let rec = poses.get(a.id);
      if (!rec) {
        rec = { px: a.p[0], py: a.p[1], ph: a.heading,
                x: a.p[0], y: a.p[1], h: a.heading,
                rx: a.p[0], ry: a.p[1], rh: a.heading,
                side: a.side, present: true };
        poses.set(a.id, rec);
      }
      rec.px = rec.x; rec.py = rec.y; rec.ph = rec.h;
      rec.x = a.p[0]; rec.y = a.p[1]; rec.h = a.heading;
      rec.side = a.side;
      rec.present = true;
      // A restart teleports players tens of metres; interpolating that would
      // draw a piece skating across the pitch, so a big jump snaps instead.
      if (hard || Math.hypot(rec.x - rec.px, rec.y - rec.py) > 2) {
        rec.px = rec.x; rec.py = rec.y; rec.ph = rec.h;
      }
    }
    // A sending-off removes a player from state.players (Law 12). Park their
    // kinematic body off-world once, so it stops obstructing the ball.
    for (const [id, rec] of poses) {
      if (!rec.present && onPitch.get(id) && handles.has(id)) handles.get(id).setPose(-60, -60, 0);
      onPitch.set(id, rec.present);
    }
  }

  /** One fixed step: decide, reconcile the ball, move the bodies, run Rapier. */
  function tick() {
    match.step(FIXED);
    syncBall();
    if (phys) {
      for (const a of match.state.players) {
        const h = handles.get(a.id);
        if (h) h.setPose(a.p[0], a.p[1], a.heading);
      }
      const t0 = performance.now();
      phys.step(FIXED);
      diag.physMs = diag.physMs * 0.9 + (performance.now() - t0) * 0.1;
      // The rules module and the goal sensor answer the same question by
      // different means; SIM-CONTRACT asks for a disagreement to be logged.
      const sensed = phys.drainGoals();
      if (sensed.length) {
        diag.sensorGoals += sensed.length;
        const scored = match.state.score.a + match.state.score.b;
        if (scored !== diag.sensorGoals) {
          console.warn('[simulator] goal sensor and Law 10 disagree',
                       { sensor: diag.sensorGoals, law: scored });
        }
      }
      diag.bulge = Math.max(phys.nets.a.bulge, phys.nets.b.bulge);
    }
    diag.lawGoals = match.state.score.a + match.state.score.b;
    watchStall();
    snapshot(false);
  }

  /** See STALL_SECONDS. Only open play counts: a dead ball is supposed to sit
   *  still, and the break between periods parks it on the centre spot. */
  function watchStall() {
    const s = match.state;
    if (s.phase !== 'open') { stall.for = 0; return; }
    const p = s.ball.p;
    if (Math.hypot(p[0] - stall.at[0], p[1] - stall.at[1]) > STALL_MOVE) {
      stall.at[0] = p[0];
      stall.at[1] = p[1];
      stall.for = 0;
      return;
    }
    stall.for += FIXED;
    if (stall.for >= STALL_SECONDS) stall.tripped = true;
  }

  function recoverFromStall() {
    const s = match.state;
    const holder = s.ball.ownerId ? nameOf(s.ball.ownerId) : 'nobody';
    const at = `${s.ball.p[0].toFixed(0)}, ${s.ball.p[1].toFixed(0)}`;
    const line = {
      law: 'Engine stall',
      text: `Play stopped for ${STALL_SECONDS}s with the ball at (${at}) and ${holder} on it: `
            + 'the match engine found no legal option and froze. '
            + `Restarted on seed ${S.seed + 1}.`,
      side: null, big: true, t: s.t,
    };
    diag.stalls += 1;
    stall.for = 0;
    stall.tripped = false;
    S.seed += 1;
    seedInput.value = String(S.seed);
    rebuild();
    ticker.push(line);
    renderTicker();
  }

  function drain() {
    const evs = match.drainEvents();
    if (!evs.length) return;
    let added = false;
    for (const ev of evs) {
      const d = describe(ev, nameOf, S.showPasses);
      if (!d) continue;
      d.t = ev.t;
      ticker.push(d);
      added = true;
    }
    while (ticker.length > 60) ticker.shift();
    if (added) renderTicker();
  }

  // ---- DOM rendering ----------------------------------------------------

  function renderTicker() {
    clear(tickerEl);
    for (const e of ticker.slice(-9)) {
      tickerEl.append(el('div', { class: `sim-ev${e.side ? ` ${e.side}` : ''}${e.big ? ' big' : ''}` },
        el('b', { text: fmt.clock(e.t) }), ' ',
        e.law ? el('em', { text: `${e.law} ` }) : null,
        e.text));
    }
  }

  function renderHud() {
    if (!match) return;
    const s = match.state;
    clear(hudScore).append(
      el('u', { class: 'a', text: 'A' }),
      String(s.score.a), '–', String(s.score.b),
      el('u', { class: 'b', text: 'B' }));
    hudClock.textContent = `${fmt.clock(s.periodClock)} / ${fmt.clock(S.periodLength)}`
                         + ` · ${s.period === 1 ? 'first half' : 'second half'}`;
    hudPhase.textContent = PHASE_LABEL[s.phase] || s.phase;
    const r = s.restart;
    const law = PHASE_LAW[s.phase] || '';
    hudLaw.textContent = law
      ? `${law}${r && r.takerId ? ` ${nameOf(r.takerId)} to take.` : ''}`
      : '';
    const pa = s.stats.a.possession;
    possBar.style.width = `${pa.toFixed(1)}%`;
    clear(possK).append(
      el('span', { text: `A ${pa.toFixed(0)}%` }),
      el('span', { text: 'possession' }),
      el('span', { text: `${(100 - pa).toFixed(0)}% B` }));
    hudDiag.textContent =
      `${renderer ? renderer.kind : '—'} · ${phys ? 'rapier ball + nets' : 'engine ball'}\n`
      + `${diag.fps.toFixed(0)} fps · ${S.speed}× asked, ${diag.achieved.toFixed(1)}× run\n`
      + `${diag.steps} steps/frame · physics ${diag.physMs.toFixed(2)} ms\n`
      + `net bulge ${diag.bulge.toFixed(2)} m · goals ${diag.lawGoals} law`
      + `${phys ? ` / ${diag.sensorGoals} sensor` : ''}`
      + `${diag.stalls ? ` · ${diag.stalls} engine stall${diag.stalls > 1 ? 's' : ''}` : ''}`;
    renderAimHud();
  }

  /**
   * What the red and yellow on screen mean, in numbers. Every figure here is
   * read straight off the field object the engine is about to make its decision
   * with — the count of launch directions that score, how many of those nobody
   * can reach, the player's own angular dispersion, and the conversion those
   * two together produce.
   */
  function renderAimHud() {
    const a = view.aim;
    if (!a) { clear(hudAim); return; }
    const deg = (r) => `${(r * 180 / Math.PI).toFixed(1)}°`;
    clear(hudAim).append(
      el('b', { text: a.label || a.playerId }), ' ',
      el('span', { text: `${a.field.range.toFixed(0)} m out` }),
      el('br'),
      el('i', { class: 'ideal', text: `■ ideal ${a.field.nIdeal}` }), ' ',
      el('i', { class: 'eff', text: `■ effective ${a.field.nGoal}` }),
      el('span', { text: ` of ${a.field.nAz * a.field.nEl} directions` }),
      el('br'),
      el('span', { text: `spread ${deg(a.sigma.az)} × ${deg(a.sigma.el)} · ` }),
      el('b', { text: `p(goal) ${(a.aim.pGoal * 100).toFixed(0)}%` }),
      el('span', { text: ` · on target ${(a.aim.pOnTarget * 100).toFixed(0)}%` }));
  }

  function renderStats() {
    clear(statsEl);
    if (!match) return;
    const s = match.state;
    for (const [key, label, f] of STAT_ROWS) {
      const va = s.stats.a[key] || 0;
      const vb = s.stats.b[key] || 0;
      const tot = va + vb;
      const wa = tot > 0 ? (va / tot) * 100 : 50;
      statsEl.append(
        el('div', { class: 'sim-stat' },
          el('span', { class: 'l', text: f(va) }),
          el('span', { class: 'm', text: label }),
          el('span', { class: 'r', text: f(vb) })),
        el('div', { class: 'sim-stat-bar' },
          el('i', { style: { width: `${wa}%` } }),
          el('u', { style: { width: `${100 - wa}%` } })));
    }
  }

  function renderSheets() {
    clear(sheetsEl);
    for (const side of ['a', 'b']) {
      sheetsEl.append(el('div', { class: 'sim-sub' },
        el('span', { style: { color: sideColor(side) }, text: `XI ${side.toUpperCase()}` }),
        el('span', { text: `${squads[side].filter((r) => r.synthetic).length} synthetic` })));
      const sheet = el('div', { class: 'sim-sheet' });
      for (const rec of squads[side]) {
        sheet.append(el('button', { type: 'button', onclick: () => select(rec.id) },
          el('span', { text: GLYPH[pieceForPosition(rec.position, rec.id)] || GLYPH.pawn }),
          el('b', { class: rec.synthetic ? 'syn' : '', text: rec.label }),
          el('span', { class: rec.synthetic ? 'syn' : '',
                       text: rec.synthetic ? 'SYN' : rec.position })));
      }
      sheetsEl.append(sheet);
    }
  }

  function select(id) {
    S.selected = id || null;
    view.selectedId = S.selected;
    renderInspector();
    renderBench();
    if (S.selected) bus.emit('player', S.selected);
  }

  function renderInspector() {
    clear(inspector);
    if (!match) { inspector.append(el('p', { class: 'note', text: 'warming up…' })); return; }
    const id = S.selected || match.state.ball.ownerId;
    const rec = id ? recById.get(id) : null;
    if (!rec) {
      inspector.append(el('p', { class: 'note',
        text: 'Click a piece on the pitch, or a name in a team sheet, to see the measured '
            + 'ceilings it runs on and what it has done in this match.' }));
      return;
    }
    const agent = match.state.players.find((p) => p.id === rec.id) || null;
    const tally = match.state.perPlayer[rec.id] || null;

    inspector.append(el('div', { class: 'sim-card-head' },
      el('h4', { text: rec.label }),
      el('span', { class: 'pos',
                   style: { color: agent ? sideColor(agent.side) : 'var(--bone-2)' },
                   text: `${agent ? agent.side.toUpperCase() : 'off'} · ${rec.position}`
                         + ` · ${pieceForPosition(rec.position, rec.id)}` }),
      prov(rec.synthetic ? 'modelled' : 'measured'),
      el('span', { class: 'pos',
                   text: rec.synthetic ? 'synthetic — cohort median, not a person'
                                       : (rec.club || '') })));

    const left = el('div');
    left.append(el('div', { class: 'sim-sub' },
      el('span', { text: 'ceilings driving this piece' })));
    for (const k of SIM_KEYS) {
      const cat = sourceMetric(data, k);
      const m = {
        label: SIM_LABEL[k],
        src: simSrc(data, rec, k),
        unit: unitSim(data, k),
        definition: cat
          ? `${cat.definition} Enters the engine as ${k}.`
          : `Simulator parameter ${k}, filled from the cohort median.`,
        cite: cat ? cat.cite : '',
      };
      const pct = (!rec.synthetic && cat && rec.profile) ? data.metricPct(rec.profile, cat.key) : null;
      left.append(metricRow(m, rec.sim[k], pct, fmtSim(k, rec.sim[k])));
    }

    const right = el('div');
    right.append(el('div', { class: 'sim-sub' },
      el('span', { text: 'this match' }), prov('modelled')));
    if (!tally) {
      right.append(el('p', { class: 'note', text: 'Not on the pitch.' }));
    } else {
      const kv = [
        ['minutes', fmt.n(tally.minutes, 1)],
        ['touches', String(tally.touches)],
        ['passes', `${tally.completed}/${tally.passes}`],
        ['shots · goals', `${tally.shots} · ${tally.goals}`],
        ['assists', String(tally.assists)],
        ['duels won', `${tally.duelsWon}/${tally.duels}`],
        ['tackles · int.', `${tally.tackles} · ${tally.interceptions}`],
        ['saves', String(tally.saves)],
        ['distance', `${fmt.n(tally.distance, 0)} m`],
        ['fastest in play', `${fmt.n(tally.topSpeed, 2)} m/s`],
      ];
      if (agent) {
        kv.push(['stamina', fmt.pct(agent.stamina, 0)]);
        kv.push(['doing', String(agent.action)]);
      }
      for (const [k, v] of kv) {
        right.append(el('div', { class: 'sim-kv' },
          el('span', { text: k }), el('b', { text: v })));
      }
      right.append(el('p', { class: 'note', style: { marginTop: '10px' },
        text: `Ceiling ${fmtSim('v_max', rec.sim.v_max)} m/s; what this piece reached is above.` }));
    }

    inspector.append(el('div', { class: 'sim-two' }, left, right));
  }

  // ---- the loop ---------------------------------------------------------
  //
  // requestAnimationFrame does not fire in a tab the browser is not painting,
  // and `document.visibilityState` reports 'hidden' for an occluded window as
  // well as a backgrounded one. That is correct behaviour and the right thing
  // for a kiosk, but it means the simulator cannot be driven from a headless
  // capture or a screenshot harness at all — the match sits on 00:00 and every
  // check of what is on screen is a check of nothing. `?run=1` swaps the
  // scheduler for a timer and ignores the visibility gate. It is the same
  // class of switch as main.js's `?eager=1`, and for the same reason.
  const QA_RUN = new URLSearchParams(location.search).has('run');
  // setTimeout is clamped to one second in a background tab, which is no better
  // than the frames it was meant to replace. A MessageChannel port is not
  // clamped, so the QA loop runs at full speed whether or not anybody is
  // looking at it.
  const qaChan = QA_RUN ? new MessageChannel() : null;
  let qaPending = null;
  if (qaChan) {
    qaChan.port1.onmessage = () => {
      const fn = qaPending;
      qaPending = null;
      if (fn) fn(performance.now());
    };
  }
  const schedule = QA_RUN
    ? (fn) => { qaPending = fn; qaChan.port2.postMessage(0); return 1; }
    : requestAnimationFrame;
  const unschedule = QA_RUN ? () => { qaPending = null; } : cancelAnimationFrame;
  let raf = 0;
  let last = 0;
  let acc = 0;
  let uiClock = 0;
  let onScreen = true;

  function setPlaying(v) {
    S.playing = v;
    playBtn.textContent = v ? 'Pause' : (match && match.state.t > 0 ? 'Resume' : 'Kick off');
  }

  function frame(now) {
    raf = schedule(frame);
    const dt = last ? Math.min(0.25, (now - last) / 1000) : FIXED;
    last = now;
    diag.fps = diag.fps * 0.92 + (1 / Math.max(dt, 1e-3)) * 0.08;

    if (match && S.playing) {
      acc += dt * S.speed;
      const t0 = performance.now();
      let n = 0;
      while (acc >= FIXED && n < MAX_STEPS_PER_FRAME) {
        tick();
        acc -= FIXED;
        n += 1;
        // rebuild() cannot run inside the step loop — it replaces the Match the
        // loop is standing on — so the watchdog only raises a flag here.
        if (stall.tripped) break;
        // 16× asks for sixteen steps a frame. When that costs more than the
        // budget the frame gives up early and the HUD reports the multiplier
        // actually achieved — the alternative is a stalled tab.
        if (performance.now() - t0 > STEP_BUDGET_MS) break;
      }
      if (acc > FIXED * 4) acc = FIXED * 4;   // drop a backlog we cannot afford
      diag.steps = n;
      diag.achieved = diag.achieved * 0.9 + ((n * FIXED) / Math.max(dt, 1e-3)) * 0.1;
      drain();
      if (stall.tripped) { recoverFromStall(); acc = 0; }
    }

    if (match && renderer) {
      const alpha = clamp(acc / FIXED, 0, 1);
      for (const rec of poses.values()) {
        rec.rx = lerp(rec.px, rec.x, alpha);
        rec.ry = lerp(rec.py, rec.y, alpha);
        rec.rh = lerpAngle(rec.ph, rec.h, alpha);
      }
      // The ball is read straight off the Rapier body — it is the one thing on
      // the pitch that is not the engine's opinion.
      if (phys) phys.ball.readP(view.ball);
      else {
        const b = match.state.ball;
        view.ball[0] = b.p[0]; view.ball[1] = b.p[1]; view.ball[2] = b.p[2];
      }
      view.carrierId = match.state.ball.ownerId;
      updateAim(dt);
      renderer.frame(view, dt);
    }

    uiClock += dt;
    if (uiClock > 0.25) {
      uiClock = 0;
      renderHud();
      renderStats();
      if (!S.selected) renderInspector();
    }
  }

  // The aiming surface, recomputed for whoever has the ball. It costs about
  // two milliseconds — 325 traced flights — so it runs a few times a second
  // rather than every frame, and only when there is somebody to draw it for.
  let aimClock = 0;
  function updateAim(dt) {
    if (!view.showAim) { view.aim = null; return; }
    aimClock -= dt;
    if (aimClock > 0) {
      if (view.aim) {
        const c = match.state.players.find((q) => q.id === view.aim.playerId);
        if (c) { view.aim.at[0] = c.p[0]; view.aim.at[1] = c.p[1]; }
      }
      return;
    }
    aimClock = AIM_PERIOD;
    const id = match.state.ball.ownerId;
    const c = id ? match.state.players.find((q) => q.id === id) : null;
    if (!c || c.position === 'GK') { view.aim = null; return; }
    const field = match.aimField(c);
    // Only draw it where it means something. A carrier on his own line has a
    // technically non-empty scoring set — six directions out of three hundred,
    // at a nineteen-degree spread — and drawing that is noise, not information.
    if (!field || field.nGoal === 0 || field.range > AIM_DRAW_RANGE) {
      view.aim = null;
      return;
    }
    const sigma = aimSigma(c.sim, 'shot', field.range, 0);
    const aim = chooseAim(field, sigma);
    if (!aim) { view.aim = null; return; }
    view.aim = { playerId: c.id, side: c.side, field, aim, sigma,
                 at: [c.p[0], c.p[1]], label: nameOf(c.id) };
  }

  // A console handle for QA, on the same terms as main.js's `window.__alpha`:
  // only under the ?run=1 switch, and read-only in spirit. It is how the
  // aiming surface can be checked in a real page rather than only in node.
  if (QA_RUN) window.__sim = { get match() { return match; }, view, S,
                               get renderer() { return renderer; } };

  function pump() {
    const want = QA_RUN || (onScreen && document.visibilityState !== 'hidden');
    if (want && !raf) { last = 0; raf = schedule(frame); }
    if (!want && raf) { unschedule(raf); raf = 0; }
  }

  // Another scene selecting a player selects the piece here too, when we have
  // one. Guarded so the echo does not bounce back out through bus.emit.
  cleanup.push(bus.on('player', (id) => {
    if (!id || id === S.selected || !recById.has(id)) return;
    S.selected = id;
    view.selectedId = id;
    renderInspector();
    renderBench();
  }));

  // ---- boot -------------------------------------------------------------
  (async () => {
    let pieceSource = 'procedural';
    try {
      pieceSource = (await loadPieces()).source;
    } catch (err) {
      console.warn('[simulator] pieces:', err);
    }

    renderer = create3D(viewHost) || create2D(viewHost);

    try {
      await initRapier();
      phys = await createPhysics({ pitch: [PITCH.length, PITCH.width] });
    } catch (err) {
      // A missing WASM build must not cost the section its match: engine.js
      // integrates the ball itself when no adapter is given, and that path is
      // the deterministic one anyway.
      console.warn('[simulator] Rapier unavailable, falling back to the engine ball:', err);
      phys = null;
    }
    if (phys) renderer.attachNets(phys);

    rebuild();
    renderer.setCamera(S.camera);
    statusEl.textContent =
      `${renderer.kind === '3d' ? 'webgl' : '2d canvas'} · `
      + `${phys ? 'rapier ball + soft nets' : 'engine-integrated ball'} · pieces ${pieceSource}`;

    const ro = new ResizeObserver(() => renderer.resize());
    ro.observe(viewHost);
    cleanup.push(() => ro.disconnect());

    // Pause the loop when the section is off screen: a 3D scene and a physics
    // world running behind five other sections is pure heat.
    const io = new IntersectionObserver((entries) => {
      for (const e of entries) onScreen = e.isIntersecting;
      pump();
    }, { rootMargin: '120px 0px' });
    io.observe(mount);
    cleanup.push(() => io.disconnect());

    const onVis = () => pump();
    document.addEventListener('visibilitychange', onVis);
    cleanup.push(() => document.removeEventListener('visibilitychange', onVis));

    // Click to inspect, without stealing a camera drag.
    let downAt = null;
    viewHost.addEventListener('pointerdown', (e) => {
      downAt = { x: e.clientX, y: e.clientY, t: performance.now() };
    });
    viewHost.addEventListener('pointerup', (e) => {
      if (!downAt) return;
      const moved = Math.hypot(e.clientX - downAt.x, e.clientY - downAt.y);
      const quick = performance.now() - downAt.t < 500;
      downAt = null;
      if (moved > 6 || !quick) return;
      select(renderer.pick(e.clientX, e.clientY));
    });

    setPlaying(true);
    pump();
  })().catch((err) => {
    console.error('[simulator]', err);
    statusEl.textContent = 'failed';
    clear(inspector).append(el('pre', {
      class: 'note', style: { whiteSpace: 'pre-wrap' },
      text: String((err && err.stack) || err),
    }));
  });

  const dispose = () => {
    if (raf) unschedule(raf);
    raf = 0;
    for (const fn of cleanup) { try { fn(); } catch (_) { /* going away anyway */ } }
    cleanup.length = 0;
    if (renderer) { renderer.dispose(); renderer = null; }
    if (phys) { phys.dispose(); phys = null; }
    match = null;
  };
  mount.__dispose = dispose;
  return { dispose };
}
