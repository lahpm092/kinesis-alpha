// KINESIS ALPHA — 05 · Capital. The financial analysis, on the ledger surface.
//
// This file is the one place where the web app is allowed to compute a number
// instead of rendering one. `pipeline/stage08_valuation.py` owns the model; the
// copy below exists so that an assumption can be moved live in front of a
// reader, not so that it can disagree. The formulas, constants and defaults are
// transcribed from stage08 term for term — and so is its arithmetic, which is
// not the same arithmetic as the obvious JavaScript. Two things bite, both
// found by the reconciliation rather than by reasoning:
//
//   * stage08 rounds each trainability component to three decimals *before* the
//     weighted sum, and Python breaks a rounding tie to even where JS breaks it
//     away from zero. See `pyRound`.
//   * CPython's `sum()` over floats is Neumaier compensated summation, not a
//     left fold, and returns a different double. See `pySum`.
//
// Ignore either and the book still looks right and is wrong by a few hundred
// euros a player.
//
// `capital.reconcile.mjs` asserts the agreement: same inputs, same default
// assumptions, same value_eur / npv_eur / trainability to the euro.
//
// Everything this file produces is `modelled`. That word is not decoration —
// the measured inputs (PPI, confidence, the biomechanical percentiles) come
// from stage06/07 and carry their own tags; what happens to them here is a
// stated assumption a reader is invited to argue with. Age above all: no camera
// can see it, it is the largest single driver of a transfer price, and it is
// therefore given its own control, its own panel and its own curve.

import { el, clear, panel, prov, table, tiles, slider, ns, metricRow } from '../core/ui.js';
import { emptyNotice } from '../core/data.js';
import { fmt as fmtDefault } from '../core/format.js';

// ===========================================================================
// THE MODEL — a transcription of pipeline/stage08_valuation.py
// ===========================================================================

/** stage08 DEFAULTS, verbatim. */
export const DEFAULTS = Object.freeze({
  anchor_eur: 2_500_000,   // value of a cohort-median (PPI 50) outfielder
  beta: 0.045,             // value elasticity per PPI point
  wacc: 0.11,              // discount rate
  horizon_years: 3.0,      // holding period
  dev_cost_eur: 180_000,   // development spend per player per year
  intensity: 1.0,          // programme intensity, 0.5 … 1.5
  age_default: 23.0,       // assumed when unknown — which is always
  max_uplift: 12.0,        // PPI points a full programme can add at most
  uplift_tau: 2.2,         // years; uplift saturates as 1 − e^(−H/tau)
  peak_age: 27.0,
  age_width: 6.5,          // how fast value falls away from the peak
  youth_premium: 0.035,    // per year below the peak, for resale runway
});

export const POSITION_MULT = Object.freeze({ FW: 1.35, MF: 1.10, DF: 0.90, GK: 0.75 });

/**
 * The exponent E in x = M·2^E with M an odd integer. Used only to detect the
 * exact ties below, where JS and Python break the tie differently.
 */
function oddExp(x) {
  let v = Math.abs(x);
  if (!(v > 0) || !Number.isFinite(v)) return 0;
  let e = 0, guard = 0;
  while (!Number.isInteger(v) && guard++ < 1200) { v *= 2; e -= 1; }
  while (v % 2 === 0 && guard++ < 2400) { v /= 2; e += 1; }
  return e;
}

/**
 * CPython's `round()`, which the pipeline applies to every published figure.
 *
 * Both languages round correctly from the exact binary value, so they only
 * disagree on an exact tie — and ties are reachable at every decimal place,
 * not just at zero: x·10^d lands on n + ½ exactly when x is an odd multiple of
 * 2^−(d+1). round(0.0625, 3) and round(0.25, 1) are both ties, and both occur
 * in this model. CPython rounds them to even; `toFixed` and `Math.round` round
 * them away (the spec says "pick the larger n"). So ties are detected and
 * broken explicitly, and everything else defers to the correctly rounded
 * conversion.
 */
export function pyRound(x, d = 0) {
  if (!Number.isFinite(x)) return x;
  if (d >= 0 && d <= 20 && oddExp(x) === -(d + 1)) {
    const scale = 10 ** d;
    const scaled = x * scale;                 // exactly n + ½, hence exact
    const fl = Math.floor(scaled);
    return (fl % 2 === 0 ? fl : fl + 1) / scale;
  }
  return d > 0 ? Number(x.toFixed(d)) : Math.round(x);
}

/**
 * CPython's `sum()` over floats — which since 3.12 is *not* a naive left fold
 * but Neumaier compensated summation, and gives a different double.
 * stage08 sums pillar scores, discounted flows and metric dispersions this way;
 * a naive fold here shifts the ceiling-gap term by an ulp, which the 3-decimal
 * rounding then amplifies into a tenth of a trainability point and, through the
 * uplift, into hundreds of euros of NPV. Measured, not theorised: KA-0033.
 *
 * The first item is folded into the integer start value before compensation
 * begins, exactly as the interpreter's fast path does.
 */
export function pySum(values) {
  if (!values.length) return 0;
  let f = 0 + values[0];
  let c = 0;
  for (let i = 1; i < values.length; i++) {
    const x = values[i];
    const t = f + x;
    if (Math.abs(f) >= Math.abs(x)) c += (f - t) + x;
    else c += (x - t) + f;
    f = t;
  }
  return f + c;
}

const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

/**
 * A hump in value around the peak age, with a premium for youth.
 * Transfer markets pay for remaining peak years, not just current output.
 */
export function ageCurve(age, a) {
  const peak = Math.exp(-((age - a.peak_age) ** 2) / (2 * a.age_width ** 2));
  const runway = 1.0 + a.youth_premium * Math.max(0.0, a.peak_age - age);
  return peak * runway;
}

/** Thin evidence is a discount, not a rounding error. 20 seconds of footage
 *  buys 55% of the price the numbers would otherwise imply. */
export function reliability(confidence) {
  return 0.55 + 0.45 * clamp(confidence, 0, 1);
}

/** The five multiplicative terms, exposed so the waterfall can audit them. */
export function valueTerms(ppi, position, age, confidence, a) {
  const mult = a.position_mult || POSITION_MULT;
  return [
    { key: 'anchor', label: 'Market anchor', v: a.anchor_eur, base: true,
      note: 'Price of a cohort-median (PPI 50) outfielder in the league the footage came from.' },
    { key: 'form', label: 'Form', v: Math.exp(a.beta * (ppi - 50.0)),
      note: `e^(β·(PPI−50)) with β = ${a.beta.toFixed(3)} per PPI point.` },
    { key: 'position', label: 'Position', v: mult[position] ?? 1.0,
      note: 'Positional scarcity multiplier; goalkeepers trade at a discount to forwards.' },
    { key: 'age', label: 'Age', v: ageCurve(age, a),
      note: `Gaussian around ${a.peak_age} with a ${(a.youth_premium * 100).toFixed(1)}%/yr youth runway premium.` },
    { key: 'evidence', label: 'Evidence', v: reliability(confidence),
      note: '0.55 + 0.45·confidence — how much footage stands behind the numbers.' },
  ];
}

export function valueOf(ppi, position, age, confidence, a) {
  const mult = a.position_mult || POSITION_MULT;
  return a.anchor_eur
    * Math.exp(a.beta * (ppi - 50.0))
    * (mult[position] ?? 1.0)
    * ageCurve(age, a)
    * reliability(confidence);
}

/** stage08's `pct()` — a metric's cohort percentile, or null. */
function pctOf(p, key) {
  const m = p && p.metrics ? p.metrics[key] : null;
  if (!m) return null;
  return m.pct == null ? null : m.pct;
}

/**
 * 0..100, with the components that produced it.
 *
 * Mechanical headroom is *upside*: an asymmetry or a restricted range of motion
 * is a deficit a strength programme genuinely moves, so a poor percentile here
 * raises trainability rather than lowering it.
 */
export function trainabilityOf(p, age, a) {
  const parts = [];

  const asym = pctOf(p, 'asymmetry');
  // asymmetry's pct is direction-signed by stage07 (lower is better ⇒ high pct
  // = low asymmetry). Correctable deficit is therefore 1 − pct.
  let mech = asym === null ? 0.0 : 1.0 - asym;
  const rom = ['knee_rom', 'hip_rom'].map((k) => pctOf(p, k)).filter((r) => r !== null);
  if (rom.length) mech = 0.6 * mech + 0.4 * (1.0 - pySum(rom) / rom.length);
  parts.push({ label: 'Mechanical headroom', value: pyRound(mech, 3), weight: 0.40 });

  const ageHead = clamp((32.0 - age) / 14.0, 0, 1);
  parts.push({ label: 'Age headroom', value: pyRound(ageHead, 3), weight: 0.35 });

  const pil = p.pillars || {};
  const pvals = Object.values(pil);
  let gap = 0.0;
  if (pvals.length) {
    const best = Math.max(...pvals);
    const mean = pySum(pvals) / pvals.length;
    gap = clamp((best - mean) / 40.0, 0, 1);
  }
  parts.push({ label: 'Ceiling gap', value: pyRound(gap, 3), weight: 0.25 });

  // NOTE: stage08 sums the *rounded* component values. Reproduced deliberately.
  const score = pySum(parts.map((x) => x.value * x.weight)) * 100.0;
  return { score: clamp(score, 0, 100), parts };
}

/** Injury hazard from asymmetry under load; volatility from the dispersion of
 *  a player's own observations. Neither is a diagnosis — both are weights. */
export function riskOf(p, value) {
  const asym = pctOf(p, 'asymmetry');
  const load = pctOf(p, 'accel_load');
  let injury = 0.10;
  if (asym !== null) injury += 0.25 * (1.0 - asym);
  if (load !== null) injury += 0.15 * load;
  injury = clamp(injury, 0, 1);

  const sds = [];
  for (const m of Object.values((p && p.metrics) || {})) {
    // stage08 tests `m.get("v")` for truth, so a zero value is skipped too.
    if (!m || m.sd == null || !m.v) continue;
    sds.push(Math.abs(m.sd / m.v));
  }
  const disp = sds.length ? pySum(sds) / sds.length : 0.35;
  const thin = 1.0 - clamp(p.confidence || 0.0, 0, 1);
  const volatility = clamp(0.5 * disp + 0.5 * thin, 0.05, 0.9);

  const var95 = value * Math.min(0.95, 1.645 * volatility * 0.35 + 0.45 * injury);
  return {
    injury: pyRound(injury, 3),
    volatility: pyRound(volatility, 3),
    var95_eur: pyRound(var95),
  };
}

/** Bisection on NPV. Returns null when the sign never changes. */
export function irr(flows, lo = -0.95, hi = 5.0, iters = 200) {
  const npvAt = (r) => pySum(flows.map((f, t) => f / (1.0 + r) ** t));
  let a = npvAt(lo);
  const b = npvAt(hi);
  if (a * b > 0) return null;
  for (let i = 0; i < iters; i++) {
    const mid = 0.5 * (lo + hi);
    const m = npvAt(mid);
    if (a * m <= 0) { hi = mid; } else { lo = mid; a = m; }
  }
  return 0.5 * (lo + hi);
}

/** The whole stage08 record for one player. `ages` is {id: years}. */
export function pricePlayer(p, a, ages = {}) {
  const supplied = ages && ages[p.id] != null;
  const age = supplied ? Number(ages[p.id]) : a.age_default;
  const ppi = p.ppi || 50.0;              // stage08 uses `or`, so 0 ⇒ 50
  const conf = p.confidence || 0.0;
  const pos = p.position || 'MF';

  const value = valueOf(ppi, pos, age, conf, a);
  const { score: train, parts: trainParts } = trainabilityOf(p, age, a);

  const H = a.horizon_years;
  const uplift = a.max_uplift * (train / 100.0) * a.intensity
    * (1.0 - Math.exp(-H / a.uplift_tau));
  const projPpi = Math.min(99.0, ppi + uplift);
  // confidence improves simply by watching them for another season
  const projConf = Math.min(1.0, conf + 0.35 * (1.0 - conf));
  const projValue = valueOf(projPpi, pos, age + H, projConf, a);

  // yearly flows: buy now, spend to develop, sell at the horizon
  const years = pyRound(H);
  const flows = [-value];
  for (let t = 1; t <= years; t++) {
    let f = -a.dev_cost_eur * a.intensity;
    if (t === years) f += projValue;
    flows.push(f);
  }
  const r = a.wacc;
  const npv = pySum(flows.map((f, t) => f / (1.0 + r) ** t));
  const invested = value + a.dev_cost_eur * a.intensity * years;
  const moic = invested > 0 ? projValue / invested : null;
  const rate = irr(flows);

  const risk = riskOf(p, value);

  // what is driving this price: decompose the exponent by pillar
  const pil = p.pillars || {};
  const drivers = [];
  const keys = Object.keys(pil);
  if (keys.length) {
    const tot = pySum(keys.map((k) => Math.abs(pil[k] - 50.0))) || 1.0;
    for (const k of [...keys].sort((x, y) => Math.abs(pil[y] - 50.0) - Math.abs(pil[x] - 50.0))) {
      drivers.push({ label: titleCase(k), contribution: pyRound((pil[k] - 50.0) / tot, 3) });
    }
  }

  return {
    id: p.id,
    label: p.label,
    position: pos,
    age, age_src: supplied ? 'supplied' : 'modelled',
    ppi: pyRound(ppi, 2),
    confidence: pyRound(conf, 3),
    value_eur: pyRound(value),
    trainability: pyRound(train, 1),
    trainability_parts: trainParts,
    uplift_ppi: pyRound(uplift, 2),
    projected_ppi: pyRound(projPpi, 2),
    projected_value_eur: pyRound(projValue),
    uplift_pct: value ? pyRound(projValue / value - 1.0, 4) : null,
    npv_eur: pyRound(npv),
    irr: rate === null ? null : pyRound(rate, 4),
    moic: moic ? pyRound(moic, 3) : null,
    invested_eur: pyRound(invested),
    flows_eur: flows.map((f) => pyRound(f)),
    risk,
    drivers: drivers.slice(0, 5),
    // browser-only extras: the exact (unrounded) terms the waterfall audits
    _terms: valueTerms(ppi, pos, age, conf, a),
    _dev_pv: sumRange(1, years, (t) => (a.dev_cost_eur * a.intensity) / (1.0 + r) ** t),
    _sale_pv: years > 0 ? projValue / (1.0 + r) ** years : 0,
  };
}

const sumRange = (from, to, f) => {
  let s = 0;
  for (let t = from; t <= to; t++) s += f(t);
  return s;
};

/** Python's str.title(): first letter of each alphabetic run, rest lowercased. */
const titleCase = (s) =>
  String(s).replace(/[A-Za-z]+/g, (w) => w[0].toUpperCase() + w.slice(1).toLowerCase());

/**
 * Price the whole book. Portfolio totals are summed from the *rounded* player
 * figures, exactly as stage08's main() does, so the two books foot identically.
 */
export function priceBook(players, a, ages = {}) {
  const priced = players.map((p) => pricePlayer(p, a, ages));
  priced.sort((x, y) => y.value_eur - x.value_eur);

  const nYears = pyRound(a.horizon_years);
  const agg = new Array(nYears + 1).fill(0);
  for (const x of priced) x.flows_eur.forEach((f, t) => { if (t < agg.length) agg[t] += f; });

  const value = priced.reduce((s, x) => s + x.value_eur, 0);
  const invested = priced.reduce((s, x) => s + x.invested_eur, 0);
  const npv = priced.reduce((s, x) => s + x.npv_eur, 0);
  const projected = priced.reduce((s, x) => s + x.projected_value_eur, 0);
  const var95 = priced.reduce((s, x) => s + x.risk.var95_eur, 0);
  const rate = irr(agg);

  return {
    assumptions: a,
    players: priced,
    byId: new Map(priced.map((x) => [x.id, x])),
    portfolio: {
      n: priced.length,
      value_eur: value,
      invested_eur: invested,
      npv_eur: npv,
      irr: rate === null ? null : pyRound(rate, 4),
      flows_eur: agg,
      // browser-only extras
      projected_eur: projected,
      moic: invested > 0 ? projected / invested : null,
      payback_years: paybackYears(agg),
      var95_eur: var95,
    },
  };
}

/**
 * Undiscounted payback: the year at which cumulative cash first turns
 * non-negative, interpolated inside the year that crosses. Null when it never
 * does — which, with a single terminal sale, is the honest answer.
 */
export function paybackYears(flows) {
  let cum = 0;
  for (let t = 0; t < flows.length; t++) {
    const prev = cum;
    cum += flows[t];
    if (cum >= 0) return t === 0 ? 0 : (t - 1) + (-prev) / flows[t];
  }
  return null;
}

/**
 * What a budget buys. Greedy on NPV per euro of acquisition price, capped at
 * `cap` positions. Greedy is a heuristic, not an optimum: the 0/1 knapsack it
 * approximates can beat it by at most the NPV of one position, and that gap is
 * disclosed in the panel rather than hidden.
 */
export function knapsack(priced, { budget, cap }) {
  const ranked = priced
    .filter((x) => x.npv_eur > 0 && x.value_eur > 0)
    .map((x) => ({ x, ratio: x.npv_eur / x.value_eur }))
    .sort((p, q) => q.ratio - p.ratio);

  const picked = [];
  let spend = 0;
  for (const c of ranked) {
    if (picked.length >= cap) break;
    if (spend + c.x.value_eur > budget) continue;   // skip and keep scanning
    picked.push(c.x);
    spend += c.x.value_eur;
  }
  const n = picked.reduce((m, x) => Math.max(m, x.flows_eur.length), 0);
  const flows = new Array(n).fill(0);
  for (const x of picked) x.flows_eur.forEach((f, t) => { flows[t] += f; });
  const npv = picked.reduce((s, x) => s + x.npv_eur, 0);
  const projected = picked.reduce((s, x) => s + x.projected_value_eur, 0);
  const invested = picked.reduce((s, x) => s + x.invested_eur, 0);
  const rate = picked.length ? irr(flows) : null;

  return {
    picked, spend, npv, projected, invested, flows,
    ratios: new Map(ranked.map((c) => [c.x.id, c.ratio])),
    irr: rate === null ? null : pyRound(rate, 4),
    moic: invested > 0 ? projected / invested : null,
    unused: Math.max(0, budget - spend),
  };
}

// ===========================================================================
// SCENARIOS — explicit parameter shifts, never a hand-wave
// ===========================================================================

// op: '*' multiply, '+' add, '=' set. Applied to a copy of the live assumptions,
// so a scenario is always "the current view, shifted", not a second model.
export const SCENARIOS = [
  {
    key: 'bear', label: 'Bear',
    shifts: [
      ['anchor_eur', '*', 0.75], ['beta', '+', -0.010], ['wacc', '+', 0.025],
      ['intensity', '=', 0.70], ['dev_cost_eur', '*', 1.20], ['age_default', '+', 1],
    ],
  },
  { key: 'base', label: 'Base', shifts: [] },
  {
    key: 'bull', label: 'Bull',
    shifts: [
      ['anchor_eur', '*', 1.25], ['beta', '+', 0.010], ['wacc', '+', -0.015],
      ['intensity', '=', 1.25], ['dev_cost_eur', '*', 0.90], ['age_default', '+', -1],
    ],
  },
];

export function applyShifts(a, ages, shifts) {
  const out = { ...a };
  let outAges = ages;
  for (const [key, op, v] of shifts) {
    if (op === '*') out[key] = out[key] * v;
    else if (op === '+') out[key] = out[key] + v;
    else out[key] = v;
    // An age shift is "assume everyone is a year older", so it moves the
    // per-player overrides too, not just the cohort default.
    if (key === 'age_default' && op === '+') {
      outAges = Object.fromEntries(Object.entries(ages).map(([id, yr]) => [id, yr + v]));
    }
  }
  out.wacc = Math.max(-0.9, out.wacc);
  out.intensity = Math.max(0, out.intensity);
  return { a: out, ages: outAges };
}

// ±1 standard step per assumption, for the tornado. Steps are the size of a
// disagreement between two reasonable people, not an arbitrary percentage.
const SENSITIVITIES = [
  { key: 'anchor_eur', label: 'Market anchor', step: 500_000, unit: '€', min: 100_000 },
  { key: 'beta', label: 'Value elasticity β', step: 0.010, unit: '/PPI', min: 0.001 },
  { key: 'wacc', label: 'Discount rate', step: 0.020, unit: 'bp', min: 0.01 },
  { key: 'horizon_years', label: 'Holding period', step: 1, unit: 'yr', min: 1 },
  { key: 'dev_cost_eur', label: 'Development cost', step: 60_000, unit: '€/yr', min: 0 },
  { key: 'intensity', label: 'Programme intensity', step: 0.25, unit: '×', min: 0.1 },
  { key: '__age', label: 'Assumed age', step: 2, unit: 'yr', min: 15 },
];

// ===========================================================================
// SVG furniture
// ===========================================================================

// The Capital section is always the ledger surface, so marks are drawn from the
// ledger tokens rather than re-stating hexes that theme.js already owns.
const C = {
  ink: 'var(--ledger-ink)',
  ink2: 'var(--ledger-ink2)',
  hair: 'var(--ledger-hair)',
  up: 'var(--up-2)',
  down: 'var(--down-2)',
  mod: 'var(--modelled)',
  surface: 'var(--ledger-3)',
};

function svgRoot(w, h) {
  return ns('svg', {
    viewBox: `0 0 ${w} ${h}`, preserveAspectRatio: 'xMidYMid meet',
    style: 'width:100%;height:auto;display:block',
  });
}

function txt(x, y, s, o = {}) {
  const t = ns('text', {
    x, y, 'text-anchor': o.anchor || 'start',
    style: `font-family:var(--mono);font-size:${o.size || 9.5}px;`
      + `fill:${o.fill || C.ink2};${o.opacity ? `opacity:${o.opacity};` : ''}`
      + 'font-variant-numeric:tabular-nums',
  });
  t.textContent = s;
  return t;
}

/**
 * A waterfall. `steps` are already resolved to {label, sub, from, to, kind}
 * so this function only draws — the arithmetic stays where it can be audited.
 */
function waterfall(steps, { width = 860, height = 250, label }) {
  const svg = svgRoot(width, height);
  if (!steps.length) return svg;
  const padT = 24, padB = 52, padX = 8;
  const colW = (width - padX * 2) / steps.length;
  const barW = Math.min(74, colW * 0.56);

  const vals = steps.flatMap((s) => [s.from, s.to]).concat([0]);
  let lo = Math.min(...vals), hi = Math.max(...vals);
  if (hi === lo) hi = lo + 1;
  const pad = (hi - lo) * 0.08;
  lo -= pad; hi += pad;
  const y = (v) => padT + (1 - (v - lo) / (hi - lo)) * (height - padT - padB);

  // zero rule, drawn only when the chart actually crosses it
  if (lo < 0 && hi > 0) {
    svg.append(ns('line', { x1: 0, x2: width, y1: y(0), y2: y(0),
      stroke: C.hair, 'stroke-width': 1 }));
  }

  steps.forEach((s, i) => {
    const cx = padX + colW * (i + 0.5);
    const y0 = y(s.from), y1 = y(s.to);
    const top = Math.min(y0, y1);
    const h = Math.max(1.5, Math.abs(y1 - y0));
    const fill = s.kind === 'total' || s.kind === 'base'
      ? C.ink2
      : (s.to >= s.from ? C.up : C.down);
    svg.append(ns('rect', {
      x: cx - barW / 2, y: top, width: barW, height: h,
      fill, opacity: s.kind === 'total' || s.kind === 'base' ? 0.5 : 0.85,
    }));
    if (s.kind === 'total' || s.kind === 'base') {
      svg.append(ns('rect', {
        x: cx - barW / 2, y: top, width: barW, height: h,
        fill: 'none', stroke: C.ink, 'stroke-width': 1, opacity: 0.7,
      }));
    }
    // connector to the next column, so the running total is visible as a line
    if (i < steps.length - 1) {
      const nx = padX + colW * (i + 1.5);
      svg.append(ns('line', {
        x1: cx + barW / 2, x2: nx - barW / 2, y1: y(s.to), y2: y(s.to),
        stroke: C.hair, 'stroke-width': 1, 'stroke-dasharray': '2 2',
      }));
    }
    svg.append(txt(cx, top - 7, s.value, { anchor: 'middle', size: 10.5, fill: C.ink }));
    svg.append(txt(cx, height - 30, s.label, { anchor: 'middle', size: 9.5, fill: C.ink }));
    if (s.sub) svg.append(txt(cx, height - 17, s.sub, { anchor: 'middle', size: 9, fill: C.ink2 }));
    if (s.note) {
      // A transparent hit area over the whole column, so the term's definition
      // is one hover away without cluttering the drawing.
      const hit = ns('g');
      const ttl = ns('title');
      ttl.textContent = `${s.label} — ${s.note}`;
      hit.append(ttl, ns('rect', {
        x: cx - colW / 2, y: 0, width: colW, height, fill: 'transparent',
      }));
      svg.append(hit);
    }
  });
  if (label) svg.append(txt(padX, 12, label, { size: 9, fill: C.ink2, opacity: 0.9 }));
  return svg;
}

/** Tornado: two bars per row, one for each direction of the step. */
function tornado(rows, { width = 620, base, money }) {
  const rowH = 30, padT = 26, padB = 22, gutter = 168, right = 96;
  const height = padT + padB + rows.length * rowH;
  const svg = svgRoot(width, Math.max(height, padT + padB + rowH));
  if (!rows.length) return svg;

  const xs = rows.flatMap((r) => [r.lo, r.hi]).concat([base]);
  let lo = Math.min(...xs), hi = Math.max(...xs);
  if (hi === lo) { lo -= 1; hi += 1; }
  // Generous domain padding: the widest bar's step tag is written outside its
  // end, and at zero padding that tag lands on top of the row label.
  const spanPad = (hi - lo) * 0.12;
  lo -= spanPad; hi += spanPad;
  const x = (v) => gutter + ((v - lo) / (hi - lo)) * (width - gutter - right);

  svg.append(ns('line', { x1: x(base), x2: x(base), y1: padT - 8,
    y2: padT + rows.length * rowH, stroke: C.ink, 'stroke-width': 1, opacity: 0.55 }));
  svg.append(txt(x(base), padT - 13, `base ${money(base)}`, { anchor: 'middle', size: 9, fill: C.ink2 }));

  rows.forEach((r, i) => {
    const yTop = padT + i * rowH;
    for (const [v, dy, tag] of [[r.lo, 3, r.loTag], [r.hi, 14, r.hiTag]]) {
      const x0 = Math.min(x(base), x(v)), x1 = Math.max(x(base), x(v));
      svg.append(ns('rect', {
        x: x0, y: yTop + dy, width: Math.max(1, x1 - x0), height: 9,
        fill: v >= base ? C.up : C.down, opacity: 0.8,
      }));
      svg.append(txt(v >= base ? x1 + 4 : x0 - 4, yTop + dy + 7.6, tag,
        { anchor: v >= base ? 'start' : 'end', size: 8.5, fill: C.ink2 }));
    }
    svg.append(txt(gutter - 10, yTop + 15, r.label, { anchor: 'end', size: 10, fill: C.ink }));
    // The span is a magnitude — a range, not a movement — so it is unsigned.
    svg.append(txt(width - 2, yTop + 15, money(Math.abs(r.hi - r.lo)),
      { anchor: 'end', size: 9.5, fill: C.ink2 }));
  });
  svg.append(txt(width - 2, padT - 13, 'span', { anchor: 'end', size: 9, fill: C.ink2 }));
  return svg;
}

/** The age multiplier across the plausible range, with the assumption marked. */
function ageCurveChart(a, age, { width = 300, height = 92 }) {
  const svg = svgRoot(width, height);
  const lo = 16, hi = 38, padX = 6, padT = 10, padB = 18;
  const xs = [];
  for (let v = lo; v <= hi; v += 0.5) xs.push(v);
  const ys = xs.map((v) => ageCurve(v, a));
  const yMax = Math.max(...ys, 1e-6);
  const X = (v) => padX + ((v - lo) / (hi - lo)) * (width - padX * 2);
  const Y = (v) => padT + (1 - v / yMax) * (height - padT - padB);

  svg.append(ns('path', {
    d: xs.map((v, i) => `${i ? 'L' : 'M'}${X(v).toFixed(1)},${Y(ys[i]).toFixed(1)}`).join(''),
    fill: 'none', stroke: C.ink2, 'stroke-width': 1.2,
  }));
  svg.append(ns('line', { x1: X(a.peak_age), x2: X(a.peak_age), y1: padT, y2: height - padB,
    stroke: C.hair, 'stroke-width': 1, 'stroke-dasharray': '2 2' }));
  svg.append(txt(X(a.peak_age), height - 6, `peak ${a.peak_age}`, { anchor: 'middle', size: 8.5 }));

  const clampedAge = clamp(age, lo, hi);
  svg.append(ns('line', { x1: X(clampedAge), x2: X(clampedAge), y1: padT - 4, y2: height - padB,
    stroke: C.mod, 'stroke-width': 1.6 }));
  svg.append(ns('circle', { cx: X(clampedAge), cy: Y(ageCurve(age, a)), r: 3, fill: C.mod }));
  svg.append(txt(padX, height - 6, `${lo}`, { size: 8.5 }));
  svg.append(txt(width - padX, height - 6, `${hi}`, { anchor: 'end', size: 8.5 }));
  svg.append(txt(X(clampedAge), padT - 1,
    `${age.toFixed(0)} → ×${ageCurve(age, a).toFixed(3)}`,
    { anchor: clampedAge > 30 ? 'end' : 'start', size: 9, fill: C.mod }));
  return svg;
}

// ===========================================================================
// small DOM helpers
// ===========================================================================

/**
 * Every headline number on this surface is modelled unless it says otherwise,
 * so the chip defaults rather than being repeated on eighteen tiles. The markup
 * itself is `ui.tiles` — the same object as Intake's and Leaderboard's.
 */
const provTiles = (items, cols) =>
  tiles(items.map((it) => ({ ...it, src: it.src || 'modelled' })), cols);

/** ui.slider plus a setter, so "reset" and player selection can drive it. */
function boundSlider(label, obj, key, opts) {
  const node = slider(label, obj, key, opts);
  const input = node.querySelector('input');
  const out = node.querySelector('b');
  node.setValue = (v) => {
    obj[key] = v;
    input.value = String(v);
    out.textContent = opts.fmt ? opts.fmt(v) : String(v);
  };
  return node;
}

const money = (F) => (v) => (v == null ? '—' : F.eur(v, Math.abs(v) >= 1e6 ? 2 : 1));
const cellNum = (s, title) => el('span', { class: 'mono', title: title || '', text: s });

// ===========================================================================
// THE SCENE
// ===========================================================================

export function init({ data, mount, bus, fmt }) {
  if (!mount) return;
  const F = fmt || fmtDefault;
  const M = money(F);
  const players = (data && data.players && data.players.players) || [];

  // Start from whatever stage08 actually ran with, so the browser and the
  // artifact agree on first paint; fall back to the published defaults.
  const fileAssume = (data && data.valuation && data.valuation.assumptions) || null;
  const A = { ...DEFAULTS, ...(fileAssume || {}) };
  if (data && data.valuation && data.valuation.position_multipliers) {
    A.position_mult = { ...data.valuation.position_multipliers };
  }
  const A0 = { ...A };

  if (!players.length) {
    mount.append(el('div', { style: { display: 'grid', gap: '20px' } },
      emptyNotice('The asset book'),
      modelPanel(A, F)));
    return;
  }

  // ---- mutable view state -------------------------------------------------
  const ages = {};                       // per-player age overrides, id → years
  let selId = players[0].id;
  let book = priceBook(players, A, ages);
  const ui = {
    // Open at something a reader will recognise as a decision: 40% of the book,
    // snapped to the slider's step so the first frame is not off-grid.
    budget: Math.round(book.portfolio.value_eur * 0.4 / 250_000) * 250_000,
    cap: Math.min(11, players.length),
  };

  // ---- scaffold -----------------------------------------------------------
  const railBody = el('div');
  const ageBody = el('div');
  const modelHost = el('div');
  const tilesHost = el('div');
  const waterHost = el('div');
  const tornadoHost = el('div');
  const positionHost = el('div');
  const flowHost = el('div');
  const basketHost = el('div');
  const scenarioHost = el('div');
  const bookRows = [];
  const basketRows = [];

  const bookTable = table(bookCols(F, M), bookRows, {
    sortKey: 'npv', sortDir: -1,
    rowId: (r) => r.id,
    onRow: (r) => select(r.id, true),
  });
  const basketTable = table(basketCols(F, M), basketRows, { sortKey: 'ratio', sortDir: -1 });

  const main = el('div', { style: { display: 'grid', gap: 'clamp(16px,2vw,26px)' } },
    tilesHost,
    el('div', { class: 'split split--2' },
      panel('Price, term by term', prov('modelled'), waterHost),
      panel('Sensitivity · ±1 step', prov('modelled'), tornadoHost)),
    panel('Position', el('span', { class: 'mono', text: 'select a row below' }), positionHost),
    panel('Portfolio · discounted cash flow', prov('modelled'),
      el('div', {}, flowHost,
        el('div', { class: 'hairline' }),
        basketHost,
        el('div', { style: { marginTop: '12px' } }, basketTable))),
    // Not wrapped in a scroll box: `.tbl th` is sticky against the page under
    // the 64px topbar, which only works when the page itself is the scroller.
    panel('The book', el('span', { class: 'mono', text: `${players.length} positions` }),
      bookTable),
    panel('Scenarios', prov('modelled'), scenarioHost));

  const rail = el('div', { style: { display: 'grid', gap: 'clamp(16px,2vw,26px)', alignContent: 'start' } },
    panel('Assumptions', prov('modelled'), railBody),
    panel('Assumed age', prov('modelled'), ageBody),
    modelHost);

  mount.append(el('div', { class: 'split split--sidebar' }, rail, main));

  // ---- controls -----------------------------------------------------------
  // One spec per control so that "reset" is a loop rather than a list that can
  // fall out of step with the sliders it is meant to restore.
  // Ranges are widened to contain whatever the artifact was produced with, so
  // a slider can never open with its thumb pinned away from its own readout.
  const CONTROLS = [
    { key: 'anchor_eur', label: 'Market anchor · PPI 50',
      min: Math.min(250_000, A.anchor_eur), max: Math.max(12_000_000, A.anchor_eur),
      step: 50_000, fmt: (v) => F.eur(v, 2) },
    { key: 'beta', label: 'Value elasticity β · per PPI point',
      min: Math.min(0.005, A.beta), max: Math.max(0.090, A.beta),
      step: 0.001, fmt: (v) => v.toFixed(3) },
    { key: 'wacc', label: 'Discount rate · WACC',
      min: Math.min(0.04, A.wacc), max: Math.max(0.30, A.wacc),
      step: 0.005, fmt: (v) => F.pct(v, 1) },
    { key: 'horizon_years', label: 'Holding period',
      min: 1, max: Math.max(6, A.horizon_years), step: 1, fmt: (v) => `${v.toFixed(0)} yr` },
    { key: 'dev_cost_eur', label: 'Development cost · per player/yr',
      min: 0, max: Math.max(600_000, A.dev_cost_eur), step: 10_000, fmt: (v) => F.eur(v, 0) },
    { key: 'intensity', label: 'Programme intensity',
      min: Math.min(0.5, A.intensity), max: Math.max(1.5, A.intensity),
      step: 0.05, fmt: (v) => `×${v.toFixed(2)}` },
  ];
  const sliders = CONTROLS.map((c) =>
    boundSlider(c.label, A, c.key, { ...c, onInput: recompute }));
  const capSlider = boundSlider('Squad cap · positions the knapsack may take', ui, 'cap',
    { min: 1, max: Math.max(1, players.length), step: 1,
      fmt: (v) => `${v} of ${players.length}`, onInput: redrawBasket });

  railBody.append(...sliders, capSlider,
    el('div', { class: 'chips', style: { marginTop: '4px' } },
      el('button', {
        class: 'chip', text: 'reset assumptions',
        onclick: () => {
          Object.assign(A, A0);
          sliders.forEach((s, i) => s.setValue(A[CONTROLS[i].key]));
          ageSlider.setValue(ages[selId] != null ? ages[selId] : A.age_default);
          recompute();
        },
      })),
    el('p', { class: 'note', style: { marginTop: '12px' },
      text: fileAssume
        ? 'Opened at the assumptions stage08 actually ran with, so this surface and the loaded artifact agree on first paint. Reset returns to those.'
        : 'No valuation artifact loaded — opened at the published stage08 defaults.' }));

  // Age gets its own panel because it is the loudest assumption in the product:
  // the biggest single driver of a transfer price and the one thing a camera
  // can never see.
  const ageBox = { age: A.age_default };
  const ageSlider = boundSlider('Assumed age · selected player', ageBox, 'age', {
    min: 15, max: 40, step: 1, fmt: (v) => `${v.toFixed(0)} yr`,
    onInput: (v) => { ages[selId] = v; recompute(); },
  });
  const ageChart = el('div', { style: { margin: '4px 0 10px' } });
  const ageMeta = el('p', { class: 'note' });
  ageBody.append(
    ageSlider, ageChart,
    el('div', { class: 'chips' },
      el('button', {
        class: 'chip', text: 'apply to whole book',
        onclick: () => {
          A.age_default = ageBox.age;
          for (const id of Object.keys(ages)) delete ages[id];
          recompute();
        },
      }),
      el('button', {
        class: 'chip', text: 'clear override',
        onclick: () => { delete ages[selId]; ageSlider.setValue(A.age_default); recompute(); },
      })),
    ageMeta,
    el('p', { class: 'note', style: { marginTop: '10px' },
      text: 'Age is not measured and cannot be. It enters as an assumption with '
        + 'a cohort default; every figure downstream of it inherits that. The '
        + 'curve is the value multiplier — a Gaussian around the peak with a '
        + 'youth premium for remaining peak years.' }));

  // ---- selection ----------------------------------------------------------
  function select(id, emit) {
    if (!book.byId.has(id)) return;
    selId = id;
    ageSlider.setValue(ages[id] != null ? ages[id] : A.age_default);
    bookTable.select(id);
    redrawSelection();
    if (emit && bus) bus.emit('player', id);
  }
  if (bus) bus.on('player', (id) => { if (id && id !== selId && book.byId.has(id)) select(id, false); });

  // ---- recompute ----------------------------------------------------------
  let frame = 0;
  function recompute() {
    if (frame) return;
    frame = requestAnimationFrame(() => { frame = 0; runModel(); });
  }

  function runModel() {
    book = priceBook(players, A, ages);
    if (!book.byId.has(selId)) selId = book.players[0].id;

    // Keep the loaded book in step with the live assumptions: scenes that
    // initialise later read `player.valuation`, and two different sets of
    // numbers on one page would be worse than either.
    for (const p of players) {
      const rec = book.byId.get(p.id);
      if (rec) { p.valuation = rec; if (data.valuationById) data.valuationById.set(p.id, rec); }
    }
    if (bus) { bus.emit('assume', { ...A }); bus.emit('valuation', book.byId); }

    bookRows.length = 0;
    bookRows.push(...book.players);
    bookTable.rerender();
    bookTable.select(selId);

    drawTiles();
    drawFlows();
    refitBudget();
    redrawBasket();
    drawScenarios();
    clear(modelHost).append(modelPanel(A, F));
    redrawSelection();
  }

  function redrawSelection() {
    const rec = book.byId.get(selId);
    if (!rec) return;
    drawWaterfalls(rec);
    drawTornado(rec);
    drawPosition(rec);
    clear(ageChart).append(ageCurveChart(A, rec.age, {}));
    ageMeta.textContent = rec.age_src === 'supplied'
      ? `${rec.label || rec.id} · age entered by hand. Cohort default is ${A.age_default.toFixed(0)}.`
      : `${rec.label || rec.id} · no age supplied, using the cohort default of ${A.age_default.toFixed(0)}.`;
  }

  // ---- views --------------------------------------------------------------
  function drawTiles() {
    const pf = book.portfolio;
    clear(tilesHost).append(provTiles([
      { k: 'Positions', v: String(pf.n), src: 'derived',
        sub: 'players with a measured profile', title: 'Counted from store/players.json.' },
      { k: 'Book cost', v: M(pf.value_eur), sub: 'Σ acquisition price today',
        title: F.eurExact(pf.value_eur) },
      { k: 'Exit value', v: M(pf.projected_eur),
        sub: `Σ value at +${A.horizon_years.toFixed(0)} yr`, title: F.eurExact(pf.projected_eur) },
      { k: 'NPV', v: M(pf.npv_eur), cls: pf.npv_eur >= 0 ? 'up' : 'down',
        sub: `discounted at ${F.pct(A.wacc, 1)}`, title: F.eurExact(pf.npv_eur) },
      { k: 'IRR', v: pf.irr == null ? '—' : F.pct(pf.irr, 1),
        cls: pf.irr != null && pf.irr >= A.wacc ? 'up' : 'down',
        sub: pf.irr == null ? 'no sign change in the flows' : `hurdle ${F.pct(A.wacc, 1)}` },
      { k: 'MOIC', v: pf.moic == null ? '—' : `${pf.moic.toFixed(2)}×`,
        sub: 'exit value ÷ total invested' },
      { k: 'Payback', v: pf.payback_years == null ? '—' : pf.payback_years.toFixed(2), u: 'yr',
        sub: pf.payback_years == null ? 'never, undiscounted' : 'undiscounted, interpolated' },
      { k: 'VaR 95', v: M(pf.var95_eur), cls: 'down',
        sub: 'Σ per-player 95% loss weight', title: F.eurExact(pf.var95_eur) },
    ], 4));
  }

  function drawWaterfalls(rec) {
    const terms = rec._terms;
    let run = 0;
    const build = terms.map((t) => {
      if (t.base) { run = t.v; return { label: t.label, sub: '', from: 0, to: run, kind: 'base', value: M(run), note: t.note }; }
      const from = run;
      run = run * t.v;
      const sub = t.key === 'form' ? `PPI ${rec.ppi.toFixed(1)} · ×${t.v.toFixed(3)}`
        : t.key === 'position' ? `${rec.position} · ×${t.v.toFixed(2)}`
          : t.key === 'age' ? `${rec.age.toFixed(0)} yr · ×${t.v.toFixed(3)}`
            : `conf ${rec.confidence.toFixed(2)} · ×${t.v.toFixed(3)}`;
      return { label: t.label, sub, from, to: run, kind: 'delta', value: signedM(M, run - from), note: t.note };
    });
    build.push({ label: 'Value', sub: 'today', from: 0, to: run, kind: 'total', value: M(rec.value_eur),
      note: `Exactly stage08's value_eur: ${F.eurExact(rec.value_eur)}` });

    const salePv = rec._sale_pv, devPv = rec._dev_pv;
    const bridge = [
      { label: 'Acquisition', sub: 'at t = 0', from: 0, to: -rec.value_eur, kind: 'delta',
        value: signedM(M, -rec.value_eur), note: 'The price the value build just produced, paid today.' },
      { label: 'Development', sub: `PV of ${A.horizon_years.toFixed(0)}×${F.eur(A.dev_cost_eur * A.intensity, 0)}`,
        from: -rec.value_eur, to: -rec.value_eur - devPv, kind: 'delta', value: signedM(M, -devPv),
        note: 'Programme spend, discounted year by year.' },
      { label: 'Sale', sub: `PV at +${A.horizon_years.toFixed(0)} yr`,
        from: -rec.value_eur - devPv, to: -rec.value_eur - devPv + salePv, kind: 'delta',
        value: signedM(M, salePv),
        note: `Exit at PPI ${rec.projected_ppi.toFixed(1)} and age ${(rec.age + A.horizon_years).toFixed(0)}, discounted at ${F.pct(A.wacc, 1)}.` },
      { label: 'NPV', sub: `at ${F.pct(A.wacc, 1)}`, from: 0, to: rec.npv_eur, kind: 'total',
        value: M(rec.npv_eur), note: `stage08's npv_eur: ${F.eurExact(rec.npv_eur)}` },
    ];

    clear(waterHost).append(
      el('p', { class: 'note', style: { marginBottom: '6px' },
        text: `${rec.label || rec.id} · value = anchor × form × position × age × evidence. Each bar is one multiplier's contribution to the running total.` }),
      waterfall(build, { label: 'VALUE BUILD · €' }),
      el('div', { class: 'hairline' }),
      waterfall(bridge, { height: 210, label: 'NPV BRIDGE · €' }),
      el('p', { class: 'note', style: { marginTop: '8px' },
        text: `Foots to ${F.eurExact(rec.value_eur)} and ${F.eurExact(rec.npv_eur)} — the same integers stage08 wrote for this player at these assumptions.` }));
  }

  function drawTornado(rec) {
    const p = data.playerById.get(rec.id);
    if (!p) return;
    const baseNpv = rec.npv_eur;
    const rows = [];
    for (const s of SENSITIVITIES) {
      const at = (dir) => {
        if (s.key === '__age') {
          const a2 = { ...A };
          const ages2 = { ...ages, [rec.id]: Math.max(s.min, currentAge(rec) + dir * s.step) };
          return pricePlayer(p, a2, ages2).npv_eur;
        }
        const a2 = { ...A, [s.key]: Math.max(s.min, A[s.key] + dir * s.step) };
        return pricePlayer(p, a2, ages).npv_eur;
      };
      const lo = at(-1), hi = at(+1);
      rows.push({
        label: s.label, lo, hi,
        loTag: stepTag(s, -1, F), hiTag: stepTag(s, +1, F),
        span: Math.abs(hi - lo),
      });
    }
    rows.sort((x, y) => y.span - x.span);
    clear(tornadoHost).append(
      el('p', { class: 'note', style: { marginBottom: '6px' },
        text: `NPV of ${rec.label || rec.id} when one assumption moves by a standard step and everything else is held.` }),
      tornado(rows, { base: baseNpv, money: M }),
      el('p', { class: 'note', style: { marginTop: '8px' },
        text: 'Steps are one plausible disagreement each: €0.5m on the anchor, 0.010 on β, 200 bp on the discount rate, a year of horizon, €60k of programme spend, 0.25 of intensity, two years of age. Single-factor: it does not price correlation between them.' }));
  }

  const currentAge = (rec) => (ages[rec.id] != null ? ages[rec.id] : A.age_default);

  function drawPosition(rec) {
    const p = data.playerById.get(rec.id);
    const mk = (label, src, unit, definition) => ({ label, src, unit, definition });
    const inputs = el('div', {},
      metricRow(mk('Performance index', 'derived', '0–100',
        'Weighted composite of the five pillars, cohort-normalised by stage07.'),
      null, rec.ppi / 100, rec.ppi.toFixed(1)),
      metricRow(mk('Observation confidence', 'derived', '0–1',
        'How much footage stands behind this profile. Drives the evidence discount.'),
      null, rec.confidence, rec.confidence.toFixed(2)),
      metricRow(mk('Trainability', 'derived', '0–100',
        'Mechanical headroom, age headroom and ceiling gap — what a programme can convert.'),
      null, rec.trainability / 100, rec.trainability.toFixed(1)),
      metricRow(mk('Assumed age', 'modelled', 'yr',
        'Not measurable from footage. Cohort default unless entered by hand.'),
      null, clamp((32 - rec.age) / 14, 0, 1), rec.age.toFixed(0)),
      metricRow(mk('Injury hazard', 'modelled', '0–1',
        'Asymmetry under mechanical load, read as a risk weight — not a diagnosis.'),
      null, rec.risk.injury, rec.risk.injury.toFixed(2)),
      metricRow(mk('Volatility', 'modelled', '0–1',
        'Dispersion of the player\'s own observations plus the thinness of the evidence.'),
      null, rec.risk.volatility, rec.risk.volatility.toFixed(2)));

    const partsTbl = el('table', { class: 'tbl' },
      el('thead', {}, el('tr', {},
        el('th', { text: 'Trainability term' }), el('th', { text: 'Value' }),
        el('th', { text: 'Weight' }), el('th', { text: 'Points' }))),
      el('tbody', {}, rec.trainability_parts.map((t) => el('tr', {},
        el('td', { text: t.label }),
        el('td', {}, cellNum(t.value.toFixed(3))),
        el('td', {}, cellNum(t.weight.toFixed(2))),
        el('td', {}, cellNum((t.value * t.weight * 100).toFixed(1)))))));

    const drivers = rec.drivers.length
      ? el('table', { class: 'tbl' },
        el('thead', {}, el('tr', {}, el('th', { text: 'Pillar driver' }), el('th', { text: 'Share of |Δ50|' }))),
        el('tbody', {}, rec.drivers.map((d) => el('tr', {},
          el('td', { text: d.label }),
          el('td', { class: d.contribution >= 0 ? 'up' : 'down' },
            cellNum(F.pct(d.contribution, 1)))))))
      : el('p', { class: 'note', text: 'No pillar scores on this profile.' });

    clear(positionHost).append(
      el('div', { class: 'split split--2' },
        el('div', {},
          el('p', { class: 'note', style: { marginBottom: '10px' },
            text: `${rec.label || rec.id} · ${rec.position} · ${p && p.club ? p.club : 'club unknown'} · ${p && p.seconds ? F.dur(p.seconds) : '—'} observed` }),
          inputs),
        el('div', { style: { display: 'grid', gap: '14px', alignContent: 'start' } },
          provTiles([
            { k: 'Value', v: M(rec.value_eur), sub: 'today', title: F.eurExact(rec.value_eur) },
            { k: 'Exit', v: M(rec.projected_value_eur),
              sub: `PPI ${rec.projected_ppi.toFixed(1)} · +${rec.uplift_ppi.toFixed(1)}`,
              title: F.eurExact(rec.projected_value_eur) },
            { k: 'NPV', v: M(rec.npv_eur), cls: rec.npv_eur >= 0 ? 'up' : 'down',
              title: F.eurExact(rec.npv_eur) },
            { k: 'IRR', v: rec.irr == null ? '—' : F.pct(rec.irr, 1),
              cls: rec.irr != null && rec.irr >= A.wacc ? 'up' : 'down',
              sub: `hurdle ${F.pct(A.wacc, 1)}` },
            { k: 'MOIC', v: rec.moic == null ? '—' : `${rec.moic.toFixed(2)}×` },
            { k: 'VaR 95', v: M(rec.risk.var95_eur), cls: 'down',
              title: F.eurExact(rec.risk.var95_eur) },
          ], 3),
          partsTbl, drivers)));
  }

  function drawFlows() {
    const pf = book.portfolio;
    const rows = pf.flows_eur.map((f, t) => ({ t, f, df: 1 / (1 + A.wacc) ** t }));
    let cum = 0;
    const body = el('tbody', {}, rows.map((r) => {
      cum += r.f;
      return el('tr', {},
        el('td', { text: `t = ${r.t}` }),
        el('td', { class: r.f >= 0 ? 'up' : 'down' }, cellNum(M(r.f), F.eurExact(r.f))),
        el('td', {}, cellNum(r.df.toFixed(4))),
        el('td', { class: r.f >= 0 ? 'up' : 'down' }, cellNum(M(r.f * r.df), F.eurExact(r.f * r.df))),
        el('td', { class: cum >= 0 ? 'up' : 'down' }, cellNum(M(cum), F.eurExact(cum))));
    }));
    clear(flowHost).append(
      el('table', { class: 'tbl' },
        el('thead', {}, el('tr', {},
          el('th', { text: 'Year' }), el('th', { text: 'Cash flow' }),
          el('th', { text: 'Discount' }), el('th', { text: 'Present value' }),
          el('th', { text: 'Cumulative' }))),
        body),
      el('p', { class: 'note', style: { marginTop: '8px' },
        text: `Whole book, ${pf.n} positions. Buy at t = 0, spend ${F.eur(A.dev_cost_eur * A.intensity, 0)} per player per year, sell everything at the horizon. `
          + `NPV ${F.eurExact(pf.npv_eur)} · IRR ${pf.irr == null ? '—' : F.pct(pf.irr, 1)} · `
          + `payback ${pf.payback_years == null ? 'never' : `${pf.payback_years.toFixed(2)} yr`}.` }));
  }

  // The budget slider is built once and kept — rebuilding it inside the redraw
  // it triggers would tear the input out from under the pointer mid-drag.
  const budgetSlider = boundSlider('Acquisition budget', ui, 'budget', {
    min: 0, max: 1_000_000, step: 250_000, fmt: (v) => F.eur(v, 2), onInput: redrawBasket,
  });
  const basketNote = el('p', { class: 'note' });
  const basketTiles = el('div');
  basketHost.append(el('div', { class: 'split split--2' },
    el('div', {}, budgetSlider, basketNote), basketTiles));

  function redrawBasket() {
    const k = knapsack(book.players, { budget: ui.budget, cap: ui.cap });
    basketRows.length = 0;
    basketRows.push(...k.picked.map((x) => ({ ...x, _ratio: k.ratios.get(x.id) || 0 })));
    basketTable.rerender();

    basketNote.textContent =
      `Greedy on NPV per euro of acquisition price, capped at ${ui.cap} positions. `
      + 'Greedy is a heuristic, not an optimum: the exact 0/1 knapsack can beat it, by at most the NPV of one position. '
      + (k.unused > 0
        ? `${F.eur(k.unused, 2)} of the budget is unspent because nothing left fits.`
        : 'Budget fully committed.');

    clear(basketTiles).append(provTiles([
      { k: 'Bought', v: String(k.picked.length), u: `/${book.players.length}`,
        sub: 'positions taken' },
      { k: 'Spend', v: M(k.spend), sub: `of ${F.eur(ui.budget, 2)}`, title: F.eurExact(k.spend) },
      { k: 'NPV', v: M(k.npv), cls: k.npv >= 0 ? 'up' : 'down', title: F.eurExact(k.npv) },
      { k: 'IRR', v: k.irr == null ? '—' : F.pct(k.irr, 1),
        cls: k.irr != null && k.irr >= A.wacc ? 'up' : 'down', sub: `hurdle ${F.pct(A.wacc, 1)}` },
      { k: 'MOIC', v: k.moic == null ? '—' : `${k.moic.toFixed(2)}×`, sub: 'exit ÷ invested' },
      { k: 'NPV per €', v: k.spend > 0 ? (k.npv / k.spend).toFixed(2) : '—',
        sub: 'basket efficiency' },
    ], 3));
  }

  /** Budget is bounded by what the book actually costs, which moves with the
   *  assumptions — so the slider's ceiling has to move with it. */
  function refitBudget() {
    const top = Math.max(1_000_000, Math.ceil(book.portfolio.value_eur / 1e6) * 1e6);
    budgetSlider.querySelector('input').max = String(top);
    budgetSlider.setValue(Math.min(ui.budget, top));
  }

  function drawScenarios() {
    const rows = SCENARIOS.map((s) => {
      const { a: a2, ages: ages2 } = applyShifts(A, ages, s.shifts);
      const b = priceBook(players, a2, ages2);
      return { s, a2, b, sel: b.byId.get(selId) };
    });
    const head = el('thead', {}, el('tr', {},
      el('th', { text: 'Scenario' }), el('th', { text: 'Book cost' }),
      el('th', { text: 'Exit value' }), el('th', { text: 'NPV' }),
      el('th', { text: 'IRR' }), el('th', { text: 'MOIC' }),
      el('th', { text: 'Selected · NPV' })));
    const body = el('tbody', {}, rows.map(({ s, a2, b, sel }) => {
      const pf = b.portfolio;
      return el('tr', { class: s.key === 'base' ? 'sel' : '' },
        el('td', { style: { whiteSpace: 'normal', maxWidth: '340px' } },
          el('div', { text: s.label }),
          el('div', { class: 'note', style: { marginTop: '2px' },
            text: s.shifts.length ? s.shifts.map((sh) => shiftLabel(sh, F)).join(' · ') : 'as set on the left' })),
        el('td', {}, cellNum(M(pf.value_eur), F.eurExact(pf.value_eur))),
        el('td', {}, cellNum(M(pf.projected_eur), F.eurExact(pf.projected_eur))),
        el('td', { class: pf.npv_eur >= 0 ? 'up' : 'down' }, cellNum(M(pf.npv_eur), F.eurExact(pf.npv_eur))),
        // Each case is judged against its own hurdle: the bear case discounts
        // harder, so beating 11% there is not the same as beating 11% here.
        el('td', { class: pf.irr != null && pf.irr >= a2.wacc ? 'up' : 'down' },
          cellNum(pf.irr == null ? '—' : F.pct(pf.irr, 1), `hurdle ${F.pct(a2.wacc, 1)}`)),
        el('td', {}, cellNum(pf.moic == null ? '—' : `${pf.moic.toFixed(2)}×`)),
        el('td', { class: sel && sel.npv_eur >= 0 ? 'up' : 'down' },
          cellNum(sel ? M(sel.npv_eur) : '—', sel ? F.eurExact(sel.npv_eur) : '')));
    }));
    clear(scenarioHost).append(
      el('table', { class: 'tbl' }, head, body),
      el('p', { class: 'note', style: { marginTop: '8px' },
        text: 'Each scenario is the live assumption set with the listed shifts applied — not a separate model. '
          + 'The discount rate moves with the case on purpose: a bear market reprices risk as well as growth.' }));
  }

  // ---- go -----------------------------------------------------------------
  runModel();
  select(selId, false);
}

// ---------------------------------------------------------------------------
// column definitions & small formatters

function bookCols(F, M) {
  return [
    { key: 'id', label: 'Player', get: (r) => r.label || r.id,
      fmt: (v, r) => el('span', { title: r.id, text: String(v) }) },
    { key: 'pos', label: 'Pos', get: (r) => r.position },
    { key: 'ppi', label: 'PPI', get: (r) => r.ppi, fmt: (v) => v.toFixed(1),
      help: 'Measured composite from stage07.' },
    { key: 'age', label: 'Age', get: (r) => r.age,
      fmt: (v, r) => el('span', {
        title: r.age_src === 'supplied' ? 'entered by hand' : 'cohort default assumption',
        style: { opacity: r.age_src === 'supplied' ? '1' : '0.7' },
        text: v.toFixed(0),
      }), help: 'Modelled. Never measured.' },
    { key: 'train', label: 'Train', get: (r) => r.trainability, fmt: (v) => v.toFixed(1),
      help: 'Trainability 0–100.' },
    { key: 'value', label: 'Value', get: (r) => r.value_eur,
      fmt: (v) => cellNum(M(v), F.eurExact(v)) },
    { key: 'exit', label: 'Exit', get: (r) => r.projected_value_eur,
      fmt: (v) => cellNum(M(v), F.eurExact(v)) },
    { key: 'uplift', label: 'Uplift', get: (r) => r.uplift_pct,
      fmt: (v) => el('span', { class: v >= 0 ? 'up' : 'down', text: F.pct(v, 0) }) },
    { key: 'npv', label: 'NPV', get: (r) => r.npv_eur,
      fmt: (v) => el('span', { class: v >= 0 ? 'up' : 'down', title: F.eurExact(v), text: M(v) }) },
    { key: 'irr', label: 'IRR', get: (r) => r.irr, fmt: (v) => (v == null ? '—' : F.pct(v, 1)) },
    { key: 'moic', label: 'MOIC', get: (r) => r.moic, fmt: (v) => (v == null ? '—' : `${v.toFixed(2)}×`) },
    { key: 'var', label: 'VaR 95', get: (r) => r.risk.var95_eur,
      fmt: (v) => el('span', { class: 'down', title: F.eurExact(v), text: M(v) }) },
  ];
}

function basketCols(F, M) {
  return [
    { key: 'id', label: 'Bought', get: (r) => r.label || r.id },
    { key: 'pos', label: 'Pos', get: (r) => r.position },
    { key: 'ppi', label: 'PPI', get: (r) => r.ppi, fmt: (v) => v.toFixed(1) },
    { key: 'price', label: 'Price', get: (r) => r.value_eur, fmt: (v) => cellNum(M(v), F.eurExact(v)) },
    { key: 'npv', label: 'NPV', get: (r) => r.npv_eur,
      fmt: (v) => el('span', { class: v >= 0 ? 'up' : 'down', title: F.eurExact(v), text: M(v) }) },
    { key: 'ratio', label: 'NPV per €', get: (r) => r._ratio, fmt: (v) => v.toFixed(3) },
  ];
}

const signedM = (M, v) => `${v > 0 ? '+' : ''}${M(v)}`;

function stepTag(s, dir, F) {
  const sign = dir > 0 ? '+' : '−';
  if (s.key === 'anchor_eur') return `${sign}${F.eur(s.step, 1)}`;
  if (s.key === 'dev_cost_eur') return `${sign}${F.eur(s.step, 0)}`;
  if (s.key === 'wacc') return `${sign}${(s.step * 10000).toFixed(0)}bp`;
  if (s.key === 'beta') return `${sign}${s.step.toFixed(3)}`;
  return `${sign}${s.step}${s.unit === '×' ? '' : s.unit}`;
}

function shiftLabel([key, op, v], F) {
  const name = {
    anchor_eur: 'anchor', beta: 'β', wacc: 'WACC', horizon_years: 'horizon',
    dev_cost_eur: 'dev cost', intensity: 'intensity', age_default: 'age',
  }[key] || key;
  if (op === '*') return `${name} ×${v.toFixed(2)}`;
  if (op === '=') return `${name} = ${v}`;
  if (key === 'wacc') return `${name} ${v >= 0 ? '+' : '−'}${Math.abs(v * 10000).toFixed(0)}bp`;
  if (key === 'anchor_eur' || key === 'dev_cost_eur')
    return `${name} ${v >= 0 ? '+' : '−'}${F.eur(Math.abs(v), 1)}`;
  return `${name} ${v >= 0 ? '+' : '−'}${Math.abs(v).toFixed(key === 'beta' ? 3 : 0)}`;
}

/** The model, written out with the live constants substituted in. */
function modelPanel(a, F) {
  const r = a.wacc.toFixed(3);
  const H = a.horizon_years.toFixed(0);
  const src = [
    `value  = ${F.eur(a.anchor_eur, 2)} · e^(${a.beta.toFixed(3)}·(PPI−50))`,
    '         · position · age(A) · evidence(c)',
    `age(A) = e^(−(A−${a.peak_age})²/(2·${a.age_width}²))`,
    `         · (1 + ${a.youth_premium}·max(0, ${a.peak_age}−A))`,
    'evidence(c) = 0.55 + 0.45·c',
    'train  = 100·(0.40·mech + 0.35·age headroom',
    '         + 0.25·ceiling gap)',
    `uplift = ${a.max_uplift} · train/100 · ${a.intensity.toFixed(2)} · (1 − e^(−H/${a.uplift_tau}))`,
    `NPV    = −value − Σ ${F.eur(a.dev_cost_eur * a.intensity, 0)}/(1+${r})^t`,
    `         + value(PPI+uplift, A+${H})/(1+${r})^${H}`,
    `position: ${Object.entries(a.position_mult || POSITION_MULT).map(([k, v]) => `${k} ×${v}`).join('  ')}`,
  ].join('\n');
  return panel('The model', prov('modelled'),
    el('div', {},
      el('pre', { class: 'note', style: { whiteSpace: 'pre-wrap', margin: 0 }, text: src }),
      el('p', { class: 'note', style: { marginTop: '12px' },
        text: 'This is pipeline/stage08_valuation.py re-implemented in the browser so the assumptions can move live. '
          + 'src/scenes/capital.reconcile.mjs asserts the two agree to the euro on value, NPV and trainability at the '
          + 'default assumptions; a disagreement is a bug in this file, not a difference of opinion.' })));
}
