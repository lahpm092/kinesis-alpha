// ============================================================================
// 04 · LEADERBOARD — the book, ranked as financial assets.
//
// This is the ledger surface, so it behaves like a ledger: one row per asset,
// every number in a tabular-numeral column, sortable on anything, and no
// number without its provenance. Performance figures come from stage07 and are
// `measured` or `derived`; everything with a currency sign in front of it comes
// from stage08 and is `modelled` — a stated set of assumptions, not a fact
// about a footballer. The three must never look alike, so each column header
// carries a provenance dot and the key spells the grouping out.
//
// The picture below the tiles is the point of the section: PPI against price,
// with the price curve that PPI alone implies drawn through it. A player far
// off that curve is priced for something other than their output — position,
// assumed age, or how little of them we have actually watched — and that gap is
// where a fund either finds an edge or fools itself.
//
// Renders with no pipeline output (emptyNotice), and with players but no
// valuation (performance-only columns, evidence scatter). Re-renders on the
// 'valuation' bus topic so moving an assumption in Capital moves the book here.
// ============================================================================
import { el, clear, panel, table, tiles, sparkline, chipRow, prov, ns } from '../core/ui.js';
import { emptyNotice } from '../core/data.js';
import { T, ramp, provColor } from '../core/theme.js';

// Below this, stage08's reliability term (0.55 + 0.45·confidence) is doing more
// to set the price than the football is. It is the line between "cheap" and
// "unknown", and the book should always show how much of it sits on each side.
const CONF_FLOOR = 0.5;

const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);

function median(xs) {
  const a = xs.filter((v) => v != null).sort((x, y) => x - y);
  if (!a.length) return null;
  const m = a.length >> 1;
  return a.length % 2 ? a[m] : (a[m - 1] + a[m]) / 2;
}

// Typographic minus, and a sign on quantities where direction is the message.
const signedPct = (v, d = 1) =>
  v == null ? '—' : `${v > 0 ? '+' : v < 0 ? '−' : ''}${Math.abs(v * 100).toFixed(d)}%`;

const gainCls = (v) => (v == null ? '' : v > 0 ? 'up' : v < 0 ? 'down' : '');

// ---------------------------------------------------------------------------
// ranking bases. Each is a different question about the same book, and the
// switch exists because a fund's answer changes with the mandate.

const BASES = [
  {
    value: 'value', label: 'Market value', needsVal: true,
    note: 'Price today: anchor · e^(β·(PPI−50)) · position · age · evidence. '
        + 'The default ordering, and the one that flatters long observations.',
    score: (r) => r.value,
  },
  {
    value: 'output', label: 'Output today', needsVal: false,
    note: 'PPI alone — the weighted composite of the five measured pillars, '
        + 'before any assumption about age, position or development.',
    score: (r) => r.ppi,
  },
  {
    value: 'ceiling', label: 'Ceiling', needsVal: true,
    note: 'Projected PPI at the end of the holding period: output plus the '
        + 'uplift the development programme is modelled to convert.',
    score: (r) => r.projPpi,
  },
  {
    value: 'spread', label: 'Spread', needsVal: true,
    note: 'Projected price over price today. The part of the return that has '
        + 'to be earned rather than bought — and the part most exposed to the model.',
    score: (r) => r.upliftPct,
  },
  {
    value: 'risk', label: 'Risk-adjusted', needsVal: true,
    note: 'NPV per unit of volatility. A large NPV on a player we have watched '
        + 'for thirty seconds is not a large NPV.',
    score: (r) => (r.npv == null || !r.vol ? null : r.npv / r.vol),
  },
];

// ---------------------------------------------------------------------------
// rows: one flat, null-safe record per player, joining stage07 performance to
// stage08 pricing. `overrides` holds a live valuation pushed over the bus.

function buildRows(data, overrides) {
  return (data.players.players || []).map((p) => {
    const v = overrides.get(p.id) || p.valuation || null;
    const value = num(v?.value_eur);
    const proj = num(v?.projected_value_eur);
    return {
      id: p.id,
      label: p.label || p.id,
      club: p.club || '',
      position: p.position || null,
      seconds: num(p.seconds) ?? 0,
      minutes: p.seconds != null ? p.seconds / 60 : null,
      confidence: num(p.confidence),
      ppi: num(p.ppi),
      pillars: p.pillars || {},
      trainability: num(v?.trainability),
      value,
      proj,
      projPpi: num(v?.projected_ppi),
      // stage08 writes uplift_pct; recompute the ratio only if it is absent so
      // that the column never silently disagrees with the pipeline.
      upliftPct: num(v?.uplift_pct) ?? (value && proj ? proj / value - 1 : null),
      npv: num(v?.npv_eur),
      irr: num(v?.irr),
      moic: num(v?.moic),
      injury: num(v?.risk?.injury),
      vol: num(v?.risk?.volatility),
      var95: num(v?.risk?.var95_eur),
      age: num(v?.age),
      ageSrc: v?.age_src || null,
      rank: null,
    };
  });
}

// The value path over the holding period. stage08 publishes only the endpoints,
// so the shape between them is interpolated on its own uplift saturation curve,
// s(t) = (1−e^(−t/τ)) / (1−e^(−H/τ)), applied in log-value. That is exact for
// the e^(β·ΔPPI) term the price is built on and an approximation for the age
// term — hence `modelled`, like everything else in this half of the table.
function valuePath(row, a, n = 14) {
  if (!row || row.value == null || row.proj == null || row.value <= 0) return [];
  const H = num(a?.horizon_years) || 3;
  const tau = num(a?.uplift_tau);
  const denom = tau ? 1 - Math.exp(-H / tau) : null;
  const ratio = row.proj / row.value;
  const out = [];
  for (let i = 0; i < n; i++) {
    const t = (H * i) / (n - 1);
    const s = denom ? (1 - Math.exp(-t / tau)) / denom : t / H;
    out.push(row.value * Math.pow(ratio, s));
  }
  return out;
}

// Provenance colours resolved from the live cascade rather than re-declared:
// the ledger surface overrides .prov--* to lighter variants, and a duplicated
// hex here would drift the first time that stylesheet changes.
function provInk(host) {
  const out = {};
  for (const src of ['measured', 'derived', 'modelled']) {
    const probe = el('span', {
      class: `prov prov--${src}`,
      style: { position: 'absolute', visibility: 'hidden', pointerEvents: 'none' },
    });
    host.append(probe);
    const c = getComputedStyle(probe).color;
    probe.remove();
    out[src] = c || provColor(src);
  }
  return out;
}

// ---------------------------------------------------------------------------
// columns

function buildColumns({ hasVal, pillarKeys, pillarWeights, assumptions, fmt, basis, squadOf }) {
  const money = (v, r) =>
    el('span', { title: v == null ? 'not priced' : fmt.eurExact(v), text: fmt.eur(v, 1) });

  const cols = [
    {
      key: 'rank', label: '#', src: null, get: (r) => r.rank,
      help: `Rank under the current basis — ${basis.label}. Sorting a column does not change it.`,
      fmt: (v) => (v == null ? '—' : String(v)),
    },
    {
      key: 'player', label: 'Player', src: null, get: (r) => r.label,
      help: 'Identity is a kit, a gait and an appearance embedding — no names, no jersey numbers on this footage. '
          + 'A · or B after a name is the side that player is on in the Simulator right now.',
      fmt: (v, r) => {
        const side = squadOf ? squadOf(r.id) : null;
        return el('span', { title: `${r.id}${r.club ? ` · ${r.club}` : ''}` }, v,
          side ? el('span', {
            class: 'mono',
            style: { marginLeft: '6px', fontSize: '9px', opacity: 0.75,
                     color: side === 'a' ? 'var(--side-a)' : 'var(--side-b)' },
            title: `On the pitch in the Simulator, side ${side.toUpperCase()}`,
            text: side.toUpperCase(),
          }) : null);
      },
    },
    {
      key: 'pos', label: 'Pos', src: 'derived', get: (r) => r.position,
      help: 'Position group inferred from mean position along the attacking axis.',
    },
    {
      key: 'min', label: 'Min', src: 'measured', get: (r) => r.minutes,
      help: 'Minutes of footage pooled into this record. The evidence base for every other column.',
      fmt: (v) => fmt.n(v, 1),
    },
    {
      key: 'conf', label: 'Conf', src: 'derived', get: (r) => r.confidence,
      help: 'Observation depth, 0–1: (1−e^(−s/600)) · (0.60 + 0.40·(1−e^(−(V−1)/1.5))) over seconds s and V videos.',
      fmt: (v) => fmt.pct(v, 0),
      cls: (v) => (v != null && v < CONF_FLOOR ? 'muted' : ''),
    },
    {
      key: 'ppi', label: 'PPI', src: 'derived', get: (r) => r.ppi,
      help: 'Player performance index, 0–100: the five pillars combined on the catalogue weights.',
      fmt: (v) => fmt.idx(v),
    },
  ];

  for (const k of pillarKeys) {
    const w = num(pillarWeights?.[k]);
    cols.push({
      key: `p_${k}`, label: k.slice(0, 3).toUpperCase(), src: 'derived',
      get: (r) => num(r.pillars?.[k]),
      help: `${k[0].toUpperCase()}${k.slice(1)} pillar, 0–100`
          + `${w != null ? ` · ${Math.round(w * 100)}% of PPI` : ''}. `
          + 'Percentile-scored against the cohort, renormalised over the metrics actually covered.',
      fmt: (v) => fmt.idx(v),
    });
  }

  if (!hasVal) return cols;

  cols.push(
    {
      key: 'train', label: 'Train', src: 'modelled', get: (r) => r.trainability,
      help: 'Trainability 0–100: mechanical headroom (0.40) + age headroom (0.35) + ceiling gap (0.25). '
          + 'A pronounced asymmetry counts as upside here — it is a deficit a programme moves.',
      fmt: (v) => fmt.idx(v),
    },
    {
      key: 'value', label: 'Value', src: 'modelled', get: (r) => r.value,
      help: 'anchor · e^(β·(PPI−50)) · position · age curve · evidence discount.',
      fmt: money,
    },
    {
      key: 'proj', label: 'Projected', src: 'modelled', get: (r) => r.proj,
      help: `The same valuation at the post-programme PPI and age, ${num(assumptions?.horizon_years) || 3} years out.`,
      fmt: money,
    },
    {
      key: 'uplift', label: 'Uplift', src: 'modelled', get: (r) => r.upliftPct,
      help: 'Projected price over price today.',
      fmt: (v) => signedPct(v, 1), cls: gainCls,
    },
    {
      key: 'npv', label: 'NPV', src: 'modelled', get: (r) => r.npv,
      help: `−acquisition − Σ dev cost/(1+r)^t + sale/(1+r)^H at a WACC of ${assumptions?.wacc != null ? `${(assumptions.wacc * 100).toFixed(1)}%` : 'the stated rate'}.`,
      fmt: (v, r) => el('span', {
        title: v == null ? 'not priced' : `${fmt.eurExact(v)}${r.moic != null ? ` · MOIC ${r.moic.toFixed(2)}×` : ''}`,
        text: fmt.eur(v, 1),
      }),
      cls: gainCls,
    },
    {
      key: 'irr', label: 'IRR', src: 'modelled', get: (r) => r.irr,
      help: 'Bisection on the yearly flows. Blank where the sign never changes.',
      fmt: (v) => signedPct(v, 0), cls: gainCls,
    },
    {
      key: 'inj', label: 'Injury', src: 'modelled', get: (r) => r.injury,
      help: 'Hazard weight from limb asymmetry and acceleration load. A risk weight, not a diagnosis.',
      fmt: (v) => fmt.pct(v, 0),
      cls: (v) => (v != null && v >= 0.35 ? 'down' : ''),
    },
    {
      key: 'vol', label: 'σ', src: 'modelled', get: (r) => r.vol,
      help: 'Volatility: dispersion across a player\'s own observations, plus a penalty for thin evidence. '
          + 'Denominator of the risk-adjusted basis.',
      fmt: (v, r) => el('span', {
        title: r.var95 != null ? `VaR₉₅ ${fmt.eur(r.var95, 1)}` : '',
        text: fmt.pct(v, 0),
      }),
    },
    {
      key: 'path', label: 'Value path', src: 'modelled',
      get: (r) => valuePath(r, assumptions),
      sort: (r) => r.upliftPct,
      help: 'Modelled value over the holding period, interpolated on the uplift saturation curve. '
          + 'Shape only — each row is scaled to its own range.',
      fmt: (v, r) => {
        if (!v.length) return '—';
        const up = (r.upliftPct ?? 0) >= 0;
        const s = sparkline(v, {
          width: 92, height: 20, stroke: up ? T.up2 : T.down2,
          strokeWidth: 1.2, fill: up ? T.up2 : T.down2, fillOpacity: 0.16,
        });
        s.style.display = 'block';
        const wrap = el('span', {
          title: `${fmt.eur(r.value, 1)} → ${fmt.eur(r.proj, 1)} over `
               + `${num(assumptions?.horizon_years) || 3} years`,
        });
        wrap.append(s);
        return wrap;
      },
    },
  );
  return cols;
}

// A provenance dot on every measured/derived/modelled header. table() only
// toggles the .sorted class on re-render, so these survive sorting.
function applyProvDots(t, cols, ink) {
  const ths = t.querySelectorAll('thead th');
  ths.forEach((th, i) => {
    const c = cols[i];
    if (!c || !c.src) return;
    th.append(el('i', {
      title: c.src,
      style: {
        display: 'inline-block', width: '5px', height: '5px', borderRadius: '50%',
        marginLeft: '5px', verticalAlign: 'middle', background: ink[c.src],
      },
    }));
  });
}

// ---------------------------------------------------------------------------
// scatter — inline SVG, no library.

const SVG_W = 1000, SVG_H = 520;
const PAD = { l: 96, r: 26, t: 26, b: 58 };

function axisTicks(lo, hi, target = 5) {
  const span = hi - lo || 1;
  const raw = span / Math.max(1, target);
  const mag = Math.pow(10, Math.floor(Math.log10(raw)));
  const norm = raw / mag;
  const step = (norm >= 5 ? 10 : norm >= 2 ? 5 : norm >= 1 ? 2 : 1) * mag;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step)
    out.push(Number(v.toFixed(10)));
  return out;
}

function svgText(x, y, s, attrs = {}) {
  const n = ns('text', {
    x, y, fill: T.ledgerInk2, 'font-family': T.mono, 'font-size': 10, ...attrs,
  });
  n.textContent = s;
  return n;
}

/**
 * mode 'priced'   x = PPI, y = modelled value, r = observed minutes,
 *                 colour = trainability, plus the price curve PPI alone implies.
 * mode 'evidence' no valuation to plot against, so the honest picture is output
 *                 against how much of the player we have actually seen.
 */
function scatterPlot(rows, { mode, assumptions, fmt, onPick }) {
  const svg = ns('svg', {
    viewBox: `0 0 ${SVG_W} ${SVG_H}`, role: 'img',
    'aria-label': mode === 'priced' ? 'PPI against modelled value' : 'PPI against observed footage',
  });
  svg.style.width = '100%';
  svg.style.height = 'auto';
  svg.style.display = 'block';

  const yOf = mode === 'priced' ? (r) => r.value : (r) => r.minutes;
  const sizeOf = mode === 'priced' ? (r) => r.minutes : (r) => r.confidence;
  const colourOf = mode === 'priced'
    ? (r) => (r.trainability == null ? null : r.trainability / 100)
    : (r) => r.confidence;

  const pts = rows.filter((r) => r.ppi != null && yOf(r) != null);
  if (pts.length < 1) {
    svg.append(svgText(SVG_W / 2, SVG_H / 2, 'nothing to plot — no PPI on this book',
      { 'text-anchor': 'middle', 'font-size': 12 }));
    return { node: svg, select() {} };
  }

  // ---- scales ----
  const xs = pts.map((r) => r.ppi);
  let x0 = Math.min(...xs), x1 = Math.max(...xs);
  const xPad = (x1 - x0) * 0.09 || 3;
  x0 -= xPad; x1 += xPad;
  const yMax = Math.max(...pts.map(yOf)) * 1.12 || 1;
  const y0 = 0, y1 = yMax;                      // money and time both start at zero
  const X = (v) => PAD.l + ((v - x0) / (x1 - x0)) * (SVG_W - PAD.l - PAD.r);
  const Y = (v) => SVG_H - PAD.b - ((v - y0) / (y1 - y0)) * (SVG_H - PAD.t - PAD.b);

  const sizes = pts.map(sizeOf).filter((v) => v != null);
  const sLo = sizes.length ? Math.min(...sizes) : 0;
  const sHi = sizes.length ? Math.max(...sizes) : 1;
  const R = (v) => (v == null ? 4 : 4.5 + 11 * Math.sqrt(sHi > sLo ? (v - sLo) / (sHi - sLo) : 0.5));

  // ---- grid + axes ----
  const grid = ns('g');
  for (const t of axisTicks(y0, y1, 5)) {
    grid.append(ns('line', {
      x1: PAD.l, x2: SVG_W - PAD.r, y1: Y(t), y2: Y(t),
      stroke: T.ledgerHair, 'stroke-width': 1,
    }));
    grid.append(svgText(PAD.l - 10, Y(t) + 3.5,
      mode === 'priced' ? fmt.eur(t, 1) : fmt.n(t, 0), { 'text-anchor': 'end' }));
  }
  for (const t of axisTicks(x0, x1, 6)) {
    grid.append(ns('line', {
      x1: X(t), x2: X(t), y1: PAD.t, y2: SVG_H - PAD.b,
      stroke: T.ledgerHair, 'stroke-width': 1, opacity: 0.55,
    }));
    grid.append(svgText(X(t), SVG_H - PAD.b + 16, fmt.n(t, 0), { 'text-anchor': 'middle' }));
  }
  svg.append(grid);
  svg.append(svgText(SVG_W / 2, SVG_H - 14, 'PPI · measured output composite',
    { 'text-anchor': 'middle', 'letter-spacing': '0.18em' }));
  svg.append(svgText(18, SVG_H - PAD.b,
    mode === 'priced' ? 'MODELLED VALUE' : 'OBSERVED MINUTES',
    { 'letter-spacing': '0.18em', 'text-anchor': 'start',
      transform: `rotate(-90 18 ${SVG_H - PAD.b})` }));

  // ---- the price curve PPI alone implies ----
  // value = anchor·e^(β·(PPI−50))·position·age·evidence, so a curve fitted with
  // the book's median scale factor isolates exactly those three non-football
  // terms: distance from the curve is what a player is priced for besides output.
  const beta = num(assumptions?.beta);
  let k = null;
  if (mode === 'priced' && beta && pts.length >= 3) {
    k = median(pts.map((r) => r.value / Math.exp(beta * (r.ppi - 50)))
                  .filter((v) => Number.isFinite(v) && v > 0));
  }
  if (k) {
    let d = '';
    for (let i = 0; i <= 60; i++) {
      const ppi = x0 + ((x1 - x0) * i) / 60;
      const v = k * Math.exp(beta * (ppi - 50));
      d += `${i ? 'L' : 'M'}${X(ppi).toFixed(1)},${Y(Math.min(v, y1)).toFixed(1)}`;
    }
    svg.append(ns('path', {
      d, fill: 'none', stroke: T.ledgerInk2, 'stroke-width': 1.1,
      'stroke-dasharray': '5 4', opacity: 0.85,
    }));
    // The curve rises left to right, so the top-left corner is the one region
    // of the plot it and the points both leave empty. Key it there.
    svg.append(ns('line', {
      x1: PAD.l + 12, x2: PAD.l + 42, y1: PAD.t + 10, y2: PAD.t + 10,
      stroke: T.ledgerInk2, 'stroke-width': 1.1, 'stroke-dasharray': '5 4',
    }));
    svg.append(svgText(PAD.l + 48, PAD.t + 13.5,
      `price implied by PPI alone · β=${beta}`,
      { 'text-anchor': 'start', 'font-size': 9.5, 'letter-spacing': '0.1em' }));
  }

  // ---- points ----
  const marks = new Map();
  const layer = ns('g');
  for (const r of [...pts].sort((a, b) => R(sizeOf(b)) - R(sizeOf(a)))) {
    const c = colourOf(r);
    const dot = ns('circle', {
      cx: X(r.ppi).toFixed(1), cy: Y(yOf(r)).toFixed(1), r: R(sizeOf(r)).toFixed(1),
      fill: c == null ? T.ledgerInk2 : ramp(c),
      'fill-opacity': c == null ? 0.35 : 0.82,
      stroke: T.ledger, 'stroke-width': 1,
    });
    dot.style.cursor = 'pointer';
    const resid = k ? r.value / (k * Math.exp(beta * (r.ppi - 50))) : null;
    const tip = ns('title');
    tip.textContent = [
      `${r.label}${r.position ? ` · ${r.position}` : ''}`,
      `PPI ${fmt.idx(r.ppi)}`,
      mode === 'priced' ? `value ${fmt.eur(r.value, 1)}` : `confidence ${fmt.pct(r.confidence, 0)}`,
      `${fmt.n(r.minutes, 1)} min observed`,
      mode === 'priced' && r.trainability != null ? `trainability ${fmt.idx(r.trainability)}` : null,
      resid ? `${resid.toFixed(2)}× the price its PPI alone implies` : null,
    ].filter(Boolean).join('  ·  ');
    dot.append(tip);
    dot.addEventListener('click', () => onPick(r.id));
    marks.set(r.id, dot);
    layer.append(dot);

    // The top five under the current basis are the only labelled points; the
    // switch above the table is meant to change this picture, not just the rows.
    if (r.rank != null && r.rank <= 5) {
      layer.append(svgText(X(r.ppi), Y(yOf(r)) - R(sizeOf(r)) - 6, String(r.rank), {
        'text-anchor': 'middle', fill: T.ledgerInk, 'font-size': 10.5,
      }));
    }
  }
  svg.append(layer);

  return {
    node: svg,
    select(id) {
      for (const [pid, dot] of marks) {
        const on = pid === id;
        dot.setAttribute('stroke', on ? T.up2 : T.ledger);
        dot.setAttribute('stroke-width', on ? 2.2 : 1);
      }
    },
  };
}

// ---------------------------------------------------------------------------
// the rail beside the scatter: how to read it, and the provenance key.

function legendRail({ mode, rows, cols, fmt, plotted, assumptions }) {
  const swatch = (label, gradient) => el('div', { style: { marginBottom: '14px' } },
    el('div', { class: 'note', style: { marginBottom: '5px' } }, label),
    el('div', {
      style: {
        height: '8px', border: `1px solid ${T.ledgerHair}`,
        background: gradient,
      },
    }),
    el('div', {
      class: 'note',
      style: { display: 'flex', justifyContent: 'space-between', marginTop: '3px' },
    }, el('span', { text: mode === 'priced' ? '0' : '0%' }),
       el('span', { text: mode === 'priced' ? '100' : '100%' })));

  // radius legend, drawn at the same scale rule the plot uses
  const sizes = rows.map((r) => (mode === 'priced' ? r.minutes : r.confidence))
                    .filter((v) => v != null);
  const sLo = sizes.length ? Math.min(...sizes) : 0;
  const sHi = sizes.length ? Math.max(...sizes) : 1;
  const rad = ns('svg', { viewBox: '0 0 260 58' });
  rad.style.width = '100%'; rad.style.height = 'auto'; rad.style.display = 'block';
  [0, 0.5, 1].forEach((f, i) => {
    const v = sLo + (sHi - sLo) * f;
    const r = 4.5 + 11 * Math.sqrt(f);
    const cx = 26 + i * 84;
    rad.append(ns('circle', {
      cx, cy: 20, r, fill: 'none', stroke: T.ledgerInk2, 'stroke-width': 1,
    }));
    const n = ns('text', {
      x: cx, y: 52, 'text-anchor': 'middle', fill: T.ledgerInk2,
      'font-family': T.mono, 'font-size': 9.5,
    });
    n.textContent = mode === 'priced' ? `${fmt.n(v, 1)} min` : fmt.pct(v, 0);
    rad.append(n);
  });

  const group = (src) => {
    const names = cols.filter((c) => c.src === src).map((c) => c.label);
    if (!names.length) return null;
    return el('div', { style: { marginBottom: '7px' } },
      prov(src), ' ',
      el('span', { class: 'note', style: { display: 'inline' }, text: names.join(', ') }));
  };

  const H = num(assumptions?.horizon_years);
  return el('div', {},
    el('p', { class: 'note' },
      mode === 'priced'
        ? 'Each dot is an asset. Height is what the model says it is worth, '
        + 'width along the floor is what the footage says it produces. The dashed '
        + 'line is the price PPI alone implies; a dot above it is paid for position, '
        + 'assumed age or a long look, a dot below it is paid down for the same reasons.'
        : 'No valuation has been computed, so the only honest picture is output '
        + 'against evidence: how much football we saw, and what it said. Dots low '
        + 'on the chart are unpriced for a reason.'),
    el('div', { class: 'hairline' }),
    swatch(
      mode === 'priced' ? 'Colour · trainability' : 'Colour · confidence',
      `linear-gradient(90deg, ${ramp(0)}, ${ramp(0.25)}, ${ramp(0.5)}, ${ramp(0.75)}, ${ramp(1)})`),
    el('div', { class: 'note', style: { marginBottom: '4px' } },
      mode === 'priced' ? 'Radius · observed minutes' : 'Radius · confidence'),
    rad,
    el('div', { class: 'hairline' }),
    el('div', {}, group('measured'), group('derived'), group('modelled')),
    el('p', { class: 'note', style: { marginTop: '10px' } },
      `${plotted} of ${rows.length} plotted`
      + `${H ? ` · ${H}-year hold` : ''}`
      + '. A player with no PPI has no metric coverage at all and is omitted from the picture, not from the book.'));
}

// ---------------------------------------------------------------------------

export function init({ data, mount, bus, fmt }) {
  if (!mount) return;
  clear(mount);

  if (!data || !data.ready || !(data.players?.players || []).length) {
    mount.append(emptyNotice('The ranked book'));
    return;
  }

  const ink = provInk(mount);
  const overrides = new Map();          // live valuation pushed from Capital
  const squadSide = new Map();          // id → 'a'|'b', the Simulator's XIs
  let assumptions = data.valuation?.assumptions || null;
  let rows = buildRows(data, overrides);
  let hasVal = rows.some((r) => r.value != null);
  let basisKey = null;
  let selected = null;

  // Pillar order comes from the catalogue so the UI never invents one.
  let pillarKeys = Object.keys(data.pillars || {});
  if (!pillarKeys.length) {
    const seen = new Set();
    for (const r of rows) for (const k of Object.keys(r.pillars || {})) seen.add(k);
    pillarKeys = [...seen];
  }

  // ---- shell ----
  const root = el('div', { style: { display: 'grid', gap: 'clamp(16px, 2vw, 28px)' } });
  const chipHost = el('div');
  const basisNote = el('p', { class: 'note', style: { marginTop: '10px' } });
  const tileHost = el('div');
  const scatterHost = el('div');
  const railHost = el('div');
  const tableHost = el('div', { style: { overflowX: 'auto' } });
  const tableFoot = el('p', { class: 'note', style: { marginTop: '12px' } });
  const headCount = el('span');
  const scatterHead = el('span');

  root.append(
    panel('Ranking basis', headCount, [chipHost, basisNote]),
    tileHost,
    el('div', { class: 'split split--rail' },
      panel('Output against price', scatterHead, scatterHost),
      panel('How to read it', null, railHost)),
    panel('The book', el('span', {
      text: (data.players.generated || '').slice(0, 10) || 'ungenerated',
    }), [tableHost, tableFoot]),
  );
  mount.append(root);

  // ---- painting ----
  function availableBases() {
    return BASES.filter((b) => !b.needsVal || hasVal);
  }

  function currentBasis() {
    const avail = availableBases();
    return avail.find((b) => b.value === basisKey) || avail[0];
  }

  function rankRows(basis) {
    const scored = [...rows].sort((a, b) => {
      const va = basis.score(a), vb = basis.score(b);
      if (va == null && vb == null) return 0;
      if (va == null) return 1;
      if (vb == null) return -1;
      return vb - va;
    });
    scored.forEach((r, i) => { r.rank = basis.score(r) == null ? null : i + 1; });
  }

  function paintTiles() {
    const values = rows.map((r) => r.value).filter((v) => v != null);
    const ppis = rows.map((r) => r.ppi).filter((v) => v != null);
    const seconds = rows.reduce((a, r) => a + r.seconds, 0);
    const above = rows.filter((r) => (r.confidence ?? 0) >= CONF_FLOOR).length;
    const lo = ppis.length ? Math.min(...ppis) : null;
    const hi = ppis.length ? Math.max(...ppis) : null;

    clear(tileHost).append(tiles([
      {
        k: 'Book value', src: 'modelled',
        v: values.length ? fmt.eur(values.reduce((a, b) => a + b, 0), 1) : '—',
        sub: values.length ? `${values.length} of ${rows.length} priced`
                           : 'run stage08_valuation.py',
      },
      {
        k: 'Median PPI', src: 'derived',
        v: fmt.idx(median(ppis)),
        sub: ppis.length ? `range ${fmt.idx(lo)} – ${fmt.idx(hi)}` : 'no metric coverage',
      },
      {
        k: 'Observed footage', src: 'measured',
        v: seconds ? fmt.dur(seconds) : '—',
        sub: `${data.videos.videos.length || 0} match${data.videos.videos.length === 1 ? '' : 'es'} ingested`,
      },
      {
        k: `Above conf ${CONF_FLOOR.toFixed(2)}`, src: 'derived',
        v: String(above),
        sub: `of ${rows.length} · below it, price is set by the evidence discount`,
      },
    ], 4));
  }

  function paint() {
    const basis = currentBasis();
    basisKey = basis.value;
    rankRows(basis);

    headCount.textContent = `${rows.length} assets · ${hasVal ? 'priced' : 'unpriced'}`;
    basisNote.textContent = basis.note;

    clear(chipHost).append(chipRow(
      availableBases().map((b) => ({ value: b.value, label: b.label, title: b.note })),
      { active: basis.value, onPick: (v) => { basisKey = v; paint(); } }));

    // ---- scatter ----
    const mode = hasVal ? 'priced' : 'evidence';
    const plot = scatterPlot(rows, {
      mode, assumptions, fmt,
      onPick: (id) => { selected = id; bus.emit('player', id); applySelection(); },
    });
    clear(scatterHost).append(plot.node);
    scatterHead.textContent = mode === 'priced'
      ? 'PPI × value · radius = minutes · colour = trainability'
      : 'PPI × footage · radius = confidence';

    // ---- table ----
    const cols = buildColumns({
      hasVal, pillarKeys, pillarWeights: data.pillarWeights, assumptions, fmt, basis,
      squadOf: (id) => squadSide.get(id) || null,
    });
    const t = table(cols, rows, {
      sortKey: 'rank', sortDir: 1,               // the basis ordering, ascending
      rowId: (r) => r.id,
      onRow: (r) => { selected = r.id; bus.emit('player', r.id); applySelection(); },
      // table() runs this during construction, before `t` is bound, so the
      // selection is re-applied off the tbody it hands us rather than off `t`.
      onRender: (tbody) => {
        for (const tr of tbody.querySelectorAll('tr'))
          tr.classList.toggle('sel', tr.dataset.id === (selected || ''));
      },
    });
    applyProvDots(t, cols, ink);
    clear(tableHost).append(t);

    const modelledAge = rows.filter((r) => r.ageSrc === 'modelled').length;
    const noPpi = rows.filter((r) => r.ppi == null).length;
    const fielded = rows.filter((r) => squadSide.has(r.id)).length;
    tableFoot.textContent = [
      'Click a row to open the player.',
      fielded
        ? `${fielded} of these ${rows.length} are on the pitch in the Simulator; the rest of its `
          + 'twenty-two are synthetic fillers built from the cohort median.'
        : null,
      hasVal && modelledAge
        ? `Age is modelled at ${fmt.n(num(assumptions?.age_default) ?? rows.find((r) => r.age != null)?.age, 0)} years for ${modelledAge} of ${rows.length} — no camera can see it, and it is the largest single driver of a transfer price.`
        : null,
      noPpi ? `${noPpi} player${noPpi === 1 ? ' carries' : 's carry'} no PPI: no metric in any pillar was computable from their footage.` : null,
      hasVal ? null : 'No valuation loaded — performance columns only.',
    ].filter(Boolean).join(' ');

    clear(railHost).append(legendRail({
      mode, rows, cols, fmt, assumptions,
      plotted: rows.filter((r) => r.ppi != null
        && (mode === 'priced' ? r.value != null : r.minutes != null)).length,
    }));

    currentTable = t;
    currentPlot = plot;
    applySelection();
  }

  let currentTable = null;
  let currentPlot = null;

  function applySelection() {
    if (currentTable) currentTable.select(selected || '');
    if (currentPlot) currentPlot.select(selected || '');
  }

  // ---- live valuation ----
  // Capital re-runs the model in the browser and publishes the result; the book
  // must reprice without a reload. Payload shape is defensive: Map by id, array
  // of records, or the whole valuation document.
  let repaint = 0;
  const schedule = () => {
    if (repaint) return;
    repaint = requestAnimationFrame(() => { repaint = 0; paintTiles(); paint(); });
  };

  // Which players the Simulator actually fielded. Replayed, because the
  // Simulator picks its XIs on its own boot and that regularly happens before
  // this section is mounted.
  bus.on('squad', (squads) => {
    squadSide.clear();
    for (const side of ['a', 'b'])
      for (const id of (squads && squads[side]) || []) squadSide.set(id, side);
    schedule();
  }, { replay: true });

  bus.on('valuation', (payload) => {
    overrides.clear();
    let list = null;
    if (payload instanceof Map) list = [...payload.values()];
    else if (Array.isArray(payload)) list = payload;
    else if (payload && Array.isArray(payload.players)) {
      list = payload.players;
      if (payload.assumptions) assumptions = payload.assumptions;
    }
    if (list) for (const v of list) if (v && v.id) overrides.set(v.id, v);
    rows = buildRows(data, overrides);
    hasVal = rows.some((r) => r.value != null);
    // Capital publishes on every slider tick. Rebuilding a forty-seven-row,
    // twenty-column table per input event is the one thing here that can drop
    // frames, so coalesce to one repaint per animation frame.
    schedule();
  }, { replay: true });

  // Selection is shared with Profiles; follow it rather than fighting it.
  bus.on('player', (id) => {
    if (id === selected) return;
    selected = id || null;
    applySelection();
  });

  paintTiles();
  paint();
}
