// PROFILES — the book of assets, one page per person.
//
// The pipeline pooled every observation of a body into one record; this scene
// renders that record without adding to it. Nothing here computes a
// performance number. The only arithmetic is presentational: cohort medians of
// pillar scores for the radar's reference ring, and the share-of-a-match
// framing on the evidence scale. Both are aggregates of numbers stage07
// already wrote, and both say so on screen.
//
// The load-bearing job of this section is honesty about depth. A 27-second
// look and a 90-minute look produce the same-shaped record, and the difference
// between them is the difference between a scouting note and a valuation. So
// seconds get a log scale with a match-length end stop, missing metrics are
// printed rather than dropped, and a simulator parameter that fell back to the
// cohort median is tagged `modelled` no matter what the catalogue calls it.

import { el, clear, panel, prov, metricRow, sparkline, chipRow, ns } from '../core/ui.js';
import { emptyNotice } from '../core/data.js';
import { T } from '../core/theme.js';

// Thresholds owned by the pipeline (pipeline/config.py). They are not in the
// catalogue, so they are restated here to draw the baselines the metric
// definitions refer to — never to compute anything.
const SPRINT_MS = 7.0;          // config.SPRINT_MS, Reche-Soto 2023
const MATCH_SECONDS = 90 * 60;  // the end stop on the evidence scale

const PILLAR_ORDER = ['athletic', 'technical', 'spatial', 'mechanical', 'cognitive'];
const POSITION_ORDER = ['GK', 'DF', 'MF', 'FW', 'REF'];
const HEX = /^#[0-9a-fA-F]{3,8}$/;   // kit colours come from JSON; they go into
                                     // inline styles, so they get validated

const CSS = `
.pf-rail { display: flex; flex-direction: column; gap: 12px; }
.pf-search input {
  width: 100%; font-family: var(--mono); font-size: 12px; padding: 8px 10px;
  background: var(--coal-3); color: var(--bone);
  border: 1px solid var(--coal-hair); outline: none;
}
.pf-search input:focus { border-color: var(--amber-2); }
.pf-search input::placeholder { color: var(--bone-2); opacity: 0.7; }
.pf-list {
  position: relative;   /* so a row's offsetTop is measured against the list */
  max-height: min(70vh, 720px); overflow-y: auto; scrollbar-width: thin;
  border-top: 1px solid var(--coal-hair);
}
.pf-row {
  display: grid; grid-template-columns: 16px 1fr auto; gap: 10px;
  align-items: center; width: 100%; text-align: left;
  padding: 9px 12px; cursor: pointer; background: transparent;
  border: 0; border-bottom: 1px solid var(--coal-hair);
  color: var(--bone); font-family: var(--serif);
  transition: background 0.15s var(--ease);
}
.pf-row:hover { background: var(--coal-3); }
.pf-row.on { background: color-mix(in srgb, var(--amber) 16%, transparent); }
.pf-row .col { display: block; min-width: 0; }
.pf-row .nm { display: block; font-size: 14px; line-height: 1.25; }
.pf-row .sub {
  display: block; font-family: var(--mono); font-size: 9.5px; letter-spacing: 0.14em;
  text-transform: uppercase; color: var(--bone-2);
}
.pf-row .ppi {
  font-family: var(--mono); font-size: 15px; font-variant-numeric: tabular-nums;
  color: var(--amber-2); text-align: right;
}
.pf-row .conf {
  display: block; height: 2px; background: var(--coal-3);
  position: relative; margin-top: 4px;
}
.pf-row .conf i { position: absolute; inset: 0 auto 0 0; background: var(--bone-2); }
.pf-swatch {
  display: inline-block; width: 14px; height: 14px; flex: none;
  border: 1px solid var(--coal-hair); vertical-align: -2px;
}
.pf-swatch--none { border-style: dashed; opacity: 0.6; }
.pf-id {
  display: grid; grid-template-columns: auto 1fr; gap: 16px; align-items: start;
}
.pf-id h3 { font-size: clamp(24px, 2.6vw, 34px); line-height: 1.1; }
.pf-id .meta {
  font-family: var(--mono); font-size: 10px; letter-spacing: 0.18em;
  text-transform: uppercase; color: var(--bone-2); margin-top: 6px;
}
.pf-kits { display: flex; gap: 6px; align-items: center; padding-top: 8px; }
.pf-facts {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
  gap: 14px 22px; margin-top: 16px;
}
.pf-fact .k {
  font-family: var(--mono); font-size: 9.5px; letter-spacing: 0.18em;
  text-transform: uppercase; color: var(--bone-2);
}
.pf-fact .v {
  font-family: var(--mono); font-size: 17px; font-variant-numeric: tabular-nums;
  margin-top: 3px;
}
.pf-fact .s { font-family: var(--mono); font-size: 10px; color: var(--bone-2); }
.pf-ev { width: 100%; max-width: 520px; height: auto; display: block; }
.pf-ev-cap {
  font-family: var(--mono); font-size: 12px; letter-spacing: 0.16em;
  text-transform: uppercase; margin: 6px 0 2px;
}
.pf-radar { width: 100%; max-width: 380px; height: auto; display: block; margin: 0 auto; }
.pf-legend {
  display: flex; gap: 16px; flex-wrap: wrap; justify-content: center;
  font-family: var(--mono); font-size: 9.5px; letter-spacing: 0.14em;
  text-transform: uppercase; color: var(--bone-2); margin-top: 8px;
}
.pf-fam + .pf-fam { margin-top: 18px; }
.pf-missing .val { font-size: 11px; color: var(--bone-2); font-style: italic; }
.pf-missing .lbl { opacity: 0.72; }
.pf-missing .bar { opacity: 0.3; }
.pf-desc .bar i { opacity: 0.45; }
.pf-spark svg { width: 100%; height: 46px; display: block; }
.pf-sk { display: flex; justify-content: space-between; gap: 12px;
         font-family: var(--mono); font-size: 9.5px; letter-spacing: 0.14em;
         text-transform: uppercase; color: var(--bone-2); margin-bottom: 3px; }
.pf-sk + .pf-spark { margin-bottom: 14px; }
.pf-sim {
  display: grid; grid-template-columns: 1fr auto; gap: 4px 12px;
  align-items: baseline; padding: 8px 0;
  border-bottom: 1px solid var(--coal-hair);
}
.pf-sim:last-child { border-bottom: 0; }
.pf-sim .k { font-family: var(--mono); font-size: 12px; }
.pf-sim .v { font-family: var(--mono); font-size: 14px; font-variant-numeric: tabular-nums; }
.pf-sim .s { grid-column: 1 / -1; font-family: var(--mono); font-size: 9.5px;
             color: var(--bone-2); }
.pf-note-link { color: var(--amber-2); }
`;

// ---------------------------------------------------------------------------
// small helpers

const num = (v) => (typeof v === 'number' && Number.isFinite(v) ? v : null);
const safeHex = (v) => (typeof v === 'string' && HEX.test(v) ? v : null);
const lc = (s) => String(s == null ? '' : s).toLowerCase();

function median(values) {
  const v = values.filter((x) => num(x) != null).sort((a, b) => a - b);
  if (!v.length) return null;
  const m = v.length >> 1;
  return v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
}

// How much to believe a record, in words. The number alone reads as precision
// it does not have.
function confidenceWord(c) {
  if (c == null) return 'unscored';
  if (c < 0.10) return 'provisional';
  if (c < 0.30) return 'thin';
  if (c < 0.60) return 'workable';
  return 'solid';
}

function kitSwatch(kit, title) {
  const p = safeHex(kit?.primary);
  const s = safeHex(kit?.secondary);
  if (!p) return el('span', { class: 'pf-swatch pf-swatch--none', title: 'kit not sampled' });
  return el('span', {
    class: 'pf-swatch',
    title: title || (s ? `${p} / ${s}` : p),
    style: { background: s ? `linear-gradient(105deg, ${p} 0 66%, ${s} 66% 100%)` : p },
  });
}

// ---------------------------------------------------------------------------
// the evidence scale — a log axis from 5 s to a full match, so 20 seconds
// cannot be mistaken for 40 minutes.

function evidenceScale(seconds, fmt) {
  const W = 320, H = 46, pad = 6, lo = 5, hi = MATCH_SECONDS;
  const x = (s) => pad + (Math.log(Math.max(lo, Math.min(hi, s))) - Math.log(lo))
    / (Math.log(hi) - Math.log(lo)) * (W - pad * 2);
  // ns(), never el(): an <svg> made with createElement lands in the HTML
  // namespace and paints nothing.
  const svg = ns('svg', {
    class: 'pf-ev', viewBox: `0 0 ${W} ${H}`, role: 'img',
    'aria-label': `observed footage ${fmt.dur(seconds || 0)} of a 90-minute match`,
  });
  const y = 16;
  svg.append(ns('line', { x1: pad, x2: W - pad, y1: y, y2: y,
                          stroke: T.coalHair, 'stroke-width': 4 }));
  const s = num(seconds) || 0;
  // Colour says the same thing as the length, for anyone reading fast.
  const fill = s < 60 ? T.down2 : s < 600 ? T.amber : T.up2;
  if (s > 0) {
    svg.append(ns('line', { x1: pad, x2: x(s), y1: y, y2: y,
                            stroke: fill, 'stroke-width': 4 }));
    svg.append(ns('circle', { cx: x(s), cy: y, r: 3.5, fill }));
  }
  for (const [sec, label] of [[10, '10s'], [30, '30s'], [60, '1m'], [300, '5m'],
                              [900, '15m'], [MATCH_SECONDS, '90m']]) {
    const tx = x(sec);
    svg.append(ns('line', { x1: tx, x2: tx, y1: y + 4, y2: y + 8,
                            stroke: T.bone2, 'stroke-width': 0.8, opacity: 0.6 }));
    const t = ns('text', {
      x: tx, y: y + 19, fill: T.bone2, 'font-size': 8.5, 'font-family': T.mono,
      // the end stops would hang outside the viewBox on a middle anchor
      'text-anchor': tx > W - pad - 8 ? 'end' : (tx < pad + 8 ? 'start' : 'middle'),
      'letter-spacing': 0.6,
    });
    t.textContent = label;
    svg.append(t);
  }
  const share = 100 * s / MATCH_SECONDS;
  return el('div', {},
    el('div', { class: 'pf-ev-cap', style: { color: fill },
                text: `${fmt.dur(s)} · ${share.toFixed(share < 10 ? 2 : 1)}% of a 90-minute match` }),
    svg);
}

// ---------------------------------------------------------------------------
// the pillar radar. Reference ring is the cohort median of the same five
// scores — an aggregate of stage07 output, not a new measurement.

function radar(pillars, cover, medians) {
  // The box is wider than the plot so the two side labels have room to sit
  // outside the outer ring without being clipped by the viewBox.
  const W = 320, H = 212, cx = W / 2, cy = 106, R = 74;
  const keys = PILLAR_ORDER.filter((k) => k in (pillars || {}) || k in (medians || {}));
  const svg = ns('svg', { class: 'pf-radar', viewBox: `0 0 ${W} ${H}`, role: 'img',
                          'aria-label': 'pillar scores against the cohort median' });
  if (!keys.length) return svg;
  const ang = (i) => -Math.PI / 2 + (i / keys.length) * Math.PI * 2;
  const pt = (i, v) => [cx + Math.cos(ang(i)) * R * (v / 100),
                        cy + Math.sin(ang(i)) * R * (v / 100)];
  const poly = (vals) => vals.map((v, i) => pt(i, v).map((c) => c.toFixed(1)).join(',')).join(' ');

  for (const ring of [25, 50, 75, 100]) {
    svg.append(ns('polygon', {
      points: poly(keys.map(() => ring)), fill: 'none', stroke: T.coalHair,
      'stroke-width': ring === 100 ? 1 : 0.6, opacity: ring === 100 ? 1 : 0.7,
    }));
  }
  keys.forEach((k, i) => {
    const [ex, ey] = pt(i, 100);
    svg.append(ns('line', { x1: cx, y1: cy, x2: ex, y2: ey,
                            stroke: T.coalHair, 'stroke-width': 0.6 }));
  });

  const med = keys.map((k) => num(medians?.[k]));
  if (med.every((v) => v != null)) {
    svg.append(ns('polygon', {
      points: poly(med), fill: 'none', stroke: T.bone2, 'stroke-width': 1,
      'stroke-dasharray': '3 3', opacity: 0.85,
    }));
  }

  const vals = keys.map((k) => num(pillars?.[k]));
  if (vals.some((v) => v != null)) {
    const filled = vals.map((v) => (v == null ? 0 : v));
    svg.append(ns('polygon', {
      points: poly(filled), fill: T.amber, 'fill-opacity': 0.2,
      stroke: T.amber, 'stroke-width': 1.6, 'stroke-linejoin': 'round',
    }));
    keys.forEach((k, i) => {
      const c = num(cover?.[k]);
      const [px, py] = pt(i, filled[i]);
      // A vertex with no metric behind it is drawn hollow: the pillar defaults
      // to 50 in stage07 and that must not look like a measurement.
      svg.append(ns('circle', {
        cx: px, cy: py, r: 2.6,
        fill: c === 0 ? T.coal2 : T.amber, stroke: T.amber, 'stroke-width': 1,
      }));
    });
  }

  keys.forEach((k, i) => {
    const a = ang(i);
    const lx = cx + Math.cos(a) * (R + 20), ly = cy + Math.sin(a) * (R + 20);
    const anchor = Math.abs(Math.cos(a)) < 0.3 ? 'middle' : (Math.cos(a) > 0 ? 'start' : 'end');
    const c = num(cover?.[k]);
    const label = ns('text', { x: lx, y: ly, fill: T.bone2, 'font-size': 8.5,
                               'font-family': T.mono, 'text-anchor': anchor,
                               'letter-spacing': 1 });
    label.textContent = k.toUpperCase();
    const v = num(pillars?.[k]);
    const value = ns('text', { x: lx, y: ly + 12, 'font-size': 12,
                               fill: c === 0 ? T.bone2 : T.bone,
                               'font-family': T.mono, 'text-anchor': anchor });
    value.textContent = v == null ? '—' : v.toFixed(0);
    const tip = ns('title');
    tip.textContent = c == null ? k
      : `${k}: ${Math.round(c * 100)}% of the pillar's metric weight had a value`
        + (c === 0 ? ' — this score is the 50 default, not a measurement' : '');
    label.append(tip);
    svg.append(label, value);
  });

  return svg;
}

// ---------------------------------------------------------------------------

export function init({ data, mount, bus, fmt }) {
  if (!mount) return;
  clear(mount);
  mount.append(el('style', { text: CSS }));

  const players = data?.players?.players || [];
  if (!data?.ready || !players.length) {
    mount.append(emptyNotice('The player book'));
    mount.append(cataloguePreview(data));
    return;
  }

  // ---- cohort reference used by the radar ring ----
  const pillarMedians = {};
  for (const k of PILLAR_ORDER) {
    const m = median(players.map((p) => num(p.pillars?.[k])));
    if (m != null) pillarMedians[k] = m;
  }
  const cohortN = players.filter((p) => p.pillars && Object.keys(p.pillars).length).length;

  // ---- layout ----
  const rail = el('aside', { class: 'pf-rail' });
  const detail = el('div');
  mount.append(el('div', { class: 'split split--sidebar' }, rail, detail));

  // ---- rail state ----
  const state = {
    q: '',
    pos: 'ALL',
    sort: 'ppi',
  };
  let curId = null;

  const listBox = el('div', { class: 'pf-list' });
  const countLabel = el('span', { text: '' });

  const search = el('input', {
    type: 'text', placeholder: 'search label, id, number…',
    oninput: (e) => { state.q = lc(e.target.value).trim(); renderList(); },
  });

  const present = POSITION_ORDER.filter((p) => players.some((x) => x.position === p));
  const posChips = chipRow(
    [{ value: 'ALL', label: `All ${players.length}` },
     ...present.map((p) => ({ value: p, label: p,
                              title: `${players.filter((x) => x.position === p).length} players` }))],
    { active: 'ALL', onPick: (v) => { state.pos = v; renderList(); } });

  const sortChips = chipRow(
    [{ value: 'ppi', label: 'PPI', title: 'composite performance index, stage07' },
     { value: 'confidence', label: 'Conf', title: 'observation depth, 0–1' },
     { value: 'seconds', label: 'Seconds', title: 'total footage this record rests on' }],
    { active: 'ppi', onPick: (v) => { state.sort = v; renderList(); } });

  rail.append(panel('Roster', countLabel,
    [el('div', { class: 'pf-search' }, search),
     el('div', { class: 'hairline', style: { margin: '12px 0' } }),
     posChips,
     el('div', { style: { height: '8px' } }),
     sortChips]));
  rail.append(el('div', { class: 'panel' }, listBox));

  const ident = data.players.identity || {};
  rail.append(el('p', { class: 'note' },
    `${players.length} people recovered from ${ident.n_tracks ?? '—'} tracks by `
    + `${ident.method || 'cross-video clustering'}. `,
    data.players.confidence_model
      ? `Confidence = ${data.players.confidence_model}.`
      : ''));

  function visible() {
    const rows = players.filter((p) => {
      if (state.pos !== 'ALL' && p.position !== state.pos) return false;
      if (!state.q) return true;
      return lc(p.label).includes(state.q) || lc(p.id).includes(state.q)
        || lc(p.club).includes(state.q) || lc(p.jersey).includes(state.q)
        || lc(p.position).includes(state.q);
    });
    const key = state.sort;
    return rows.sort((a, b) => {
      const va = num(a[key]), vb = num(b[key]);
      if (va == null && vb == null) return String(a.id).localeCompare(String(b.id));
      if (va == null) return 1;          // nulls last, never sorted to the top
      if (vb == null) return -1;
      return vb - va;
    });
  }

  function renderList() {
    const rows = visible();
    countLabel.textContent = `${rows.length}/${players.length}`;
    clear(listBox);
    if (!rows.length) {
      listBox.append(el('p', { class: 'note', style: { padding: '14px 12px' },
                              text: 'No player matches that filter.' }));
      return;
    }
    for (const p of rows) {
      const conf = num(p.confidence) ?? 0;
      const row = el('button', {
        class: `pf-row${p.id === curId ? ' on' : ''}`, type: 'button',
        title: `${p.id} · ${fmt.dur(p.seconds)} observed · confidence ${conf.toFixed(2)} (${confidenceWord(num(p.confidence))})`,
        onclick: () => select(p.id),
      },
        kitSwatch(p.kit),
        el('span', { class: 'col' },
          el('span', { class: 'nm', text: p.label || p.id }),
          el('span', { class: 'sub',
                       text: `${p.position || '—'} · ${fmt.dur(p.seconds)} · ${p.observations?.length || 0} obs` }),
          el('span', { class: 'conf' },
            el('i', { style: { position: 'absolute', top: 0, bottom: 0, left: 0,
                               width: `${Math.round(conf * 100)}%` } }))),
        el('span', { class: 'ppi', text: p.ppi == null ? '—' : fmt.idx(p.ppi) }));
      row.dataset.id = p.id;
      listBox.append(row);
    }
    // Keep the selection visible without scrollIntoView, which would also move
    // the page — this scene can be selected from Leaderboard while off screen.
    const on = listBox.querySelector('.pf-row.on');
    if (on) {
      const top = on.offsetTop, bottom = top + on.offsetHeight;
      if (top < listBox.scrollTop) listBox.scrollTop = top;
      else if (bottom > listBox.scrollTop + listBox.clientHeight)
        listBox.scrollTop = bottom - listBox.clientHeight;
    }
  }

  // ---- selection, both directions, no loop -------------------------------
  // Our own emit re-enters the bus handler; the id-equality guard below stops
  // it there, so Leaderboard and Profiles can drive each other freely.
  function select(id, { emit = true } = {}) {
    const p = data.playerById.get(id);
    if (!p || p.id === curId) return;
    curId = p.id;
    renderList();
    renderDetail(p);
    if (emit) bus.emit('player', p.id);
  }
  bus.on('player', (id) => { if (id && id !== curId) select(id, { emit: false }); });

  // ---- the detail page ---------------------------------------------------
  function renderDetail(p) {
    clear(detail);
    detail.append(identityPanel(p));
    detail.append(el('div', { style: { height: '18px' } }));
    detail.append(el('div', { class: 'split split--rail' },
      el('div', {}, metricsColumn(p)),
      el('div', {},
        panel('Pillars', p.ppi == null ? 'PPI —' : `PPI ${fmt.idx(p.ppi)}`,
          [radar(p.pillars, p.pillar_cover, pillarMedians),
           el('div', { class: 'pf-legend' },
             el('span', { style: { color: T.amber }, text: '— this player' }),
             el('span', { text: '--- cohort median' })),
           el('p', { class: 'note', style: { marginTop: '10px' } },
             'Pillar scores are the weighted mean z of their metrics, mapped through '
             + 'the normal CDF, so 50 is the cohort centre. A hollow vertex means no '
             + 'metric in that pillar had a value and the 50 is a default, not a '
             + 'reading. The dashed ring is the median of the same five scores across '
             + `the ${cohortN} profiled ${cohortN === 1 ? 'player' : 'players'}.`)]),
        el('div', { style: { height: '18px' } }),
        seriesPanel(p),
        el('div', { style: { height: '18px' } }),
        observationsPanel(p),
        el('div', { style: { height: '18px' } }),
        simPanel(p))));
  }

  function identityPanel(p) {
    const conf = num(p.confidence);
    const vids = [...new Set((p.observations || []).map((o) => o.vid))];
    const jerseyBlock = p.jersey == null
      ? el('div', { class: 'pf-fact' },
          el('div', { class: 'k', text: 'Jersey' }),
          el('div', { class: 'v', text: '—' }),
          el('div', { class: 's', text: 'not read · no OCR engine in this build' }))
      : el('div', { class: 'pf-fact' },
          el('div', { class: 'k', text: 'Jersey' }),
          el('div', { class: 'v', text: `#${p.jersey}` }),
          el('div', { class: 's',
                      text: num(p.jersey_conf) != null
                        ? `reader confidence ${num(p.jersey_conf).toFixed(2)}`
                        : 'reader confidence not recorded' }));

    return panel(p.id, `${p.position || '—'} · ${p.role || 'player'}`,
      [el('div', { class: 'pf-id' },
        el('div', { class: 'pf-kits' }, kitSwatch(p.kit, 'primary / secondary kit')),
        el('div', {},
          el('h3', { text: p.label || p.id }),
          el('div', { class: 'meta',
                      text: `${p.club || '—'} · ${vids.length} ${vids.length === 1 ? 'video' : 'videos'}: ${vids.join(', ') || '—'}` }))),
       el('div', { class: 'pf-facts' },
         el('div', { class: 'pf-fact' },
           el('div', { class: 'k', text: 'Observed' }),
           el('div', { class: 'v', style: { color: (num(p.seconds) || 0) < 60 ? T.down2 : T.bone },
                       text: fmt.dur(p.seconds) }),
           el('div', { class: 's', text: `${(p.observations || []).length} track fragments` })),
         el('div', { class: 'pf-fact' },
           el('div', { class: 'k', text: 'Confidence' }),
           el('div', { class: 'v', text: conf == null ? '—' : conf.toFixed(2) }),
           el('div', { class: 's', text: confidenceWord(conf) })),
         jerseyBlock,
         el('div', { class: 'pf-fact' },
           el('div', { class: 'k', text: 'Metrics with a value' }),
           el('div', { class: 'v',
                       text: `${Object.keys(p.metrics || {}).length}/${data.metricByKey.size || 0}` }),
           el('div', { class: 's', text: 'the rest are printed, not dropped' }))),
       el('div', { class: 'hairline' }),
       el('div', { class: 'pf-fact' },
         el('div', { class: 'k', text: 'Evidence behind this record' }),
         evidenceScale(num(p.seconds) || 0, fmt)),
       el('p', { class: 'note', style: { marginTop: '10px' } },
         `Every number on this page rests on ${fmt.dur(p.seconds)} of footage `
         + `across ${vids.length} ${vids.length === 1 ? 'video' : 'videos'}. `
         + 'The scale above is logarithmic and ends at a full match, because a '
         + 'linear one makes thirty seconds and thirty minutes look alike. '
         + 'Confidence is a function of that duration and of how many separate '
         + 'videos the person was seen in — it is not a measure of whether the '
         + 'metrics are right.')],
      { style: { position: 'relative' } });
  }

  // ---- metric families ----
  function metricsColumn(p) {
    const wrap = el('div', {});
    if (!data.metricsByFamily.size) {
      wrap.append(panel('Metrics', null,
        el('p', { class: 'note', text: 'The metric catalogue is not loaded, so metric labels, units and definitions are unavailable. Run pipeline/schema.py to write web/public/data/catalogue.json.' })));
      return wrap;
    }
    for (const [family, metrics] of data.metricsByFamily) {
      const have = metrics.filter((m) => num(data.metricValue(p, m.key)) != null).length;
      const body = [];
      for (const m of metrics) {
        const v = num(data.metricValue(p, m.key));
        const rec = p.metrics?.[m.key];
        // Use the record's own provenance when it has one; the catalogue's
        // otherwise. They agree today, and this keeps the chip honest if the
        // pipeline ever downgrades a value in place.
        const mm = { ...m, src: data.metricSrc(p, m.key) };
        if (v == null) {
          const row = metricRow(mm, null, null, 'not measurable from this footage');
          row.classList.add('pf-missing');
          row.title = `${m.definition}\n\nNo value: ${missingReason(family)}`;
          body.push(row);
          continue;
        }
        const row = metricRow(mm, v, num(rec?.pct), fmt.metric(v, m));
        if (m.direction === 0) row.classList.add('pf-desc');
        row.title = `${m.definition}${m.cite ? `  (${m.cite})` : ''}`
          + `\n\nn=${rec?.n ?? '—'} samples`
          + (num(rec?.sd) ? `, sd ${rec.sd} across videos` : '')
          + (num(rec?.z) != null ? `, z ${rec.z}` : '')
          + (m.direction === 0
            ? '\nDescriptor: neither direction is better, so the bar is a rank, not a grade.'
            : '')
          + (m.p90 ? '\nNormalised per 90 minutes of observation.' : '');
        body.push(row);
      }
      if (family === 'ball') body.push(ballNote());
      wrap.append(el('div', { class: 'pf-fam' },
        panel(family, `${have}/${metrics.length} measured`, body)));
    }
    return wrap;
  }

  function missingReason(family) {
    return family === 'ball'
      ? 'the ball channel was not written for this footage — see the note under this family.'
      : 'this quantity was not computable from the tracks and poses behind this player.';
  }

  function ballNote() {
    return el('p', { class: 'note', style: { marginTop: '12px' } },
      'Ball metrics are the ones most often missing, and the reason is measured, '
      + 'not suspected. A football in this framing is about 12 px, white, and '
      + 'usually at the feet of a white-kitted player: the COCO ',
      el('span', { class: 'mono', text: 'sports ball' }),
      ' head found it in 5 frames of 40 at score ≥ 0.05 and none above it, and a '
      + 'purpose-built detector landed within 25 px of the real ball 0% of the '
      + 'time while covering 23–98% of frames with the wrong object. Where the '
      + 'footage carries annotations the ball channel uses them and records '
      + 'source "truth"; where it does not and the estimator fails its quality '
      + 'bar, no ball channel is written and every ball-derived metric is emitted '
      + 'as null. A missing number is a fact; a wrong one is a liability. ',
      el('a', { class: 'pf-note-link', href: '#method',
                text: 'Method · docs/RESULTS.md, "The ball"' }), '.');
  }

  // ---- series ----
  function seriesPanel(p) {
    const s = p.series || {};
    const speed = Array.isArray(s.speed) ? s.speed : [];
    const kl = Array.isArray(s.knee_l) ? s.knee_l : [];
    const kr = Array.isArray(s.knee_r) ? s.knee_r : [];
    const tArr = Array.isArray(s.t) ? s.t.filter((v) => num(v) != null) : [];
    const body = [];

    const speedVals = speed.filter((v) => num(v) != null);
    if (speedVals.length >= 2) {
      const peak = Math.max(...speedVals);
      body.push(el('div', { class: 'pf-sk' },
        el('span', { text: 'Speed · m/s' }),
        el('span', { text: `peak ${peak.toFixed(2)} · sprint gate ${SPRINT_MS.toFixed(1)}` })));
      body.push(el('div', { class: 'pf-spark' },
        sparkline(speed, {
          width: 320, height: 46, min: 0, max: Math.max(peak, SPRINT_MS) * 1.06,
          stroke: T.amber, fill: T.amber, fillOpacity: 0.14,
          baseline: SPRINT_MS, baselineStroke: T.down2,
        })));
    }

    const kneeVals = [...kl, ...kr].filter((v) => num(v) != null);
    if (kneeVals.length >= 2) {
      const lo = Math.min(...kneeVals), hi = Math.max(...kneeVals);
      body.push(el('div', { class: 'pf-sk' },
        el('span', { text: 'Knee angle · degrees' }),
        el('span', { text: `${lo.toFixed(0)}–${hi.toFixed(0)}° · left, then right` })));
      for (const [arr, colour] of [[kl, T.amber2], [kr, T.bone2]]) {
        if (arr.filter((v) => num(v) != null).length < 2) continue;
        body.push(el('div', { class: 'pf-spark' },
          sparkline(arr, { width: 320, height: 46, min: lo, max: hi, stroke: colour })));
      }
    }

    if (!body.length) {
      body.push(el('p', { class: 'note',
        text: 'No decimated series was emitted for this player. Series come from '
          + 'the single longest track, and a track too short or too sparsely posed '
          + 'to decimate produces none.' }));
    } else {
      const from = p.series_from;
      body.push(el('p', { class: 'note', style: { marginTop: '12px' } },
        `Block-mean decimation to ~200 samples, from the longest single track`
        + (from ? ` (${from.vid} · track ${from.track})` : '')
        + (tArr.length ? `, spanning ${tArr[0].toFixed(1)}–${tArr[tArr.length - 1].toFixed(1)} s of that clip` : '')
        + '. These are one observation, not the pooled record above; gaps are '
        + 'frames where the quantity was not computable and are drawn as breaks. '
        + `The dashed line on the speed trace is the ${SPRINT_MS.toFixed(1)} m/s `
        + 'sprint threshold the sprint count is defined against.'));
    }
    return panel('Series', null, body);
  }

  // ---- observations ----
  function observationsPanel(p) {
    const obs = [...(p.observations || [])].sort((a, b) => (b.seconds || 0) - (a.seconds || 0));
    if (!obs.length) {
      return panel('Observations', null,
        el('p', { class: 'note', text: 'No observations recorded.' }));
    }
    const total = obs.reduce((a, o) => a + (num(o.seconds) || 0), 0) || 1;
    const rows = obs.map((o) => {
      const v = data.videoById.get(o.vid);
      const share = (num(o.seconds) || 0) / total;
      return el('div', { class: 'mrow' },
        el('span', { class: 'lbl' },
          el('span', { class: 'mono', style: { fontSize: '12px' }, text: o.vid }),
          ' ',
          el('span', { class: 'mono', style: { fontSize: '10px', opacity: 0.6 },
                       text: `track ${o.track}` }),
          o.truth_track != null || o.truth_player != null
            ? [' ', el('span', { class: 'prov prov--measured', text: 'annotated',
                                 title: 'this fragment matched an annotated object; stage09 scores the clustering off it' })]
            : null),
        el('span', { class: 'val', text: fmt.dur(o.seconds) }),
        el('span', { class: 'mono', style: { fontSize: '10px', opacity: 0.6 },
                     text: v?.source?.duration ? `of ${fmt.dur(v.source.duration)}` : '' }),
        el('div', { class: 'bar', title: `${Math.round(share * 100)}% of this record` },
          el('i', { style: { width: `${Math.round(share * 100)}%` } })));
    });
    return panel('Observations', fmt.dur(p.seconds),
      [...rows,
       el('p', { class: 'note', style: { marginTop: '12px' } },
         'One line per track fragment the identity stage assigned to this person. '
         + 'The tracker splits a track rather than carry an implausible jump, so '
         + 'several short fragments in one video is the expected shape, not a fault.')]);
  }

  // ---- simulator parameters ----
  function simPanel(p) {
    const sim = p.sim || {};
    const defaulted = new Set(p.sim_defaulted || []);
    const spec = data.simParams || {};
    const names = Object.keys(spec).length ? Object.keys(spec) : Object.keys(sim);
    if (!names.length) {
      return panel('Simulator parameters', null,
        el('p', { class: 'note', text: 'No simulator parameters were derived for this player.' }));
    }
    const rows = names.map((name) => {
      const sp = spec[name] || {};
      const src = data.metricByKey.get(sp.from);
      const isDefault = defaulted.has(name);
      const v = num(sim[name]);
      return el('div', { class: 'pf-sim' },
        el('span', { class: 'k' }, name, ' ',
          prov(isDefault ? 'modelled' : (sp.src || src?.src || 'derived'))),
        el('span', { class: 'v', text: v == null ? '—' : v.toFixed(2) }),
        el('span', { class: 's',
          text: `${sp.unit || ''}${sp.unit ? ' · ' : ''}from ${src?.label || sp.from || '—'}`
            + (isDefault ? ' — absent, filled from the cohort median' : '') }));
    });
    return panel('Simulator parameters',
      defaulted.size ? `${defaulted.size} defaulted` : 'all from this player',
      [...rows,
       el('p', { class: 'note', style: { marginTop: '12px' } },
         'These are what the piece on the pitch in the Simulator actually uses. '
         + 'A parameter the simulator cannot step from a null is filled with the '
         + 'cohort median and re-tagged modelled here, so a player who was never '
         + 'seen passing does not silently inherit a measured pass accuracy.')]);
  }

  // ---- first paint: the highest-PPI player ----
  renderList();
  const first = [...players].sort((a, b) => (num(b.ppi) ?? -Infinity) - (num(a.ppi) ?? -Infinity))[0];
  if (first) select(first.id);
}

// The empty state still has something true to say: the vocabulary a profile
// will be filled with, and where each number will come from.
function cataloguePreview(data) {
  const wrap = el('div', { style: { marginTop: '18px' } });
  if (!data?.metricsByFamily?.size) return wrap;
  const rows = [];
  for (const [family, metrics] of data.metricsByFamily) {
    const bySrc = { measured: 0, derived: 0, modelled: 0 };
    for (const m of metrics) bySrc[m.src] = (bySrc[m.src] || 0) + 1;
    rows.push(el('div', { class: 'mrow' },
      el('span', { class: 'lbl' }, family, ' ',
        ...Object.entries(bySrc).filter(([, n]) => n > 0)
          .flatMap(([s, n]) => [prov(s), el('span', { class: 'mono',
                                                      style: { fontSize: '10px', opacity: 0.6 },
                                                      text: `×${n} ` })])),
      el('span', { class: 'val', text: String(metrics.length) }),
      el('span', { class: 'mono', style: { fontSize: '10px', opacity: 0.6 }, text: 'metrics' })));
  }
  wrap.append(panel('What a profile will contain', `${data.metricByKey.size} metrics`,
    [...rows,
     el('p', { class: 'note', style: { marginTop: '12px' },
               text: 'The catalogue is loaded, so the vocabulary is known before any '
                 + 'footage is. Each metric arrives with the provenance tag above and a '
                 + 'percentile against whatever cohort the run produces.' })]));
  return wrap;
}
