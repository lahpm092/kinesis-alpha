// METHOD — 06 · the accounting.
//
// The full vocabulary of the product, in one place: every metric with its
// provenance, unit, formula and citation; how those metrics are combined into
// pillars and a composite; which of them drive a piece in the simulator; and
// every assumption the valuation model makes, with its default.
//
// Then the part that matters most to anyone underwriting this: a plainly
// written statement of what a single broadcast camera cannot tell you. It is
// written as risk factors, not as caveats — each one names the measurement
// that establishes it, and the numbers come from the pipeline's own validation
// (docs/RESULTS.md), not from a marketing estimate of our own accuracy.
//
// Nothing on this page is computed. The catalogue is stage schema.py's, served
// at /data/catalogue.json; the assumptions are stage08's, served inside
// valuation.json; the failure rates are stage09's.

import { el, panel, table, prov, clear } from '../core/ui.js';
import { emptyNotice } from '../core/data.js';

// ---------------------------------------------------------------------------
// stage08's documented defaults.
//
// The live figures in valuation.json always win. These are the values declared
// in pipeline/stage08_valuation.py and are shown when the asset model has not
// been run, so that the assumption set is legible before there is a book to
// apply it to. Each row states what the number does, because an assumption
// nobody can argue with is an assumption nobody has checked.

const ASSUMPTIONS = [
  { key: 'anchor_eur', label: 'Market anchor', unit: '€', d: 2500000,
    what: 'Value of a cohort-median (PPI 50) outfielder. Scales the entire book '
        + 'and belongs to whoever knows the league the footage came from.' },
  { key: 'beta', label: 'Value elasticity', unit: 'per PPI point', d: 0.045,
    what: 'value = anchor · e^(β·(PPI−50)) · position · age · reliability. '
        + 'At β = 0.045 a ten-point PPI advantage is worth about 57% more.' },
  { key: 'wacc', label: 'Discount rate', unit: '', d: 0.11,
    what: 'Applied to development spend and to the terminal sale in the NPV.' },
  { key: 'horizon_years', label: 'Holding period', unit: 'years', d: 3,
    what: 'How long the position is held before resale. Also sets how much of '
        + 'the development uplift has time to land.' },
  { key: 'dev_cost_eur', label: 'Development spend', unit: '€/player/year', d: 180000,
    what: 'The programme being underwritten. Enters the NPV as a cash outflow '
        + 'each year of the horizon.' },
  { key: 'intensity', label: 'Programme intensity', unit: '0.5 – 1.5', d: 1.0,
    what: 'Scales both the spend and the uplift. Not a free lunch.' },
  { key: 'age_default', label: 'Assumed age', unit: 'years', d: 23,
    what: 'The single largest driver of a transfer price, and the one thing no '
        + 'camera can see. Assumed for every player, always.' },
  { key: 'max_uplift', label: 'Maximum uplift', unit: 'PPI points', d: 12,
    what: 'The ceiling a full programme can add, before saturation.' },
  { key: 'uplift_tau', label: 'Uplift time constant', unit: 'years', d: 2.2,
    what: 'Uplift saturates as 1 − e^(−H/τ): most of it arrives early.' },
  { key: 'peak_age', label: 'Peak age', unit: 'years', d: 27,
    what: 'Centre of the value hump.' },
  { key: 'age_width', label: 'Age curve width', unit: 'years', d: 6.5,
    what: 'How fast value falls away from the peak, as a Gaussian half-width.' },
  { key: 'youth_premium', label: 'Youth premium', unit: 'per year below peak', d: 0.035,
    what: 'Markets pay for remaining peak years, so the curve is asymmetric: a '
        + '21-year-old at a given PPI is worth more than a 31-year-old at the same PPI.' },
];

const POSITION_MULT = { FW: 1.35, MF: 1.10, DF: 0.90, GK: 0.75 };

// The measured record behind the risk factors. Transcribed from docs/RESULTS.md
// so that every claim below names a number somebody can go and re-derive.
const R = {
  calibPerFrame: '0.14–0.16 m held out, p90 0.24–0.42 m',
  calibLines: '23.2, 19.0 and 17.7 m held out, against a reported internal RMS of 0.13 m',
  detectRecall: '0.82–0.90 at a 45 px match radius',
  fragmentation: 'a median of 8 to 16 of our tracks per annotated player',
  switches: '18 identity switches split on a 30 s clip',
  speedsAfter: 'per-track 99th percentile speeds of median 5.51, p90 8.64, max 9.66 m/s',
  speedsBefore: 'every bad track reporting exactly 11.00 m/s — the clamp, not a measurement',
  unknownRows: '0.5% of rows',
  poseConf: 'mean keypoint confidence 0.67 over 6033 pose rows',
  poseByHeight: '0.65 at 60–90 px box height rising to 0.76 above 200 px',
  jointCoverage: '89–95% of rows',
  ballCoco: '0 of 40 frames within 40 px above score 0.05',
  ballDetector: '0% within 25 px, while covering 23–98% of frames of the wrong object',
  jersey: '6–12% of annotated numbers',
  ocr: 'tesseract, pytesseract, easyocr and paddleocr are all absent',
  team: '0.58 to 1.00 across the three sample clips',
  separability: '10.2 : 1 between kits against the within-kit spread',
  identity: 'homogeneity 0.673 and completeness 1.00 over 55 scored observations',
  segCost: '18 s/frame for SAM 3 against 262 ms/frame for the detector tier',
  passDenominator: 'a median denominator of one',
};

const CSS = `
.mt { display: grid; gap: clamp(16px, 2vw, 26px); }
/* The wrapper is its own scroll container, so the design system's sticky header
   offset of 64px (which clears the fixed topbar during page scroll) would push
   the header down over the first rows. Inside a wrapper the offset is 0. */
.mt-scroll { overflow-x: auto; }
.mt-scroll .tbl th { top: 0; }
.mt .tbl td.mt-def { white-space: normal; text-align: left; min-width: 26em;
  color: var(--ink-2); line-height: 1.5; }
.mt .tbl td.mt-lbl { white-space: normal; }
.mt-fam { display: grid; gap: 0; }
.mt-famhead { display: flex; align-items: baseline; justify-content: space-between;
  gap: 16px; flex-wrap: wrap; padding: 18px 0 8px; border-top: 1px solid var(--hair); }
.mt-fam > .mt-famhead:first-child { border-top: none; padding-top: 0; }
.mt-famhead .who { font-family: var(--mono); font-size: 11px; letter-spacing: .2em;
  text-transform: uppercase; color: var(--sienna); }
.mt-famhead .what { font-family: var(--mono); font-size: 10px; color: var(--ink-3); }
.mt-pillars { display: grid; gap: 1px; background: var(--hair);
  border: 1px solid var(--hair); grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); }
.mt-pillar { background: var(--paper-2); padding: 16px 18px; }
.mt-pillar h4 { font-family: var(--mono); font-size: 10px; letter-spacing: .2em;
  text-transform: uppercase; color: var(--ink-3); font-weight: 400; }
.mt-pillar .wt { font-family: var(--mono); font-size: 24px; margin: 4px 0 12px;
  font-variant-numeric: tabular-nums; }
.mt-wrow { display: grid; grid-template-columns: 1fr auto; gap: 10px;
  align-items: baseline; font-size: 13px; padding: 3px 0; }
.mt-wrow .w { font-family: var(--mono); font-size: 11px; color: var(--ink-3); }
.mt-wrow .track { grid-column: 1 / -1; height: 2px; background: var(--hair); }
.mt-wrow .track i { display: block; height: 2px; background: var(--gold); }
.mt-risk { display: grid; gap: 0; counter-reset: risk; }
.mt-risk section { display: grid; grid-template-columns: 34px 1fr; gap: 16px;
  padding: 20px 0; border-top: 1px solid var(--hair); }
.mt-risk section:first-child { border-top: none; padding-top: 4px; }
.mt-risk .n { font-family: var(--mono); font-size: 11px; letter-spacing: .14em;
  color: var(--sienna); padding-top: 5px; }
.mt-risk h4 { font-family: var(--serif); font-size: 19px; font-weight: 400;
  margin-bottom: 7px; }
.mt-risk p { font-size: 15px; line-height: 1.6; color: var(--ink-2); max-width: 44em; }
.mt-risk p + p { margin-top: 9px; }
.mt-risk .cite { font-family: var(--mono); font-size: 10.5px; color: var(--ink-3);
  margin-top: 8px; letter-spacing: .02em; }
.mt-key { display: flex; gap: 22px; flex-wrap: wrap; align-items: baseline; }
.mt-key span { font-family: var(--mono); font-size: 10.5px; color: var(--ink-3); }
`;

const DIR = { 1: '↑ higher is better', '-1': '↓ lower is better', 0: '· descriptor' };
const FAMILY_NOTE = {
  kinematic: 'from the pitch-space track — needs calibration to be worth anything',
  spatial: 'from every track in the frame at once — needs all of them, not one',
  ball: 'needs a ball channel; null wherever the ball could not be found',
  biomechanical: 'from the RTMPose skeleton — needs a large enough box',
  perception: 'from head geometry and path curvature — the softest family here',
};

// ---------------------------------------------------------------------------
// 1 · the catalogue

function catalogueTable(metrics) {
  const cols = [
    { key: 'label', label: 'Metric', get: (m) => m.label, cls: () => 'mt-lbl' },
    { key: 'src', label: 'Provenance', get: (m) => m.src, fmt: (v) => prov(v) },
    { key: 'unit', label: 'Unit', get: (m) => m.unit || '—' },
    { key: 'p90', label: 'Per 90', get: (m) => (m.p90 ? 1 : 0),
      fmt: (v) => (v ? 'yes' : '—'), cls: (v) => (v ? '' : 'muted') },
    // min_n is the mechanism that stops a one-pass player being published as a
    // 100% passer, so it belongs in the catalogue next to the formula.
    { key: 'min_n', label: 'Min n',
      help: 'Below this sample count the value is withheld as null rather than published.',
      get: (m) => m.min_n ?? null, fmt: (v) => (v == null ? '—' : String(v)),
      cls: (v) => (v > 1 ? '' : 'muted') },
    { key: 'direction', label: 'Direction', get: (m) => m.direction,
      fmt: (v) => DIR[v] ?? '·' },
    { key: 'definition', label: 'Formula', get: (m) => m.definition,
      cls: () => 'mt-def' },
    { key: 'cite', label: 'Source', get: (m) => m.cite || null,
      fmt: (v) => v || 'this pipeline', cls: (v) => (v ? '' : 'muted') },
    { key: 'k', label: 'Key', get: (m) => m.key, cls: () => 'muted' },
  ];
  return el('div', { class: 'mt-scroll' },
    table(cols, metrics, { sortKey: 'label', sortDir: -1, rowId: (m) => m.key }));
}

function catalogueSection(data) {
  const cat = data.catalogue;
  if (!cat || !cat.metrics || !cat.metrics.length)
    return emptyNotice('The metric catalogue');

  const fam = el('div', { class: 'mt-fam' });
  for (const [family, metrics] of data.metricsByFamily) {
    const counts = metrics.reduce((a, m) => { a[m.src] = (a[m.src] || 0) + 1; return a; }, {});
    fam.append(el('div', { class: 'mt-famhead' },
      el('span', { class: 'who', text: family }),
      el('span', { class: 'what',
        text: `${metrics.length} metrics · ${Object.entries(counts)
          .map(([k, v]) => `${v} ${k}`).join(' · ')} — ${FAMILY_NOTE[family] || ''}` })));
    fam.append(catalogueTable(metrics));
  }
  return fam;
}

// ---------------------------------------------------------------------------
// 2 · how the metrics are combined

function pillarSection(data, fmt) {
  const pillars = data.pillars || {};
  const weights = data.pillarWeights || {};
  const names = Object.keys(pillars);
  if (!names.length) return null;

  const grid = el('div', { class: 'mt-pillars' });
  for (const name of names) {
    const members = Object.entries(pillars[name]).sort((a, b) => b[1] - a[1]);
    const maxW = Math.max(...members.map(([, w]) => w));
    const card = el('div', { class: 'mt-pillar' },
      el('h4', { text: name }),
      el('div', { class: 'wt' }, fmt.pct(weights[name] ?? 0, 0),
        el('span', { class: 'u', style: { fontSize: '11px', color: 'var(--ink-3)' },
                     text: ' of PPI' })));
    for (const [key, w] of members) {
      const m = data.metricByKey.get(key);
      const row = el('div', { class: 'mt-wrow' },
        el('span', {}, m ? m.label : key, ' ', m ? prov(m.src) : null),
        el('span', { class: 'w', text: w.toFixed(2) }),
        el('span', { class: 'track' }, el('i', { style: { width: `${(w / maxW) * 100}%` } })));
      row.title = m ? m.definition : key;
      card.append(row);
    }
    grid.append(card);
  }
  return grid;
}

function simParamTable(data) {
  const params = data.simParams || {};
  const rows = Object.entries(params).map(([k, v]) => ({ key: k, ...v }));
  if (!rows.length) return null;
  const cols = [
    { key: 'key', label: 'Simulator parameter', get: (r) => r.key },
    { key: 'from', label: 'Read from', get: (r) => r.from,
      fmt: (v) => (data.metricByKey.get(v)?.label ?? v) },
    { key: 'unit', label: 'Unit', get: (r) => r.unit },
    { key: 'src', label: 'Provenance', get: (r) => r.src, fmt: (v) => prov(v) },
    { key: 'effect', label: 'What it changes on the pitch',
      get: (r) => SIM_EFFECT[r.key] || '', cls: () => 'mt-def' },
  ];
  return el('div', { class: 'mt-scroll' },
    table(cols, rows, { sortKey: 'key', sortDir: -1, rowId: (r) => r.key }));
}

// Stated once, here, so the simulator scene and this page cannot drift apart in
// their account of what a measured ceiling actually does.
const SIM_EFFECT = {
  v_max: 'Caps the piece\'s speed, scaled down by stamina and endurance over the match.',
  a_max: 'Acceleration ceiling; multiplied by current stamina.',
  d_max: 'Braking ceiling. The metric that separates change-of-direction from straight-line pace.',
  endurance: 'Fraction of top speed still available at 90 minutes.',
  pass_acc: 'Completion probability at nominal range, before distance and lane pressure.',
  pass_range: 'Sets the distance scale of the pass-success falloff.',
  control: 'First-touch retention under pressure; decides contested balls with press_resist.',
  vision: 'How many candidate receivers are evaluated before the ball is played.',
  agility: 'Maximum turn rate.',
  press_resist: 'Resistance to being dispossessed.',
};

// ---------------------------------------------------------------------------
// The four technique parameters. They are not in SIM_PARAMS because none of
// them is read from a single metric — stage07 builds each by partial pooling
// toward the population of ball flights stage06b fitted, and publishes the
// weight of the player's own evidence beside the value.

const TECHNIQUE_EFFECT = {
  aim_sigma: 'The angular scatter of a release. Every pass and every shot is '
           + 'the solved direction plus one draw from this. It is what the two '
           + 'rings around the striker in the Simulator are.',
  loft_share: 'How readily this player takes the ball off the ground. Geometry '
            + 'proposes the three techniques; this leans between them.',
  curve: 'Lateral acceleration from sidespin — how far they can bend a ball '
       + 'round somebody standing in the lane.',
  receive: 'Probability of controlling an arriving ball, before the simulator '
         + 'degrades it for arrival speed, arrival height and pressure.',
};

function techniqueSection(data, fmt) {
  const spec = data.catalogue && data.catalogue.sim_technique;
  const pop = data.players && data.players.ballistics;
  if (!spec) return null;

  const rows = Object.entries(spec).map(([k, v]) => ({ key: k, ...v }));
  const cols = [
    { key: 'key', label: 'Parameter', get: (r) => r.key },
    { key: 'unit', label: 'Unit', get: (r) => r.unit },
    { key: 'src', label: 'Provenance', get: (r) => r.src, fmt: (v) => prov(v) },
    { key: 'from', label: 'Built from',
      get: (r) => (r.from || []).map((f) => data.metricByKey.get(f)?.label ?? f).join(', ') },
    { key: 'effect', label: 'What it changes on the pitch',
      get: (r) => TECHNIQUE_EFFECT[r.key] || r.definition, cls: () => 'mt-def' },
  ];

  const body = el('div', {},
    el('p', { class: 'note', style: { marginBottom: '16px' } },
      'A ball flight is a rare event. Stage 06b lifts the camera off the pitch '
      + 'plane — fitting the image of the vertical direction from the pipeline\'s '
      + 'own ankle-to-head pose pairs — and then fits every flight in three '
      + 'dimensions against the same ball model the simulator integrates. What '
      + 'comes back is a population, not a per-player measurement, and the four '
      + 'parameters below say so: each carries the weight of the player\'s own '
      + 'evidence, and on this footage that weight is zero for all of them.'),
    el('div', { class: 'mt-scroll' },
      table(cols, rows, { sortKey: 'key', sortDir: -1, rowId: (r) => r.key })));

  if (pop && pop.n) {
    const bt = pop.by_technique || {};
    const cam = (pop.cameras || [])[0] || {};
    body.append(
      el('div', { class: 'mt-scroll', style: { marginTop: '18px' } },
        table([
          { key: 'k', label: 'What the footage supports', get: (r) => r.k },
          { key: 'v', label: '', get: (r) => r.v },
        ], [
          { k: 'ball flights fitted', v: `${pop.n} across ${(pop.cameras || []).length} clips` },
          { k: 'attributable to a track', v: `${pop.attributed} of ${pop.n}` },
          { k: 'median reprojection error', v: `${(pop.reproj_rms_px || {}).median} px` },
          { k: 'by apex band', v: `${bt.ground || 0} ground · ${bt.driven || 0} driven · ${bt.lofted || 0} lofted` },
          { k: 'left the turf', v: `${((pop.aerial_share || 0) * 100).toFixed(0)}%` },
          { k: 'median launch speed', v: `${(pop.speed_ms || {}).median} m/s` },
          { k: 'median launch elevation', v: `${(pop.elevation_deg || {}).median}°` },
          { k: 'median curve', v: `${(pop.curve_ms2 || {}).median} m/s²` },
          { k: 'camera lift, held out on hip and knee', v: `±${cam.heldout_height_error_m} m of height` },
          { k: 'balls arriving at a named player', v: pop.arrival
              ? `${pop.arrival.n}, of which ${pop.arrival.controlled} controlled` : '—' },
          { k: 'release dispersion measured directly', v: pop.release_sigma_rad
              ? `${pop.release_sigma_rad.value} rad from ${pop.release_sigma_rad.n} flights` : '—' },
        ], { rowId: (r) => r.k })),
      el('p', { class: 'note', style: { marginTop: '14px' } },
        'Read the last two rows as the ceiling. Nine arrivals and two dispersion '
        + 'samples cannot calibrate anything, so the simulator takes the shape '
        + 'of the model from the physics and its scale from metrics that ARE '
        + 'measured often enough — and every profile names which route produced '
        + 'its number.'));
  }
  void fmt;
  return body;
}

// ---------------------------------------------------------------------------
// 3 · assumptions

/**
 * @param {object|null} [live]  the assumption set in force. Defaults to the
 *   loaded artifact's; Capital publishes its own on the 'assume' topic every
 *   time a control moves, and this page is the accounting, so it follows.
 */
function assumptionTable(data, fmt, live, sourceLabel = 'this book') {
  const set = live || data.valuation?.assumptions || null;
  const rows = ASSUMPTIONS.map((a) => ({
    ...a,
    v: set && set[a.key] != null ? set[a.key] : a.d,
    isLive: Boolean(set && set[a.key] != null),
  }));
  const show = (r) => {
    if (r.unit === '€') return fmt.eur(r.v, 1);
    if (r.unit === '€/player/year') return fmt.eur(r.v, 0);
    if (r.key === 'wacc') return fmt.pct(r.v, 1);
    if (r.key === 'youth_premium' || r.key === 'beta') return r.v.toFixed(3);
    if (r.key === 'intensity' || r.key === 'uplift_tau' || r.key === 'age_width')
      return r.v.toFixed(1);
    return String(r.v);
  };
  const cols = [
    { key: 'label', label: 'Assumption', get: (r) => r.label, cls: () => 'mt-lbl' },
    { key: 'src', label: 'Provenance', get: () => 'modelled', fmt: () => prov('modelled') },
    { key: 'v', label: 'Value', get: (r) => r.v, fmt: (v, r) => show(r) },
    { key: 'unit', label: 'Unit', get: (r) => r.unit || '—' },
    { key: 'from', label: 'Source', get: (r) => (r.isLive ? sourceLabel : 'stage08 default'),
      cls: (v) => (v === 'stage08 default' ? 'muted' : '') },
    { key: 'what', label: 'What it does', get: (r) => r.what, cls: () => 'mt-def' },
  ];
  return el('div', { class: 'mt-scroll' },
    table(cols, rows, { sortKey: 'label', sortDir: -1, rowId: (r) => r.key }));
}

function positionTable(data) {
  const live = data.valuation?.position_multipliers || null;
  const rows = Object.entries(live || POSITION_MULT).map(([k, v]) => ({ pos: k, mult: v }));
  const cols = [
    { key: 'pos', label: 'Position', get: (r) => r.pos },
    { key: 'src', label: 'Provenance', get: () => 'modelled', fmt: () => prov('modelled') },
    { key: 'mult', label: 'Value multiplier', get: (r) => r.mult, fmt: (v) => `×${v.toFixed(2)}` },
  ];
  return el('div', { class: 'mt-scroll' },
    table(cols, rows, { sortKey: 'mult', sortDir: -1, rowId: (r) => r.pos }));
}

// ---------------------------------------------------------------------------
// 4 · what a single camera cannot tell you

function riskFactor(n, title, paragraphs, cite) {
  return el('section', {},
    el('div', { class: 'n', text: String(n).padStart(2, '0') }),
    el('div', {},
      el('h4', { text: title }),
      paragraphs.map((p) => el('p', { text: p })),
      cite ? el('div', { class: 'cite', text: cite }) : null));
}

/** Range across every scored video — one clip's number is not the product's. */
function span(rows, get, one) {
  const vals = rows.map(get).filter((v) => v != null);
  if (!vals.length) return null;
  const lo = Math.min(...vals), hi = Math.max(...vals);
  return lo === hi ? one(lo) : `${one(lo)}–${one(hi)}`;
}

function riskSection(data, fmt) {
  const rows = ((data.validation || {}).videos || []);
  const ident = (data.validation || {}).identity || null;

  const liveJersey = span(rows, (r) => r.jersey?.read_rate, (v) => fmt.pct(v, 1))
    ? `${span(rows, (r) => r.jersey?.read_rate, (v) => fmt.pct(v, 1))} of annotated numbers`
    : R.jersey;
  const liveRecall = span(rows, (r) => r.detection?.recall, (v) => v.toFixed(2))
    ? `${span(rows, (r) => r.detection?.recall, (v) => v.toFixed(2))} at a `
      + `${rows[0].detection.match_radius_px} px match radius`
    : R.detectRecall;
  const liveCalib = span(rows, (r) => r.calibration?.held_out_median_m, (v) => v.toFixed(2))
    ? `${span(rows, (r) => r.calibration?.held_out_median_m, (v) => v.toFixed(2))} m held out, p90 `
      + `${span(rows, (r) => r.calibration?.held_out_p90_m, (v) => v.toFixed(2))} m`
    : R.calibPerFrame;
  const liveTeam = span(rows, (r) => r.team?.accuracy, (v) => v.toFixed(2)) || R.team;
  const liveFrag = span(rows, (r) => r.tracking?.our_tracks_per_player_median, (v) => v.toFixed(1))
    ? `a median of ${span(rows, (r) => r.tracking?.our_tracks_per_player_median, (v) => v.toFixed(1))} `
      + 'of our tracks per annotated player'
    : R.fragmentation;
  const liveIdent = ident
    ? `homogeneity ${ident.homogeneity} and completeness ${ident.completeness} over `
      + `${ident.observations_scored} scored observations`
    : R.identity;

  // What the book actually publishes, counted from the loaded profiles. This is
  // arithmetic over stage07's output, not a metric being computed in the browser.
  const players = data.players.players || [];
  let kept = 0, held = 0;
  const heldBy = new Map();
  for (const p of players) {
    for (const [k, m] of Object.entries(p.metrics || {})) {
      if (m.v != null) kept++;
      else if (m.below_min_n != null) {
        held++;
        heldBy.set(k, (heldBy.get(k) || 0) + 1);
      }
    }
  }
  const worst = [...heldBy.entries()].sort((a, b) => b[1] - a[1]).slice(0, 3)
    .map(([k, n]) => `${data.metricByKey.get(k)?.label ?? k} (${n})`).join(', ');

  const wrap = el('div', { class: 'mt-risk' });
  let n = 0;

  wrap.append(riskFactor(++n, 'Age is assumed, never observed.', [
    'Age is the largest single driver of a transfer price and no camera can '
    + 'see it. It enters the model as a flat assumption applied to every player '
    + 'and it moves the whole book: the value curve peaks at 27 and carries a '
    + 'premium below it, so a two-year error in the assumed age is worth more '
    + 'than most of what we actually measured.',
    'The number is a control in Capital rather than a constant, and it is '
    + 'tagged modelled everywhere it appears. Nothing in this product should be '
    + 'read as an age-adjusted valuation unless the age came from you.',
  ], 'pipeline/stage08_valuation.py · age_curve()'));

  wrap.append(riskFactor(++n, 'Spatial metrics require a calibrated pitch, and calibration usually requires annotations.', [
    'Where the footage carries annotated correspondences, the homography is '
    + `fitted per analysis frame and validates at ${liveCalib}. Every kinematic `
    + 'and spatial metric in the catalogue rests on that.',
    'Where it does not, the only available path is a fit from the pitch lines. '
    + `Measured, that path was ${R.calibLines}. A homography fitted to two lines `
    + 'and a circle is under-constrained in a way its own residuals cannot see, '
    + 'and a single homography plus a translation cannot describe a camera that '
    + 'pans and zooms across a clip. On footage without annotations or a '
    + 'surveyed camera, treat spatial output as unusable rather than '
    + 'approximate. calib.json records which path was used, and Intake prints it.',
  ], 'docs/RESULTS.md · Calibration'));

  wrap.append(riskFactor(++n, 'Speeds are good to roughly ±10%, and only where calibration is good.', [
    'Speed is a difference of two calibrated positions divided by a frame '
    + 'interval, so it inherits the calibration error at both ends and the '
    + 'detector\'s idea of where a player\'s feet are. Treat absolute speeds as '
    + '±10%; treat comparisons between players in the same clip as much better '
    + 'than that, because most of the error is common to both.',
    'The tracker no longer clamps implausible speeds. It used to, and the '
    + `result was ${R.speedsBefore}, a value that then flowed into top_speed as `
    + 'though it had been observed. Implausible rows are now marked unknown '
    + `(${R.unknownRows}) and the offending tracks are split — ${R.switches}. `
    + `After the fix, ${R.speedsAfter}.`,
  ], 'docs/RESULTS.md · Detection and tracking'));

  wrap.append(riskFactor(++n, 'Ball events are unavailable without annotations.', [
    'A football in broadcast framing is about twelve pixels, white, and usually '
    + 'at the feet of a white-kitted player. COCO sports-ball found it in '
    + `${R.ballCoco}. A purpose-built detector scored ${R.ballDetector}.`,
    'Where annotations exist, the ball channel uses them and records '
    + '"source": "truth". Where they do not and the estimator fails its quality '
    + 'bar, no ball channel is written at all and every ball-derived metric — '
    + 'touches, time on ball, passes, completion, pass length, progressive '
    + 'carry, turnovers — is emitted as null. The technical pillar then covers '
    + 'less of its intended weight, and the profile records how much.',
  ], 'docs/ARTIFACTS.md · masks/ball.json · docs/RESULTS.md · The ball'));

  wrap.append(riskFactor(++n, 'Jersey identity is barely available, so cross-match identity is unreliable.', [
    `Shirt numbers are read for ${liveJersey}. No OCR engine is present on this `
    + `machine — ${R.ocr} — so reading falls back to a shape score. When a `
    + 'number is published it is usually right, which is the intended behaviour: '
    + 'the vote threshold is set so that a weak read publishes nothing, because '
    + 'a wrong number merges two people into one asset and prices a player on '
    + 'somebody else\'s running.',
    'The consequence is that linking the same person across two different '
    + `matches has almost nothing to work with — ${liveIdent}. Treat within-match `
    + 'linking as fair and cross-match linking as unreliable. The numbers are '
    + 'legible by eye at 1080p, so this is a missing dependency rather than a '
    + 'missing capability, and it is the single highest-value thing on the list '
    + 'to fix.',
  ], 'docs/RESULTS.md · Identity'));

  wrap.append(riskFactor(++n, 'Tracks fragment, and fragmentation propagates into everything downstream.', [
    `Annotated player recall is ${liveRecall}. The misses are not random: they `
    + 'concentrate where players overlap — a defensive block in the penalty '
    + 'area, a set-piece crowd, a challenge — which is exactly where the '
    + 'interesting football happens.',
    `Occlusion also cuts one person into several tracks: ${liveFrag}. That is `
    + 'the load-bearing defect in the identity layer. A short track has a thin '
    + 'torso sample, a thin sample gives an unreliable kit colour, and an '
    + `unreliable colour lands on the wrong side of a boundary that is `
    + `otherwise ${R.separability}. Team accuracy consequently ranges `
    + `${liveTeam} across the sample clips even though the kit feature itself `
    + 'measures as sound.',
    'It also thins every per-90 figure, since each one is computed over '
    + 'whatever fraction of a player we managed to hold. Fragments are pooled '
    + 'back together by appearance in stage07, which is itself an estimate and '
    + 'is scored in Intake. Confidence falls with observation depth and '
    + 'discounts the valuation rather than being reported separately and '
    + 'ignored.',
  ], 'docs/RESULTS.md · Identity · Detection and tracking'));

  wrap.append(riskFactor(++n, 'Biomechanics degrade with apparent size.', [
    `Pose quality is a function of how many pixels the player occupies: `
    + `${R.poseByHeight}. Over a whole clip, ${R.poseConf}, with every joint `
    + `angle in the chain set computable in ${R.jointCoverage}. Boxes below `
    + 'eighteen pixels are not posed at all.',
    'The consequence is a bias, not just noise: near players are measured '
    + 'better than far ones, so a metric like limb asymmetry is more reliable '
    + 'for whoever happened to be closest to the camera. Sample counts travel '
    + 'with every value for exactly this reason.',
  ], 'docs/RESULTS.md · Pose confidence by player size'));

  wrap.append(riskFactor(++n, 'Nothing here is medical, and nothing here is wearable ground truth.', [
    'There is no heart rate, no GPS, no accelerometry, no training load, no '
    + 'medical history and no injury record in this product. Limb asymmetry and '
    + 'acceleration load are risk weights inside a financial model — they are '
    + 'not a diagnosis, not a screening tool and not a clearance to play.',
    'Where the model needs a hazard it states one as an assumption and shows '
    + 'you the assumption. It does not infer a clinical fact from a broadcast '
    + 'camera, and any use of it to make a medical or selection decision about '
    + 'a named individual is outside what the measurements support.',
  ], 'pipeline/stage08_valuation.py · risk'));

  wrap.append(riskFactor(++n, 'Thirty seconds of football is not enough for a rate, and the book says so by refusing to publish.', [
    `On the first complete run, pass completion had ${R.passDenominator}: a `
    + 'player who completed their only pass was published as a 100% passer, '
    + 'tagged derived, and priced accordingly. That is precisely the failure '
    + 'this product exists to avoid, and it was ours.',
    'Every metric now carries a minimum sample count. Below it the value is '
    + 'emitted as null with its real n and a below_min_n marker, the metric '
    + 'drops out of its pillar, and pillar_cover records that it did — so a '
    + 'score built on half its inputs looks like one. Across the loaded book, '
    + `${fmt.int(kept)} values are published and ${fmt.int(held)} are withheld`
    + `${worst ? `, most often ${worst}` : ''}.`,
    'The pattern is consistent: the kinematic and spatial layer is measurable '
    + 'on short clips, the ball-event layer is not. Longer footage moves '
    + 'metrics from withheld to published; nothing else does.',
  ], 'pipeline/schema.py · min_n · docs/RESULTS.md · Sample counts'));

  wrap.append(riskFactor(++n, 'The cohort is the material you loaded, not a league.', [
    'Percentiles, z-scores and the composite index are all relative to the '
    + 'players that happen to be in the book. On a handful of clips that cohort '
    + 'is small enough that one unusual player moves the distribution.',
    'Confidence is an explicit function of observed seconds and number of '
    + 'appearances, and it discounts value. Reading a percentile as a league '
    + 'ranking, rather than as a ranking within the material actually ingested, '
    + 'is the most likely way to misuse this product.',
  ], 'store/players.json · confidence_model'));

  wrap.append(riskFactor(++n, 'The expensive tier is not the default.', [
    `True per-pixel silhouettes cost ${R.segCost}. The default tier is the `
    + 'detector, whose masks are the box\'s inscribed ellipse rather than a '
    + 'segmentation; anything that needs a real silhouette — kit-colour '
    + 'sampling above all — checks the has_mask flag and falls back to a torso '
    + 'rectangle rather than trusting the ellipse.',
    'The kit feature nevertheless separates the two teams by about ten to one '
    + 'where the clip is tracked cleanly, because it now chooses its lightness '
    + 'weight from the data instead of assuming lightness is shadow. That fix '
    + 'is worth naming because the failure it replaced — a fixed weight that '
    + 'discarded the only feature separating white from blue — looked exactly '
    + 'like a working system.',
  ], 'docs/ARTIFACTS.md · masks/frame_*.npz · docs/RESULTS.md · Identity'));

  return wrap;
}

// ---------------------------------------------------------------------------

export function init({ data, mount, bus, fmt }) {
  if (!mount) return;
  clear(mount);
  mount.append(el('style', { text: CSS }));

  const wrap = el('div', { class: 'mt' });
  const cat = data.catalogue;
  const nMetrics = (cat?.metrics || []).length;
  const bySrc = (cat?.metrics || []).reduce(
    (a, m) => { a[m.src] = (a[m.src] || 0) + 1; return a; }, {});

  wrap.append(panel('The catalogue',
    el('span', { class: 'mt-key' },
      el('span', {}, prov('measured'), ` ${bySrc.measured || 0}`),
      el('span', {}, prov('derived'), ` ${bySrc.derived || 0}`),
      el('span', {}, prov('modelled'), ` ${bySrc.modelled || 0}`),
      el('span', { text: `${nMetrics} metrics` })),
    el('div', {},
      el('p', { class: 'note', style: { marginBottom: '18px' } },
        'One vocabulary for the pipeline, the store and this page. The web app '
        + 'never invents a label, a unit or a definition of its own — every row '
        + 'below is served from /data/catalogue.json, which pipeline/schema.py '
        + 'writes. Hover a formula for the full text.'),
      catalogueSection(data))));

  const pillars = pillarSection(data, fmt);
  if (pillars) {
    wrap.append(panel('From metrics to an index',
      'pillars → PPI',
      el('div', {},
        el('p', { class: 'note', style: { marginBottom: '16px' } },
          'Each pillar is a weighted mean of the percentile ranks of its '
          + 'members within the loaded cohort; the composite index is the '
          + 'weighted mean of the pillars. Weights sum to one inside a pillar. '
          + 'A player missing a member metric — most often because there was no '
          + 'ball channel — has that pillar computed over what is present, and '
          + 'the fraction covered travels with the profile.'),
        pillars)));
  }

  const tech = techniqueSection(data, fmt);
  if (tech) {
    wrap.append(panel('Technique',
      'what the ball does when it leaves the boot',
      tech));
  }

  const sim = simParamTable(data);
  if (sim) {
    wrap.append(panel('From an index to a piece',
      'what actually drives the simulator',
      el('div', {},
        el('p', { class: 'note', style: { marginBottom: '16px' } },
          'The simulator does not run on the composite. Each piece moves on the '
          + 'measured ceilings below, which is why two profiles with the same '
          + 'PPI do not play alike.'),
        sim)));
  }

  // Capital re-runs the model in the browser, so the numbers on this page are
  // only the accounting of the product if they follow it. The table is rebuilt
  // in place on every 'assume'; replayed, because Capital prices the book on
  // its own init and that often happens before this section is mounted.
  const assumeHost = el('div');
  const assumeHead = el('span', {
    text: data.valuation ? 'live from the asset model' : 'stage08 defaults — no book loaded',
  });
  const paintAssumptions = (live, label) => {
    clear(assumeHost).append(assumptionTable(data, fmt, live, label));
  };
  paintAssumptions(null);
  if (bus) {
    bus.on('assume', (a) => {
      if (!a) return;
      paintAssumptions(a, 'set in Capital');
      assumeHead.textContent = 'live — following the controls in Capital';
    }, { replay: true });
  }

  wrap.append(panel('Assumptions', assumeHead,
    el('div', {},
      el('p', { class: 'note', style: { marginBottom: '16px' } },
        'Everything in the asset model is modelled: a stated set of assumptions '
        + 'applied to measured inputs. Writing them down as parameters is what '
        + 'lets a reader argue with them instead of guessing at them. Each one '
        + 'is a control in Capital, and this table follows those controls.'),
      assumeHost,
      el('div', { class: 'hairline' }),
      el('p', { class: 'note', style: { marginBottom: '14px' } },
        'Position multipliers, applied to the anchor before the age curve. The '
        + 'position itself is inferred from mean pitch position and role, not '
        + 'declared by anyone.'),
      positionTable(data))));

  wrap.append(panel('What a single camera cannot tell you',
    'risk factors',
    el('div', {},
      el('p', { class: 'note', style: { marginBottom: '20px' } },
        'Read this section before the valuations. It states the limits of the '
        + 'measurement, with the number that establishes each one. Nothing here '
        + 'is a disclaimer in the legal sense — every item changes how a figure '
        + 'elsewhere in this product should be used.'),
      riskSection(data, fmt))));

  mount.append(wrap);
}
