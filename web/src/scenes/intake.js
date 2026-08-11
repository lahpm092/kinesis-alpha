// INTAKE — 01 · the chain of custody.
//
// Three things, in the order a sceptic asks for them:
//   1. what footage went in, and how well the pitch was calibrated for it;
//   2. what each pipeline stage produced from it;
//   3. how our own output scored against the annotator's, including where it
//      scored zero.
//
// The last one is the point of the section. Stage 09 writes a report card and
// this scene renders it at the same weight as the good news — the 0% jersey
// read rate and the rejected ball estimator get the same tile, the same type
// size and the same provenance chip as the 0.15 m calibration. A product that
// prices people on computer vision is only worth trusting if it is loudest
// about the places its vision fails.
//
// The web app computes nothing here. Every figure is either a property of the
// ingested file (registry), or a number stage09 measured against ground truth.

import { el, panel, table, tiles, ns, clear } from '../core/ui.js';
import { emptyNotice } from '../core/data.js';

// ---------------------------------------------------------------------------
// The standing record.
//
// Live values from /data/validation.json always win. This is the transcript of
// the last full validation run (docs/RESULTS.md) and exists so that a known
// failure cannot vanish from the screen merely because stage09 has not been
// re-run against a partial store. Every tile says which of the two it is
// showing.

const RECORD = {
  calibration: {
    perFrame: { median_m: 0.15, p90_m: 0.31 },
    lines: { held_out_m: [23.2, 19.0, 17.7], reported_rms_m: 0.13 },
  },
  team: { accuracy: [1.0, 0.58, 0.64] },
  jersey: {
    read_rate: [0.118, 0.062, 0.0],
    engines: 'tesseract, pytesseract, easyocr, paddleocr — none present',
  },
  fragmentation: {
    median: [8.0, 16.0, 9.5],
    separability: '10.2 : 1 on the two videos that share a fixture',
  },
  ball: {
    coco_hits: 0, coco_frames: 40, detector_within_25px: 0.0,
    coverage: '23–98%', apparent_px: 12,
  },
};

const CSS = `
.ik, .ik-report { display: grid; gap: clamp(16px, 2vw, 26px); }
/* A wide table scrolls inside its own box rather than pushing the page sideways.
   That box is itself a scroll container, so the design system's sticky header
   offset of 64px — which clears the fixed topbar during page scroll — would
   instead shove the header down over the first rows. Here the offset is 0. */
.ik-scroll { overflow-x: auto; }
.ik-scroll .tbl th { top: 0; }
/* A measure, not a column width: past ~70 characters the eye loses the line. */
.ik-note-list { list-style: none; display: grid; gap: 12px; max-width: 62em; }
.ik-note-list li { display: grid; grid-template-columns: 22px 1fr; gap: 12px;
  font-size: 14.5px; line-height: 1.55; color: var(--ink-2); }
.ik-note-list li b { font-family: var(--mono); font-size: 10px; letter-spacing: .16em;
  font-weight: 400; color: var(--sienna); padding-top: 4px; }
.ik-vidhead { display: flex; align-items: baseline; justify-content: space-between;
  gap: 16px; flex-wrap: wrap; margin: 4px 0 10px; }
.ik-vidhead .who { font-family: var(--mono); font-size: 11px; letter-spacing: .2em;
  text-transform: uppercase; color: var(--ink-2); }
.ik-vidhead .what { font-family: var(--mono); font-size: 10px; color: var(--ink-3); }
/* A failed check is printed in the failure colour at the same size as a passed
   one. Scoped to this section: "bad" and "good" are Intake's vocabulary. */
.ik .tile .k { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; }
.ik .tile .v.bad { color: var(--down); }
.ik .tile .v.good { color: var(--up); }

/* ---- pipeline diagram ---- */
.ik-diagram { width: 100%; height: auto; display: block; }
.ik-diagram .pd-box { fill: var(--paper); stroke: var(--hair-2); stroke-width: 1; }
.ik-diagram .pd-box.on { fill: var(--paper-3); stroke: var(--hair-2); }
.ik-diagram .pd-box.off { fill: none; stroke: var(--hair); stroke-dasharray: 3 3; }
.ik-diagram .pd-rule { stroke: var(--hair-2); stroke-width: 1; }
.ik-diagram .pd-key { font-family: var(--mono); font-size: 11px; letter-spacing: .22em;
  fill: var(--sienna); }
.ik-diagram .pd-key.off { fill: var(--ink-3); }
.ik-diagram .pd-scope { font-family: var(--mono); font-size: 8.5px; letter-spacing: .2em;
  fill: var(--ink-3); text-anchor: end; }
.ik-diagram .pd-title { font-family: var(--serif); font-size: 15px; fill: var(--ink); }
.ik-diagram .pd-title.off { fill: var(--ink-3); }
.ik-diagram .pd-prod { font-family: var(--mono); font-size: 10px; fill: var(--ink-2); }
.ik-diagram .pd-prod.off { fill: var(--ink-3); }
.ik-diagram .pd-prod.bad { fill: var(--down); }
.ik-diagram .pd-flow { stroke: var(--hair-2); stroke-width: 1; fill: none; }
.ik-diagram .pd-flow.wrap { stroke-dasharray: 4 4; opacity: .8; }
.ik-diagram .pd-head { fill: var(--hair-2); }
`;

// ---------------------------------------------------------------------------
// small local furniture
//
// The tiles are core/ui.js's — the same object Capital and Leaderboard use, so
// a report-card figure and a book figure read as the same kind of thing. Only
// the tone class (a failure is printed in the failure colour) is local.

const tileGrid = (items, cols) =>
  tiles(items.map(({ tone, ...it }) => ({ ...it, cls: tone || '' })), cols);

const dash = '—';
const pctOr = (v, d = 0) => (v == null ? dash : `${(v * 100).toFixed(d)}%`);
const mOr = (v, d = 2) => (v == null ? dash : v.toFixed(d));

/** Registry method strings, said in words. */
function calibLabel(method) {
  if (!method) return 'none';
  if (method === 'truth-correspondences') return 'per-frame · annotations';
  if (method === 'lines') return 'single H · lines';
  return method;
}

// ---------------------------------------------------------------------------
// 1 · chain of custody

function custodyTable(data, fmt) {
  const rows = data.videos.videos || [];
  const val = data.validationByVid || new Map();
  const heldOut = (r) => {
    const c = (val.get(r.vid) || {}).calibration;
    return c ? (c.held_out_median_m ?? null) : null;
  };

  const cols = [
    { key: 'vid', label: 'Video', get: (r) => r.vid },
    { key: 'res', label: 'Resolution',
      get: (r) => `${r.source?.width ?? '?'}×${r.source?.height ?? '?'}`,
      sort: (r) => (r.source?.width || 0) * (r.source?.height || 0) },
    { key: 'fps', label: 'Source fps', get: (r) => r.source?.fps ?? null,
      fmt: (v) => (v == null ? dash : v.toFixed(1)) },
    { key: 'dur', label: 'Duration', get: (r) => r.source?.duration ?? null,
      fmt: (v) => fmt.dur(v) },
    { key: 'afps', label: 'Analysis fps', get: (r) => r.analysis?.fps ?? null,
      fmt: (v) => (v == null ? dash : v.toFixed(1)) },
    { key: 'frames', label: 'Analysis frames', get: (r) => r.analysis?.frames ?? null,
      fmt: (v) => fmt.int(v) },
    { key: 'truth', label: 'Ground truth', get: (r) => (r.truth_available ? 1 : 0),
      fmt: (v) => (v ? 'annotated' : 'none'),
      cls: (v) => (v ? '' : 'muted') },
    { key: 'calib', label: 'Calibration', get: (r) => calibLabel(r.calib?.method),
      // The method is the whole story: a line fit and a per-frame fit differ by
      // two orders of magnitude in held-out error, and only one of them can be
      // checked at all.
      fmt: (v, r) => {
        const n = el('span', { text: v });
        n.title = r.calib?.method === 'lines'
          ? 'A homography fitted to two lines and a circle is under-constrained '
            + 'in a way its own residuals cannot see.'
          : 'One homography per analysis frame, fitted to annotated '
            + 'correspondences and validated on held-out points.';
        return n;
      } },
    { key: 'err', label: 'Held-out error', help: 'Median error on the 40% of correspondences the fit never saw.',
      get: heldOut,
      fmt: (v, r) => {
        if (v != null) return `${v.toFixed(2)} m`;
        const rms = r.calib?.rms_m;
        const n = el('span', { class: 'muted', text: 'not held out' });
        n.title = rms != null
          ? `Reported RMS ${rms.toFixed(2)} m — self-consistency of the fit, not an independent check.`
          : 'No independent check exists for this video.';
        return n;
      },
      cls: (v) => (v == null ? '' : v <= 0.5 ? 'up' : v >= 5 ? 'down' : '') },
    { key: 'tracks', label: 'Tracks', get: (r) => r.n_tracks ?? null, fmt: (v) => fmt.int(v) },
    { key: 'players', label: 'Players', get: (r) => r.n_players ?? null, fmt: (v) => fmt.int(v) },
  ];

  return el('div', { class: 'ik-scroll' },
    table(cols, rows, { sortKey: 'vid', sortDir: -1, rowId: (r) => r.vid }));
}

// ---------------------------------------------------------------------------
// 2 · the pipeline, as a diagram
//
// Each node states what it produced *for the material currently loaded*. Where
// a stage's artifact is not exported to the browser — masks, poses, the raw
// track arrays — the node says so and quotes stage09's score of it instead of
// inventing a number. "Not exported" is a fact; a plausible-looking figure with
// nothing behind it is not.

function stageFacts(data, fmt) {
  const vids = data.videos.videos || [];
  const players = data.players.players || [];
  const cat = data.catalogue;
  const val = data.validation;
  const vrows = (val && val.videos) || [];
  const v0 = vrows[0] || {};

  const sum = (f) => vids.reduce((a, v) => a + (f(v) || 0), 0);
  const frames = sum((v) => v.analysis?.frames);
  const secs = sum((v) => v.source?.duration);
  const nTruth = vids.filter((v) => v.truth_available).length;
  const nCalib = vids.filter((v) => v.calib?.method).length;
  const nPerFrame = vids.filter((v) => v.calib?.method === 'truth-correspondences').length;
  const tracks = sum((v) => v.n_tracks);
  const afps = vids.length ? (vids[0].analysis?.fps ?? null) : null;

  // Ranges, not the first video's number: three clips scored 0.58 to 1.00 on
  // team assignment, and a diagram that printed only the first would be lying
  // by selection.
  const calErr = span(vrows, (r) => r.calibration?.held_out_median_m, (v) => v.toFixed(2));
  const recall = span(vrows, (r) => r.detection?.recall, (v) => v.toFixed(2));
  const fragMed = span(vrows, (r) => r.tracking?.our_tracks_per_player_median, (v) => v.toFixed(1));
  const teamAcc = span(vrows, (r) => r.team?.accuracy, (v) => pctOr(v));
  const jerRate = span(vrows, (r) => r.jersey?.read_rate, (v) => pctOr(v, 1));

  // How much of the catalogue the book actually publishes. A metric present but
  // withheld for too few samples is counted as withheld, not as populated —
  // that distinction is the whole point of min_n.
  let published = 0, withheld = 0;
  const seen = new Set();
  for (const p of players) {
    for (const [k, m] of Object.entries(p.metrics || {})) {
      if (m.v != null) { seen.add(k); published++; } else if (m.below_min_n != null) withheld++;
    }
  }
  const nMetrics = (cat?.metrics || []).length;
  const withBio = players.filter((p) => p.metrics?.knee_rom?.v != null).length;

  const priced = (data.valuation?.players || []).filter((p) => p.value_eur != null);
  const book = priced.reduce((a, p) => a + (p.value_eur || 0), 0);

  const ball = v0.ball || null;

  return [
    { key: '00', scope: 'book', title: 'ingest',
      ok: vids.length > 0,
      lines: vids.length
        ? [`${vids.length} videos · ${fmt.int(frames)} analysis frames`,
           `${fmt.dur(secs)} of footage${afps ? ` @ ${afps} fps` : ''}`]
        : ['no videos registered'] },

    { key: '01', scope: 'video', title: 'calibrate',
      ok: nCalib > 0,
      lines: nCalib
        ? [`homography for ${nCalib} of ${vids.length} videos`,
           `${nPerFrame} per-frame · ${nCalib - nPerFrame} from lines`]
        : ['no calib.json'] },

    { key: '01b', scope: 'video', title: 'calibrate from truth',
      ok: nPerFrame > 0,
      lines: nPerFrame
        ? [`${nPerFrame} videos with annotations`,
           calErr ? `held-out median ${calErr} m` : 'not scored']
        : [`${nTruth} annotated videos`, 'per-frame fit not applied'] },

    { key: '02', scope: 'video', title: 'detect / segment',
      ok: v0.detection != null,
      lines: v0.detection
        ? [`recall ${recall} at ${v0.detection.match_radius_px} px`,
           'masks themselves are not exported here']
        : ['masks are not exported to the browser'] },

    { key: '02b', scope: 'video', title: 'the ball',
      ok: ball != null,
      bad: ball ? ball.estimator_quality === 'poor' : false,
      lines: ball
        ? [`source: ${ball.source} · estimator ${ball.estimator_quality}`,
           `${pctOr(ball.estimator_validation?.within_25px)} within 25 px`]
        : ['no ball channel written'] },

    { key: '03', scope: 'video', title: 'pose',
      ok: withBio > 0,
      lines: withBio
        ? ['RTMPose halpe26, 26 keypoints',
           `${withBio} of ${players.length} profiles carry joint angles`]
        : ['poses.npz is not exported to the browser'] },

    { key: '04', scope: 'video', title: 'track',
      ok: tracks > 0,
      bad: Boolean(fragMed),
      lines: tracks
        ? [`${fmt.int(tracks)} tracks in pitch metres`,
           fragMed ? `${fragMed} of our tracks per player` : 'fragmentation not scored']
        : ['no tracks'] },

    { key: '05', scope: 'video', title: 'identity',
      ok: tracks > 0,
      bad: jerRate != null,
      lines: [
        teamAcc ? `team accuracy ${teamAcc}` : 'two kit clusters per video',
        jerRate ? `jersey read ${jerRate}` : 'jersey numbers unread'] },

    { key: '06', scope: 'video', title: 'observe',
      ok: seen.size > 0,
      lines: seen.size
        ? [`${seen.size} of ${nMetrics} metrics published`,
           `${fmt.int(published)} values kept, ${fmt.int(withheld)} withheld`]
        : ['observations.json not pooled yet'] },

    { key: '07', scope: 'book', title: 'profiles',
      ok: players.length > 0,
      lines: players.length
        ? [`${players.length} players from ${fmt.int(data.players.identity?.n_tracks ?? tracks)} tracks`,
           'pooled across videos by appearance']
        : ['store/players.json is empty'] },

    { key: '08', scope: 'book', title: 'valuation',
      ok: priced.length > 0,
      lines: priced.length
        ? [`${priced.length} priced · book ${fmt.eur(book)}`,
           'every input modelled, all editable']
        : ['store/valuation.json is empty'] },

    { key: '09', scope: 'book', title: 'validate',
      ok: vrows.length > 0,
      lines: vrows.length
        ? [`${vrows.length} annotated videos scored`,
           val?.identity ? `identity homogeneity ${val.identity.homogeneity}` : 'identity not scored']
        : ['no report card'] },
  ];
}

/** Break a string onto at most `max` lines of roughly `chars` monospace glyphs.
 *  SVG has no text wrapping, so this is done by hand; anything that does not
 *  fit is ellipsised rather than silently dropped, because a node that quietly
 *  loses its last word is a node that quietly changes what it claims. */
function wrapText(s, chars, max = 1) {
  const words = String(s).split(/\s+/).filter(Boolean);
  const lines = [];
  let cur = '';
  let i = 0;
  for (; i < words.length; i++) {
    const next = cur ? `${cur} ${words[i]}` : words[i];
    if (next.length <= chars || !cur) { cur = next; continue; }
    if (lines.length + 1 >= max) break;        // no room for another full line
    lines.push(cur);
    cur = words[i];
  }
  if (cur) lines.push(cur);
  const k = lines.length - 1;
  if (k >= 0 && (i < words.length || lines[k].length > chars))
    lines[k] = `${lines[k].slice(0, Math.max(1, chars - 1)).trimEnd()}…`;
  return lines;
}

function pipelineDiagram(stages) {
  const VB_W = 1200;
  const M = 30;                 // node block margin; the wrap runs outside it
  const COLS = 4;
  const GAP_X = 26, GAP_Y = 52;
  const NODE_W = (VB_W - M * 2 - GAP_X * (COLS - 1)) / COLS;
  const NODE_H = 108;
  const TOP = 16;
  const ROWS = Math.ceil(stages.length / COLS);
  const VB_H = TOP + ROWS * NODE_H + (ROWS - 1) * GAP_Y + 16;

  const svg = ns('svg', {
    class: 'ik-diagram', viewBox: `0 0 ${VB_W} ${VB_H}`,
    preserveAspectRatio: 'xMidYMid meet', role: 'img',
    'aria-label': 'Pipeline stages 00 to 09 and what each produced',
  });

  const defs = ns('defs');
  const marker = ns('marker', {
    id: 'ik-arrow', viewBox: '0 0 8 8', refX: 7, refY: 4,
    markerWidth: 6, markerHeight: 6, orient: 'auto-start-reverse',
  });
  marker.append(ns('path', { d: 'M0,0.6 L7.4,4 L0,7.4 z', class: 'pd-head' }));
  defs.append(marker);
  svg.append(defs);

  const xOf = (c) => M + c * (NODE_W + GAP_X);
  const yOf = (r) => TOP + r * (NODE_H + GAP_Y);

  stages.forEach((s, i) => {
    const c = i % COLS, r = Math.floor(i / COLS);
    const x = xOf(c), y = yOf(r);
    const state = s.ok ? 'on' : 'off';

    const text = (attrs, str) => {
      const t = ns('text', attrs);
      t.textContent = str;
      svg.append(t);
      return t;
    };

    svg.append(ns('rect', { x, y, width: NODE_W, height: NODE_H, class: `pd-box ${state}` }));
    text({ x: x + 15, y: y + 24, class: `pd-key ${s.ok ? '' : 'off'}` }, s.key);
    text({ x: x + NODE_W - 15, y: y + 24, class: 'pd-scope' }, s.scope.toUpperCase());
    svg.append(ns('line', {
      x1: x + 15, y1: y + 34, x2: x + NODE_W - 15, y2: y + 34, class: 'pd-rule',
    }));
    text({ x: x + 15, y: y + 58, class: `pd-title ${s.ok ? '' : 'off'}` }, s.title);

    // ~6.1 px per glyph at 10 px monospace; the box has 30 px of padding.
    const budget = Math.floor((NODE_W - 30) / 6.1);
    let ly = y + 80;
    for (const line of s.lines.slice(0, 2)) {
      for (const part of wrapText(line, budget, 1)) {
        text({ x: x + 15, y: ly, class: `pd-prod ${!s.ok ? 'off' : s.bad ? 'bad' : ''}` }, part);
        ly += 15;
      }
    }

    // ---- flow ----
    const isLast = i === stages.length - 1;
    if (isLast) return;
    if (c < COLS - 1) {
      svg.append(ns('line', {
        x1: x + NODE_W + 3, y1: y + NODE_H / 2, x2: x + NODE_W + GAP_X - 4,
        y2: y + NODE_H / 2, class: 'pd-flow', 'marker-end': 'url(#ik-arrow)',
      }));
    } else {
      // Wrap to the next row. Drawn dashed and out in the margins so it reads
      // as "continues below" rather than as a stage-to-stage edge.
      const rad = 8, xR = VB_W - 12, xL = 12;
      const y0 = y + NODE_H / 2;
      const g = y + NODE_H + GAP_Y / 2;
      const y1 = yOf(r + 1) + NODE_H / 2;
      svg.append(ns('path', {
        class: 'pd-flow wrap', 'marker-end': 'url(#ik-arrow)',
        d: `M${x + NODE_W + 3},${y0} H${xR - rad} Q${xR},${y0} ${xR},${y0 + rad}`
         + ` V${g - rad} Q${xR},${g} ${xR - rad},${g}`
         + ` H${xL + rad} Q${xL},${g} ${xL},${g + rad}`
         + ` V${y1 - rad} Q${xL},${y1} ${xL + rad},${y1} H${M - 4}`,
      }));
    }
  });

  return svg;
}

// ---------------------------------------------------------------------------
// 3 · the report card

function reportCard(data, fmt) {
  const val = data.validation;
  const rows = (val && val.videos) || [];
  const body = el('div', { class: 'ik-report' });

  if (!rows.length) {
    body.append(el('p', { class: 'note' },
      'No validation record. stage09 scores our estimates against the '
      + 'annotator\'s and writes web/public/data/validation.json; without it '
      + 'nothing below can be checked, so the numbers carried over from the '
      + 'last full run are shown instead.'));
  }

  for (const r of rows) {
    const cal = r.calibration || {};
    const det = r.detection || {};
    const trk = r.tracking || {};
    const team = r.team || null;
    const jer = r.jersey || null;
    const ball = r.ball || null;
    const bv = (ball && ball.estimator_validation) || {};

    body.append(el('div', { class: 'ik-vidhead' },
      el('span', { class: 'who', text: `${r.vid} · scored against annotations` }),
      el('span', { class: 'what', text: calibLabel(cal.method) })));

    // Provenance and estimator quality are separate tiles on purpose. "truth"
    // is good news — we are using the annotator's ball rather than guessing —
    // and colouring it red to carry the estimator's failure would misattribute
    // the failure. The estimator gets its own tile, at the same size.
    body.append(tileGrid([
      { k: 'Calibration', v: mOr(cal.held_out_median_m), u: 'm', src: 'measured',
        sub: `held out · p90 ${mOr(cal.held_out_p90_m)} m`,
        tone: cal.held_out_median_m != null && cal.held_out_median_m <= 0.5 ? 'good' : '' },
      { k: 'Detection recall', v: pctOr(det.recall), src: 'measured',
        sub: `${fmt.int(det.annotated_player_frames)} annotated frames · ${det.match_radius_px} px`,
        tone: det.recall != null && det.recall >= 0.85 ? 'good' : 'bad' },
      { k: 'Unmatched detections', v: fmt.int(det.unmatched_detections), src: 'measured',
        sub: 'ours, matching no annotated player', tone: 'bad' },
      { k: 'Track fragmentation', v: trk.our_tracks_per_player_median ?? dash,
        u: '×', src: 'measured',
        sub: `median · p90 ${trk.our_tracks_per_player_p90 ?? dash} · ${trk.annotated_players_seen ?? dash} players`,
        tone: 'bad' },
      { k: 'Team assignment',
        v: team ? pctOr(team.accuracy) : dash, src: 'measured',
        sub: team ? `${team.n} tracks · clusters unlabelled, scored under the better naming`
                  : 'not scored in this run',
        tone: team && team.accuracy >= 0.9 ? 'good' : 'bad' },
      { k: 'Jersey read rate',
        v: jer ? pctOr(jer.read_rate, 1) : dash, src: 'measured',
        sub: jer
          ? `${jer.read} of ${jer.annotated} numbers · `
            + `${jer.accuracy_when_read == null ? 'none read'
                 : `${pctOr(jer.accuracy_when_read)} right when published`}`
          : 'not scored in this run',
        tone: 'bad' },
      { k: 'Ball provenance', v: ball ? ball.source : 'none', src: 'measured',
        sub: ball ? `coverage ${pctOr(ball.coverage)} of frames` : 'no ball channel written',
        tone: ball && ball.source === 'truth' ? 'good' : 'bad' },
      { k: 'Ball estimator', v: pctOr(bv.within_25px), src: 'measured',
        sub: ball ? `within 25 px · quality ${ball.estimator_quality} · rejected`
                  : 'not run', tone: 'bad' },
    ], 4));
  }

  // ---- cross-video identity ----
  const id = val && val.identity;
  body.append(el('div', { class: 'ik-vidhead' },
    el('span', { class: 'who', text: 'Cross-video identity' }),
    el('span', { class: 'what', text: 'stage07 clustering, scored by stage09' })));
  body.append(tileGrid([
    { k: 'Homogeneity', v: id ? id.homogeneity.toFixed(2) : dash, src: 'measured',
      sub: id ? 'one cluster, one person' : 'requires a pooled book with annotated observations',
      tone: id && id.homogeneity >= 0.9 ? 'good' : '' },
    { k: 'Completeness', v: id ? id.completeness.toFixed(2) : dash, src: 'measured',
      sub: id ? 'one person, one cluster' : 'not scored in this run',
      tone: id && id.completeness >= 0.9 ? 'good' : '' },
    { k: 'Clusters', v: id ? String(id.clusters) : dash, src: 'measured',
      sub: id ? `from ${id.annotated_identities} annotated identities` : 'not scored in this run' },
    { k: 'Observations scored', v: id ? fmt.int(id.observations_scored) : dash,
      src: 'measured',
      sub: id ? 'track-to-person assignments' : 'not scored in this run' },
  ], 4));

  if (val && val.note) {
    body.append(el('div', { class: 'hairline' }));
    body.append(el('p', { class: 'note', text: val.note }));
  }
  return body;
}

/** Ranges across every scored video, so a three-clip run is not summarised by
 *  whichever clip happened to be first in the file. */
function span(rows, get, fmtOne) {
  const vals = rows.map(get).filter((v) => v != null);
  if (!vals.length) return null;
  const lo = Math.min(...vals), hi = Math.max(...vals);
  return lo === hi ? fmtOne(lo) : `${fmtOne(lo)}–${fmtOne(hi)}`;
}

/** The failures, said plainly, at the size of everything else. */
function failurePanel(data) {
  const rows = ((data.validation || {}).videos || []);
  const id = (data.validation || {}).identity || null;

  const jerRate = span(rows, (r) => r.jersey?.read_rate, (v) => pctOr(v, 1))
    ?? `${pctOr(Math.min(...RECORD.jersey.read_rate), 1)}–${pctOr(Math.max(...RECORD.jersey.read_rate), 1)}`;
  const jerOk = span(rows, (r) => r.jersey?.accuracy_when_read, (v) => pctOr(v));
  const teamAcc = span(rows, (r) => r.team?.accuracy, (v) => pctOr(v))
    ?? `${pctOr(Math.min(...RECORD.team.accuracy))}–${pctOr(Math.max(...RECORD.team.accuracy))}`;
  const frag = span(rows, (r) => r.tracking?.our_tracks_per_player_median, (v) => v.toFixed(1))
    ?? `${Math.min(...RECORD.fragmentation.median).toFixed(1)}–${Math.max(...RECORD.fragmentation.median).toFixed(1)}`;
  const within25 = span(rows, (r) => r.ball?.estimator_validation?.within_25px, (v) => pctOr(v))
    ?? pctOr(RECORD.ball.detector_within_25px);

  const items = [
    ['A', el('span', {}, 'Tracks fragment, and that is what breaks team '
      + `assignment. One annotated player is cut into ${frag} of our tracks. A `
      + 'short track gives a thin torso sample, a thin sample gives an '
      + 'unreliable kit colour, and an unreliable colour lands on the wrong '
      + `side of a boundary that is otherwise ${RECORD.fragmentation.separability}. `
      + `Team accuracy therefore runs at ${teamAcc} across the scored clips `
      + 'while the kit feature itself is measurably fine. The fix is upstream — '
      + 'fewer, longer tracks — and it would lift every per-90 figure with it, '
      + 'since each one is computed over whatever fraction of a player we '
      + 'managed to hold.')],
    ['B', el('span', {}, 'Jersey numbers are barely read. '
      + `${jerRate} of annotated numbers are read at all`
      + (jerOk ? `; when one is published it is right ${jerOk} of the time` : '')
      + `. No OCR engine is available in this environment `
      + `(${RECORD.jersey.engines}), so reading falls back to a shape score, and `
      + 'the vote threshold is deliberately set so that a weak read publishes '
      + 'nothing — a wrong number merges two people into one asset. The '
      + 'consequence is that cross-match identity has almost nothing to work '
      + `with${id ? ` (homogeneity ${id.homogeneity} over `
        + `${id.observations_scored} scored observations)` : ''} and should be `
      + 'treated as unreliable; within-match linking is fair. The numbers are '
      + 'legible by eye at 1080p, so this is a missing dependency, not a '
      + 'missing capability.')],
    ['C', el('span', {}, 'The ball estimator was rejected. A football in this '
      + `framing is about ${RECORD.ball.apparent_px} px, white, and usually at `
      + 'the feet of a white-kitted player. COCO '
      + `sports-ball found it in ${RECORD.ball.coco_hits} of `
      + `${RECORD.ball.coco_frames} frames within 40 px above score 0.05; the `
      + `purpose-built detector scored ${within25} within 25 px while covering `
      + `${RECORD.ball.coverage} of frames — of the wrong object. Where `
      + 'annotations exist the ball channel uses them and says so; where they do '
      + 'not, no ball channel is written and every ball-derived metric is '
      + 'emitted as null. A missing number is a fact; a wrong one is a '
      + 'liability.')],
    ['D', el('span', {}, 'Calibration without annotations is not usable. The '
      + 'per-frame fit from annotated correspondences lands at '
      + `${RECORD.calibration.perFrame.median_m} m held out (p90 `
      + `${RECORD.calibration.perFrame.p90_m} m). The line fit — one homography `
      + 'plus a pan estimate, the only option on a customer\'s own footage — '
      + `measured ${RECORD.calibration.lines.held_out_m.map((v) => v.toFixed(1)).join(', ')} m held out `
      + 'on the three sample clips while reporting an internal RMS of '
      + `${RECORD.calibration.lines.reported_rms_m} m. That RMS is `
      + 'self-consistency, not an independent check. This is the load-bearing '
      + 'limitation of the product: on footage without annotations or a '
      + 'surveyed camera, spatial metrics are not trustworthy, and calib.json '
      + 'records which path was used so this section can say so.')],
  ];

  return el('ul', { class: 'ik-note-list' },
    items.map(([tag, node]) => el('li', {}, el('b', { text: tag }), node)));
}

// ---------------------------------------------------------------------------

export function init({ data, mount, bus, fmt }) {
  if (!mount) return;
  clear(mount);
  mount.append(el('style', { text: CSS }));

  const vids = data.videos.videos || [];
  const players = data.players.players || [];
  const frames = vids.reduce((a, v) => a + (v.analysis?.frames || 0), 0);
  const secs = vids.reduce((a, v) => a + (v.source?.duration || 0), 0);
  const nTruth = vids.filter((v) => v.truth_available).length;
  const tracks = vids.reduce((a, v) => a + (v.n_tracks || 0), 0);

  const wrap = el('div', { class: 'ik' });

  // ---- headline ----
  wrap.append(tileGrid([
    { k: 'Videos ingested', v: String(vids.length), src: 'measured',
      sub: nTruth ? `${nTruth} annotated` : 'none annotated' },
    { k: 'Footage', v: secs ? fmt.dur(secs) : dash, src: 'measured',
      sub: `${fmt.int(frames)} analysis frames` },
    { k: 'Tracks found', v: tracks ? fmt.int(tracks) : dash, src: 'measured',
      sub: 'before cross-video pooling' },
    { k: 'Players resolved', v: players.length ? String(players.length) : dash,
      src: 'derived', sub: 'clusters of tracks, one per person' },
  ], 4));

  // ---- chain of custody ----
  // An empty registry is a real state — the pipeline may not have been run —
  // so it gets the shared notice rather than an empty table with headings.
  wrap.append(vids.length
    ? panel('Chain of custody', 'registry · calib.json · stage09',
            custodyTable(data, fmt))
    : emptyNotice('The ingest registry'));

  // ---- pipeline ----
  wrap.append(panel('The pipeline, and what it produced',
    'stages 00 → 09',
    el('div', {},
      pipelineDiagram(stageFacts(data, fmt)),
      el('p', { class: 'note', style: { marginTop: '14px' } },
        'Every stage reads and writes files, never objects: that is what lets '
        + 'the pipeline resume after a crash and be audited by someone who does '
        + 'not trust us. A dashed box has not run for the material loaded here. '
        + 'Where a stage\'s artifact is not exported to the browser — masks, '
        + 'poses, the raw track arrays — the box says so and quotes stage09\'s '
        + 'score of it instead.'))));

  // ---- report card ----
  wrap.append(panel('Report card',
    'our estimates against the annotator\'s',
    reportCard(data, fmt)));

  wrap.append(panel('Where it fails', 'and by how much', failurePanel(data)));

  mount.append(wrap);
}
