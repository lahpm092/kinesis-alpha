// Loads the pipeline's output and indexes it. The web app never computes a
// performance metric — it renders what stage06/07 measured, with the provenance
// tag attached. The one exception is the capital model, which is deliberately
// re-run in the browser so that moving an assumption moves the numbers live;
// its inputs are still pipeline output (see scenes/capital.js).

// Asset paths are resolved against the deployment's base rather than the server
// root, so the same build serves from "/" locally and from a project subpath on
// a static host. In node (the selftests) there is no import.meta.env; the guard
// keeps this module importable there.
export const BASE = (import.meta.env && import.meta.env.BASE_URL) || '/';
export const asset = (p) => BASE.replace(/\/$/, '') + '/' + p.replace(/^\//, '');

async function getJSON(url) {
  try {
    const res = await fetch(url);
    if (!res.ok) return null;
    return await res.json();
  } catch (_) {
    return null;
  }
}

export async function loadAll() {
  // validation.json is stage09's report card. It is loaded with everything else
  // rather than on demand because Intake and Method both quote it, and because
  // a product that scores itself should not make the score the slow path.
  const [catalogue, players, valuation, videos, validation] = await Promise.all([
    getJSON(asset('data/catalogue.json')),
    getJSON(asset('data/players.json')),
    getJSON(asset('data/valuation.json')),
    getJSON(asset('data/videos.json')),
    getJSON(asset('data/validation.json')),
  ]);

  // A file that exists but is the wrong shape has to be as survivable as a file
  // that is missing: every scene below indexes these arrays unconditionally, and
  // a throw here takes down the whole page rather than one section. So the
  // shapes are normalised once, here, and `ready` stays the single answer to
  // "is there a book?".
  const arr = (v) => (Array.isArray(v) ? v : []);
  const book = players && typeof players === 'object' ? players : {};
  const reg = videos && typeof videos === 'object' ? videos : {};

  const d = {
    catalogue: catalogue && typeof catalogue === 'object' ? catalogue : null,
    players: { ...book, players: arr(book.players), cohort: book.cohort || {} },
    valuation: valuation && typeof valuation === 'object' ? valuation : null,
    videos: { ...reg, videos: arr(reg.videos) },
    validation: validation && typeof validation === 'object' ? validation : null,
    ready: false,
  };
  d.ready = d.players.players.length > 0;

  // ---- catalogue indexes ----
  const metrics = arr(d.catalogue?.metrics).filter((m) => m && m.key);
  d.metricByKey = new Map(metrics.map((m) => [m.key, m]));
  d.metricsByFamily = new Map();
  for (const m of metrics) {
    if (!d.metricsByFamily.has(m.family)) d.metricsByFamily.set(m.family, []);
    d.metricsByFamily.get(m.family).push(m);
  }
  d.pillars = d.catalogue?.pillars || {};
  d.pillarWeights = d.catalogue?.pillar_weights || {};
  d.simParams = d.catalogue?.sim_params || {};

  // ---- player indexes ----
  d.players.players = d.players.players.filter((p) => p && p.id);
  d.playerById = new Map(d.players.players.map((p) => [p.id, p]));
  d.cohort = d.players.cohort;
  // The pitch the pipeline measured in. sim/pitch.js draws 105 × 68 and
  // sim/rules.js judges against whatever the Match was built with; the
  // simulator checks this against its own constants rather than assuming.
  d.pitch = Array.isArray(d.players.pitch) && d.players.pitch.length === 2
    ? d.players.pitch : [105, 68];

  d.valuationById = new Map(
    arr(d.valuation?.players).filter((v) => v && v.id).map((v) => [v.id, v]));
  if (d.valuation) {
    for (const p of d.players.players) p.valuation = d.valuationById.get(p.id) || null;
  }

  d.videoById = new Map(arr(d.videos.videos).filter((v) => v && v.vid).map((v) => [v.vid, v]));
  d.validationByVid = new Map(
    arr(d.validation?.videos).filter((v) => v && v.vid).map((v) => [v.vid, v]));

  // ---- convenience accessors ----
  d.metricValue = (p, key) => (p?.metrics?.[key]?.v ?? null);
  d.metricPct = (p, key) => (p?.metrics?.[key]?.pct ?? null);
  d.metricSrc = (p, key) =>
    p?.metrics?.[key]?.src ?? d.metricByKey.get(key)?.src ?? 'derived';

  // Squad-selectable players: everyone we have simulator parameters for.
  d.simReady = d.players.players.filter((p) => p.sim && p.sim.v_max);

  return d;
}

// The empty state is a real state: the pipeline may not have been run yet.
// Scenes call this rather than each inventing their own placeholder.
export function emptyNotice(what) {
  const el = document.createElement('div');
  el.className = 'panel';
  el.innerHTML = `
    <div class="panel-head"><span>No data</span></div>
    <div class="panel-body">
      <p class="note">
        ${what} is not available yet. Run the pipeline to populate it:
      </p>
      <pre class="note" style="margin-top:10px;white-space:pre-wrap">python pipeline/sources/soccernet.py pull --split valid --n 4
python pipeline/run.py</pre>
    </div>`;
  return el;
}
