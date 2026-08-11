import { loadAll } from './core/data.js';
import { bus } from './core/bus.js';
import { fmt } from './core/format.js';
import { el, clear } from './core/ui.js';

const sceneModules = {
  intake: () => import('./scenes/intake.js'),
  profiles: () => import('./scenes/profiles.js'),
  simulator: () => import('./scenes/simulator.js'),
  leaderboard: () => import('./scenes/leaderboard.js'),
  capital: () => import('./scenes/capital.js'),
  method: () => import('./scenes/method.js'),
};
const mounts = {
  intake: 'intakeStage',
  profiles: 'profilesStage',
  simulator: 'simulatorStage',
  leaderboard: 'leaderboardStage',
  capital: 'capitalStage',
  method: 'methodStage',
};

async function boot() {
  // headless-QA switch: ?flat=1 disables reveal animation + smooth scroll
  if (new URLSearchParams(location.search).has('flat')) {
    document.documentElement.classList.add('no-anim');
  }

  const data = await loadAll();
  window.__alpha = data;             // a console handle for QA, not for scenes

  hero(data);

  // ---- lazy scene init ----
  const inited = new Set();

  function initScene(id) {
    if (!sceneModules[id] || inited.has(id)) return;
    inited.add(id);
    const mount = document.getElementById(mounts[id]);
    sceneModules[id]()
      .then((m) => { clear(mount); return m.init({ data, mount, bus, fmt }); })
      .catch((err) => {
        console.error(`[scene:${id}]`, err);
        clear(mount).append(el('div', { class: 'panel' },
          el('div', { class: 'panel-head' }, el('span', { text: 'Scene failed' })),
          el('div', { class: 'panel-body' },
            el('pre', { class: 'note', style: { whiteSpace: 'pre-wrap' },
                        text: String(err && err.stack || err) }))));
      });
  }

  const io = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) initScene(e.target.id);
  }, { rootMargin: '500px 0px' });
  for (const id of Object.keys(sceneModules)) {
    const node = document.getElementById(id);
    if (node) io.observe(node);
  }

  // Lazy init is an optimisation, not a requirement, and IntersectionObserver
  // does not fire in a page the browser is not painting — a backgrounded or
  // occluded tab, a headless capture, print. Left to itself the app then sits
  // on "loading…" forever, which is indistinguishable from a broken build. So:
  // ?eager=1 (and the ?flat=1 QA switch) mount everything at once, and a short
  // safety net mounts anything the observer has not claimed by then.
  const q = new URLSearchParams(location.search);
  if (q.has('eager') || q.has('flat')) {
    for (const id of Object.keys(sceneModules)) initScene(id);
  } else {
    setTimeout(() => {
      if (inited.size === 0) {
        console.warn('[boot] IntersectionObserver never fired — mounting eagerly');
        for (const id of Object.keys(sceneModules)) initScene(id);
      }
    }, 2500);
  }

  // ---- reveals ----
  const rio = new IntersectionObserver((entries) => {
    for (const e of entries) if (e.isIntersecting) e.target.classList.add('in');
  }, { threshold: 0.12 });
  document.querySelectorAll('.reveal, .scene-head').forEach((n) => {
    n.classList.add('reveal');
    rio.observe(n);
  });

  // ---- topbar: progress, surface tint, active nav ----
  const topbar = document.getElementById('topbar');
  const hairEl = document.getElementById('progressHair');
  const sections = [...document.querySelectorAll('.scene')];
  const navLinks = [...document.querySelectorAll('[data-nav]')];
  const onScroll = () => {
    if (!topbar || !hairEl || !sections.length) return;
    const doc = document.documentElement;
    const p = doc.scrollTop / Math.max(1, doc.scrollHeight - doc.clientHeight);
    hairEl.style.width = `${(p * 100).toFixed(2)}%`;
    let current = sections[0];
    for (const s of sections) if (s.getBoundingClientRect().top <= 80) current = s;
    topbar.classList.toggle('on-dark', current.classList.contains('scene--dark'));
    topbar.classList.toggle('on-ledger', current.classList.contains('scene--ledger'));
    for (const a of navLinks) a.classList.toggle('active', a.hash === `#${current.id}`);
  };
  document.addEventListener('scroll', onScroll, { passive: true });
  onScroll();

  const footer = document.getElementById('footerProvenance');
  if (footer) {
    footer.textContent = data.ready
      ? `${data.players.players.length} players · ${data.videos.videos.length} videos · generated ${(data.players.generated || '').slice(0, 10)}`
      : 'pipeline output not present — run pipeline/run.py';
  }
}

// The hero shows the book's headline figures and a live pitch vignette.
function hero(data) {
  const figs = document.getElementById('heroFigures');
  const players = data.players.players;
  const vals = players.map((p) => p.valuation?.value_eur).filter((v) => v != null);
  const book = vals.reduce((a, b) => a + b, 0);
  const seconds = players.reduce((a, p) => a + (p.seconds || 0), 0);
  const items = [
    { k: 'Players priced', v: players.length ? String(players.length) : '—' },
    { k: 'Book value', v: vals.length ? fmt.eur(book) : '—' },
    { k: 'Footage measured', v: seconds ? fmt.dur(seconds) : '—' },
    { k: 'Matches ingested', v: String(data.videos.videos.length || 0) },
  ];
  clear(figs);
  for (const it of items) {
    figs.append(el('div', { class: 'hero-fig' },
      el('div', { class: 'v', text: it.v }),
      el('div', { class: 'k', text: it.k })));
  }

  const caption = document.getElementById('heroCaption');
  const vid = data.videos.videos[0];
  caption.textContent = vid
    ? `Source · SoccerNet Game State Reconstruction · ${vid.vid} · ${vid.source?.width}×${vid.source?.height} @ ${vid.source?.fps} fps`
    : 'No footage ingested yet — see pipeline/sources/soccernet.py';

  // Same argument shape as every other scene — hero.js destructures `bus` and
  // an init contract that is nearly-but-not-quite the same one is how a scene
  // acquires a silent `undefined` the day it starts listening.
  import('./scenes/hero.js')
    .then((m) => m.init({ data, mount: document.getElementById('heroViewer'), bus, fmt }))
    .catch((err) => console.error('[hero]', err));
}

boot().catch((err) => {
  console.error('boot failed', err);
  document.body.insertAdjacentHTML('beforeend',
    `<pre style="position:fixed;bottom:12px;left:12px;color:#A34A24;z-index:99">${err}</pre>`);
});
