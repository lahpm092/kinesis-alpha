// HERO — the vignette above the fold.
//
// A slow orbit over one corner of the darkroom pitch with a handful of pieces
// on it. It is deliberately a fragment: fog closes at ninety metres and the
// camera sits eleven metres up, so what you see is a penalty area and its
// approach, not a diagram of a football pitch. The full pitch belongs to the
// simulator; this is the establishing shot.
//
// The only measured quantity in it is the tempo. Where a profile carries a
// speed series, its piece is paced by that series — the piece moves at the
// metres per second the pipeline read off the footage, and the HUD prints the
// value it is moving at with a `measured` chip on it. The path itself is a
// chosen curve and carries no chip, because nobody measured it. When there is
// no book yet, the pieces stand in a formation and nothing pretends otherwise.
//
// Budget: this runs above the fold on every page load, so it pauses when it is
// off screen or the tab is hidden, caps the pixel ratio at 2, and shares one
// geometry per piece kind with the rest of the app.

import * as THREE from 'three';
import { createPitch, PITCH, MARKS } from '../sim/pitch.js';
import { loadPieces, makePiece, pieceForPosition } from '../sim/pieces.js';
import { T } from '../core/theme.js';
import { el, prov, clear } from '../core/ui.js';

// Where the camera looks: the left penalty area and its approach. Chosen so the
// orbit always has the D, the spot and a goal frame somewhere in shot.
// Radius and height are set together so the look axis sits ~30° below
// horizontal: at a 38° vertical field of view that puts the horizon off the top
// of the frame, and the shot is ground and pieces rather than ground and void.
const FOCUS = [MARKS.penaltyArea.depth + 4, PITCH.width / 2];
const ORBIT = { radius: 22, height: 13, period: 150, tilt: 1.2 };

// How many pieces. Six reads as a phase of play; twenty-two reads as a match,
// which is the simulator's job.
const MAX_PIECES = 6;

/** Stable 32-bit hash — the same player gets the same lane in every session. */
function hash(str) {
  let h = 0x811c9dc5;
  for (let i = 0; i < String(str).length; i++) {
    h ^= String(str).charCodeAt(i);
    h = Math.imul(h, 0x01000193) >>> 0;
  }
  return h;
}

/**
 * A closed lane for one piece, inside the visible fragment.
 *
 * An ellipse rather than anything cleverer because the exact arc-length
 * derivative is available in closed form: |dP/dθ| = hypot(a·sinθ, b·cosθ), so
 * advancing θ by v/|dP/dθ| per second makes the piece travel at exactly v
 * metres per second. That is what lets a measured speed drive the motion
 * instead of decorating it.
 */
function lane(seed, i) {
  const h = hash(seed);
  // Sized against what the camera can see: roughly 30 m of ground across the
  // frame at the focus, so a lane much wider than this walks the piece out of
  // shot and leaves the vignette empty.
  const a = 6 + ((h >>> 3) % 6);                  // 6..11 m
  const b = 4 + ((h >>> 11) % 4);                 // 4..7 m
  const rot = ((h >>> 17) % 360) * (Math.PI / 180);
  const spread = 8;
  const cx = FOCUS[0] + Math.cos((i / MAX_PIECES) * Math.PI * 2) * spread;
  const cy = FOCUS[1] + Math.sin((i / MAX_PIECES) * Math.PI * 2) * spread * 0.7;
  const dir = (h & 1) ? 1 : -1;
  return {
    at(theta) {
      const c = Math.cos(theta), s = Math.sin(theta);
      const x = a * c, y = b * s;
      return [cx + x * Math.cos(rot) - y * Math.sin(rot),
              cy + x * Math.sin(rot) + y * Math.cos(rot)];
    },
    // |dP/dθ| in metres per radian — rotation does not change a length.
    ds(theta) { return Math.hypot(a * Math.sin(theta), b * Math.cos(theta)) || 1; },
    dir,
  };
}

/** The speed series a profile carries, cleaned of nulls, in m/s. */
function speedSeries(p) {
  const s = p?.series?.speed;
  if (!Array.isArray(s)) return null;
  const vals = s.filter((v) => v != null && Number.isFinite(v) && v >= 0);
  return vals.length >= 4 ? vals : null;
}

/** The pieces to show: profiles first, then a plain formation. */
function cast(data) {
  const players = (data.players.players || []).slice();
  if (players.length) {
    // Prefer the profiles we have watched longest — those are the ones whose
    // series are dense enough to pace a piece convincingly.
    players.sort((a, b) => (b.seconds || 0) - (a.seconds || 0));
    return players.slice(0, MAX_PIECES).map((p, i) => ({
      id: p.id,
      label: p.label || p.id,
      kind: pieceForPosition(p.position, p.id),
      color: p.kit?.primary || null,
      side: i % 2 === 0 ? 'a' : 'b',
      speeds: speedSeries(p),
      vmax: p.sim?.v_max ?? p.metrics?.top_speed?.v ?? null,
      jersey: p.jersey != null ? String(p.jersey) : '',
    }));
  }
  // Idle formation. No measurement is implied and none is shown.
  return [
    { kind: 'king', side: 'b' }, { kind: 'rook', side: 'b' },
    { kind: 'rook', side: 'b' }, { kind: 'knight', side: 'a' },
    { kind: 'bishop', side: 'a' }, { kind: 'queen', side: 'a' },
  ].map((c, i) => ({ ...c, id: `idle-${i}`, label: '', speeds: null, vmax: null }));
}

/** Where an idle piece stands: a back four in front of the goal, two ahead. */
function idlePose(i) {
  const spots = [
    [4.5, PITCH.width / 2],
    [15, PITCH.width / 2 - 12], [15, PITCH.width / 2 - 4],
    [15, PITCH.width / 2 + 4], [15, PITCH.width / 2 + 12],
    [30, PITCH.width / 2],
  ];
  return spots[i % spots.length];
}

// ---------------------------------------------------------------------------

export async function init({ data, mount, bus, fmt }) {
  if (!mount) return null;

  const hudTL = document.getElementById('heroHudTL');
  const hudBR = document.getElementById('heroHudBR');

  let renderer;
  try {
    renderer = new THREE.WebGLRenderer({ antialias: true, powerPreference: 'low-power' });
  } catch (_) {
    // No WebGL is a normal state on a locked-down machine, not a failure of the
    // product; the section still has to say something true.
    if (hudTL) clear(hudTL).append(el('div', { text: 'WEBGL UNAVAILABLE' }));
    return null;
  }

  const canvas = renderer.domElement;
  canvas.style.display = 'block';
  mount.prepend(canvas);              // the HUD divs are absolute; they stay on top
  renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));

  const scene = new THREE.Scene();
  // The pitch module's own atmosphere is tuned for a 105 m establishing shot.
  // This is a 34 m orbit, so the fog is set here instead: close enough that the
  // far touchline is gone, far enough that the goal frame survives.
  // Near is set just inside the orbit radius so the subject stays crisp; far is
  // set so the far half of the pitch, 60 m out and beyond, is gone.
  scene.background = new THREE.Color(T.coal);
  scene.fog = new THREE.Fog(T.coal, 18, 85);

  const camera = new THREE.PerspectiveCamera(38, 16 / 9, 0.5, 400);
  const target = new THREE.Vector3(FOCUS[0], ORBIT.tilt, FOCUS[1]);

  const pitch = createPitch(scene, {
    atmosphere: false,          // set above, at this camera's scale
    showLabels: false,
    goals: true,
    lights: true,
    stripes: 6,
  });

  // The pitch rig lights the thirds of a 105 m pitch. This shot is 30 m across
  // one of them, so it gets a third pool of its own directly over the focus —
  // same colour and falloff as the rig's, just placed where the camera is.
  const key = new THREE.PointLight(T.amber2, 900, 0, 2);
  key.position.set(FOCUS[0], 18, FOCUS[1]);
  scene.add(key);

  // Geometry is shared app-wide; this awaits the GLB if it is there and falls
  // back to the lathed profiles if it is not. Either way it resolves.
  await loadPieces();

  const roster = cast(data);
  const live = roster.some((c) => c.speeds);
  const actors = roster.map((c, i) => {
    const piece = makePiece(c.kind, { color: c.color, side: c.side, label: c.jersey || '' });
    const l = lane(c.id, i);
    const start = (hash(c.id) % 628) / 100;
    const [x, y] = live && c.speeds ? l.at(start) : idlePose(i);
    piece.position.set(x, 0, y);
    if (!(live && c.speeds)) piece.setHeading(Math.PI / 2 * (c.side === 'a' ? -1 : 1));
    scene.add(piece);
    return {
      ...c, piece, lane: l, theta: start,
      cursor: (hash(c.id) >>> 5) % (c.speeds ? c.speeds.length : 1),
      v: 0,
    };
  });

  // ---- HUD ------------------------------------------------------------------
  // The provenance chip's paper colour is too dark against coal; the viewer is
  // a darkroom inside a paper scene, so the dark-surface token is applied
  // directly rather than by adding a class to a section this scene does not own.
  const darkChip = (src) => {
    const c = prov(src);
    c.style.color = src === 'measured' ? 'var(--up-2)'
      : src === 'derived' ? 'var(--amber-2)' : '#A99BD4';
    return c;
  };

  const tlLead = el('div', { text: '—' });
  const tlSpeed = el('div', { style: { marginTop: '3px' } });
  if (hudTL) clear(hudTL).append(tlLead, tlSpeed);

  const brOne = el('div');
  const brTwo = el('div', { style: { marginTop: '3px' } });
  if (hudBR) clear(hudBR).append(brOne, brTwo);

  const vids = data.videos.videos || [];
  const observed = (data.players.players || []).reduce((a, p) => a + (p.seconds || 0), 0);
  if (live) {
    brOne.append(
      el('span', { text: `${data.players.players.length} profiles · ${fmt.dur(observed)} observed  ` }),
      darkChip('measured'));
    brTwo.textContent = vids.length
      ? `${PITCH.length} × ${PITCH.width} m · ${vids[0].analysis?.fps ?? '—'} fps analysed`
      : `${PITCH.length} × ${PITCH.width} m`;
  } else {
    tlLead.textContent = 'NO FOOTAGE MEASURED';
    tlSpeed.textContent = 'IDLE FORMATION';
    brOne.textContent = 'RUN pipeline/run.py';
    brTwo.textContent = `${PITCH.length} × ${PITCH.width} m · to scale`;
  }

  // ---- loop -----------------------------------------------------------------
  let raf = 0, running = false, visible = true, focused = true;
  let last = 0, t = 0, hudAt = 0;

  const size = () => {
    const w = Math.max(1, mount.clientWidth);
    const h = Math.max(1, mount.clientHeight || Math.round(w * 9 / 16));
    camera.aspect = w / h;
    camera.updateProjectionMatrix();
    renderer.setSize(w, h, false);    // CSS owns the element's box, not three.js
  };
  size();

  function frame(now) {
    raf = requestAnimationFrame(frame);
    const dt = Math.min(0.05, last ? (now - last) / 1000 : 0.016);
    last = now;
    t += dt;

    // orbit
    const a = (t / ORBIT.period) * Math.PI * 2;
    camera.position.set(
      FOCUS[0] + Math.cos(a) * ORBIT.radius,
      ORBIT.height,
      FOCUS[1] + Math.sin(a) * ORBIT.radius);
    camera.lookAt(target);

    if (live) {
      for (const A of actors) {
        if (!A.speeds) continue;
        // Walk the decimated series at its own pace, looping. One sample per
        // ~0.25 s of wall clock keeps the tempo legible without the piece
        // twitching between adjacent samples.
        A.acc = (A.acc || 0) + dt;
        while (A.acc >= 0.25) { A.acc -= 0.25; A.cursor = (A.cursor + 1) % A.speeds.length; }
        // A measured speed, in metres per second, moving a piece at that speed.
        const v = A.speeds[A.cursor];
        A.v = v;
        const prev = A.lane.at(A.theta);
        A.theta += (A.lane.dir * v * dt) / A.lane.ds(A.theta);
        const [x, y] = A.lane.at(A.theta);
        A.piece.position.set(x, 0, y);
        // heading is atan2(dy, dx) in pitch coordinates; the piece negates it
        const dx = x - prev[0], dy = y - prev[1];
        if (dx || dy) A.piece.setHeading(Math.atan2(dy, dx));
      }

      if (now - hudAt > 200) {
        hudAt = now;
        const lead = actors.reduce((b, A) => (A.v > (b?.v ?? -1) ? A : b), null);
        if (lead) {
          tlLead.textContent = `${lead.label}`.toUpperCase();
          clear(tlSpeed).append(
            el('span', { text: `${lead.v.toFixed(2)} m/s  ` }),
            darkChip('measured'),
            lead.vmax != null
              ? el('span', { style: { opacity: 0.7 },
                             text: `  of ${lead.vmax.toFixed(2)} measured top` })
              : null);
        }
      }
    }

    renderer.render(scene, camera);
  }

  const start = () => {
    if (running || !visible || !focused) return;
    running = true;
    last = 0;
    raf = requestAnimationFrame(frame);
  };
  const stop = () => {
    if (!running) return;
    running = false;
    cancelAnimationFrame(raf);
  };

  // Off screen is the common case on this page: the hero scrolls away and stays
  // away. rAF is throttled but not stopped by the browser in that state, and a
  // three.js render is not free, so it is stopped here.
  const io = new IntersectionObserver((entries) => {
    visible = entries.some((e) => e.isIntersecting);
    visible ? start() : stop();
  }, { threshold: 0.01 });
  io.observe(mount);

  const onVis = () => {
    focused = document.visibilityState !== 'hidden';
    focused ? start() : stop();
  };
  document.addEventListener('visibilitychange', onVis);

  const ro = new ResizeObserver(() => { size(); if (!running) renderer.render(scene, camera); });
  ro.observe(mount);

  start();
  renderer.render(scene, camera);   // one frame even if we start off screen

  // ---- teardown -------------------------------------------------------------
  // Note what is NOT freed: pieces.js keeps one geometry per kind for the whole
  // app and the simulator borrows the same registry, so disposeShared() is not
  // called here. Each piece's own materials are.
  const dispose = () => {
    stop();
    io.disconnect();
    ro.disconnect();
    document.removeEventListener('visibilitychange', onVis);
    for (const A of actors) { scene.remove(A.piece); A.piece.dispose(); }
    scene.remove(key);
    key.dispose();
    pitch.dispose();
    renderer.dispose();
    canvas.remove();
  };

  return { dispose };
}
