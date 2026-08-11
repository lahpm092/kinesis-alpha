// Tiny event bus. Topics used across scenes:
//   'player'   (playerId | null)  — profile selection changed
//                emitted by: profiles, leaderboard, capital, simulator
//                heard by:   profiles, leaderboard, capital, simulator
//   'squad'    ({a: [ids], b: [ids]}) — simulator squad changed
//                emitted by: simulator      heard by: leaderboard
//   'assume'   (assumptions)      — a capital-model assumption moved
//                emitted by: capital        heard by: method
//   'valuation'(valuationById)    — the capital model recomputed
//                emitted by: capital        heard by: leaderboard
//
// Scenes are mounted lazily and in whatever order the reader scrolls, so a
// publisher regularly runs before its subscriber exists — Capital prices the
// book on init, and a Leaderboard mounted afterwards would otherwise show the
// artifact's numbers while Capital showed the live ones. The bus therefore
// retains the last payload per topic, and `on(topic, fn, {replay: true})`
// hands it to a late subscriber immediately. Retention is what makes the
// ordering irrelevant; replay is opt-in because a topic like 'player' means
// "the reader just did something", not "this is the state".
const listeners = new Map();
const retained = new Map();

export const bus = {
  on(topic, fn, { replay = false } = {}) {
    if (!listeners.has(topic)) listeners.set(topic, new Set());
    listeners.get(topic).add(fn);
    if (replay && retained.has(topic)) {
      try { fn(retained.get(topic)); } catch (e) { console.error(topic, e); }
    }
    return () => listeners.get(topic).delete(fn);
  },
  emit(topic, payload) {
    retained.set(topic, payload);
    const set = listeners.get(topic);
    if (set) for (const fn of [...set]) { try { fn(payload); } catch (e) { console.error(topic, e); } }
  },
  /** The last payload seen on a topic, or undefined. */
  last(topic) { return retained.get(topic); },
};
