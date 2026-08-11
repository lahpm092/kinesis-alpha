// A deterministic football match, in pure JavaScript.
//
// No three.js, no Rapier, no DOM, no clock, no Math.random. Given the same
// squads and the same seed, `step(1/60)` produces the same match every time —
// which is what lets the engine be tested in node, and what stops a dropped
// frame from changing a result.
//
// The point of the whole file is the line marked  ← MEASURED  : each one is a
// place where a number the pipeline measured off real footage changes what a
// player can do. Nothing here invents a performance number; it only spends the
// ones in `player.sim`.
//
// Units: metres, seconds, radians. Pitch x 0..L, y 0..W, origin at a corner.

import {
  DEFAULTS, LAWS, marks, inArea,
  checkOutOfPlay, offsideOffence, offsideLine, foulCheck, restartSpec,
  ownGoalLine, targetGoalLine,
} from './rules.js';
import {
  BALL, stepBall, spinFor, solveLaunch, scoringField, chooseAim,
  aimSigma, receptionP, passOptions, beatsBlocker, reachableBy,
} from './aiming.js';

// ---------------------------------------------------------------------------
// Deterministic PRNG — xorshift128, seeded through SplitMix32 so that seeds 1
// and 2 produce unrelated matches. Every stochastic decision in the engine
// draws from this one stream, in a fixed order.
// ---------------------------------------------------------------------------
export function makeRng(seed) {
  let a = (seed >>> 0) || 0x9e3779b9;
  const mix = () => {
    a = (a + 0x9e3779b9) | 0;
    let t = a ^ (a >>> 16);
    t = Math.imul(t, 0x21f0aaad);
    t ^= t >>> 15;
    t = Math.imul(t, 0x735a2d97);
    return (t ^ (t >>> 15)) >>> 0;
  };
  let x = mix(), y = mix(), z = mix(), w = mix();
  if ((x | y | z | w) === 0) w = 0x9e3779b9;

  const rng = () => {
    let t = x ^ (x << 11);
    t >>>= 0;
    t ^= t >>> 8;
    x = y; y = z; z = w;
    w = ((w ^ (w >>> 19)) ^ t) >>> 0;
    return w / 4294967296;
  };
  rng.range = (lo, hi) => lo + (hi - lo) * rng();
  rng.int = (n) => Math.floor(rng() * n) % n;
  // Box–Muller, both halves discarded but one: caching the spare would make the
  // stream depend on call history across resets.
  rng.gauss = () => {
    const u = Math.max(1e-12, rng());
    return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rng());
  };
  return rng;
}

// ---------------------------------------------------------------------------
// Tuning. These are the engine's own constants — the physics of a ball on
// grass and the tempo of decisions. Anything that describes a *player* comes
// from `player.sim` instead, never from here.
// ---------------------------------------------------------------------------
export const TUNING = {
  maxDt: 0.05,             // a backgrounded tab must not teleport the ball
  reach: 0.95,             // radius at which an outfield player can play the ball
  reachExpecting: 2.0,     // a player running onto a pass they were expecting
  reachBlocking: 1.5,      // a defender flinging himself in front of a shot
  keeperReach: 1.9,
  takeRate: 30,            // scales the per-second chance of controlling a ball
  looseClaim: 2.2,         // a ball sitting still this long is simply picked up

  duelRadius: 1.7,
  duelRate: 0.95,
  duelCooldown: 1.6,

  dribbleCap: 0.86,        // you cannot carry a ball at your own top speed
  turnMin: 2.2,            // rad/s at agility 0
  turnMax: 7.5,            // rad/s at agility 1

  // Two bodies cannot be in one place. Without this the pieces walk through
  // each other, which looks wrong and IS wrong: shielding, blocking a lane and
  // being physically beaten all stop existing. 0.34 m is a shoulder half-width
  // — two players touching stand 0.68 m apart, which is also what the pieces
  // in assets/blender/make_pieces.py measure across their base plus a margin.
  bodyRadius: 0.34,
  separationIters: 4,      // Gauss-Seidel passes; four converges in a crowd
  // A player already braced over the ball gives less ground than one running
  // past. This is the whole of "he held him off".
  massCarrier: 2.6,
  massKeeper: 1.8,
  massRestart: 6.0,        // the taker owns the spot until the ball is gone

  baseLoad: 0.012,         // metabolic cost of simply being on the pitch, per s
  recovery: 0.30,
  capacity: 2400,          // load units a full match's worth of work costs
  minStamina: 0.30,        // tired is not immobile

  passArriveSpeed: 4.2,
  // The ball's own constants live in sim/aiming.js, which is the one place
  // they may live: pipeline/stage06b fits measured flights with them, the
  // aiming model traces candidate shots through them, and this engine
  // integrates the live ball with them. `maxKick` is re-exported here only
  // because the restart code reads it.
  maxKick: BALL.maxKick,
  ballRoll: BALL.roll,

  shootRange: 32,
  shotGap: 2.2,            // seconds between shots, so rebounds are not spam
  // Shoot when the modelled conversion beats this. It is a probability of
  // SCORING, from sim/aiming.js — not the old xG proxy — so the bar is what a
  // player thinks is worth taking on rather than a shape-matched curve.
  shootP: 0.190,
  shootPClose: 0.110,      // inside 15 m you take a worse chance
  shootVsPass: 1.10,       // how much a good pass raises the bar for shooting
  shotSpeedBase: 19,       // m/s at the goalmouth, before the distance term
  shotSpeedPerM: 0.28,

  // A carrier commits to something roughly every second — the tempo that puts
  // a match near the ~1000 passes a real one has, rather than five times that.
  decideMin: 1.40, decideVar: 1.60,   // carrier's decision beat
  thinkMin: 0.18, thinkVar: 0.14,     // off-ball behaviour re-selection

  eventCap: 512,           // drainEvents() exists; the queue is capped anyway
  historyCap: 64,
  perPlayerCap: 96,
};

// 4-3-3, written attacking +x as fractions of the pitch. `push` is how far the
// slot moves along the attacking direction when the team has the ball vs when
// it does not; `lateral` is how much of the ball's sideways position the slot
// follows. Together they make the block shift and compress as one.
const SLOTS = [
  { role: 'keeper',      pos: [0.045, 0.500], want: 'GK', prio: 0, push: [1, 3],   lateral: 0.22 },
  { role: 'centre_back', pos: [0.170, 0.400], want: 'DF', prio: 1, push: [-3, 10], lateral: 0.30 },
  { role: 'centre_back', pos: [0.170, 0.600], want: 'DF', prio: 2, push: [-3, 10], lateral: 0.30 },
  { role: 'pivot',       pos: [0.330, 0.500], want: 'MF', prio: 3, push: [-2, 10], lateral: 0.40 },
  { role: 'striker',     pos: [0.680, 0.500], want: 'FW', prio: 4, push: [2, 14],  lateral: 0.34 },
  { role: 'full_back',   pos: [0.190, 0.095], want: 'DF', prio: 5, push: [-2, 16], lateral: 0.20 },
  { role: 'full_back',   pos: [0.190, 0.905], want: 'DF', prio: 6, push: [-2, 16], lateral: 0.20 },
  { role: 'centre_mid',  pos: [0.430, 0.310], want: 'MF', prio: 7, push: [-5, 13], lateral: 0.42 },
  { role: 'centre_mid',  pos: [0.430, 0.690], want: 'MF', prio: 8, push: [-5, 13], lateral: 0.42 },
  { role: 'winger',      pos: [0.620, 0.065], want: 'FW', prio: 9, push: [-6, 15],  lateral: 0.16 },
  { role: 'winger',      pos: [0.620, 0.935], want: 'FW', prio: 10, push: [-6, 15], lateral: 0.16 },
];

const SIM_KEYS = ['v_max', 'a_max', 'd_max', 'endurance', 'pass_acc', 'pass_range',
                  'control', 'vision', 'agility', 'press_resist'];
// Added by stage07's technique_block. A book written before that stage existed
// has none of them, and the engine will not invent a technique any more than it
// invents a top speed — but it also must not refuse to run an older artifact,
// so these are checked separately and defaulted to the measured POPULATION with
// a warning rather than to nothing.
const TECHNIQUE_KEYS = ['aim_sigma', 'loft_share', 'curve', 'receive'];
const TECHNIQUE_POPULATION = { aim_sigma: 0.077, loft_share: 0.39, curve: 0.42,
                               receive: 0.63 };

// A keeper's dive envelope, used to decide which parts of the goal are
// reachable. Not measured: SoccerNet's thirty-second clips contain no shots at
// all, so there is nothing here to fit. The numbers are a 1.2 m standing reach
// plus up to a metre more for the most agile, closing at 1.2–2.8 m/s, which
// puts the top corners of a goal outside the envelope of a shot struck from
// eighteen metres and inside it from thirty — which is what a shot chart says.
const KEEPER = { reach: 1.80, reachAgility: 1.10, speed: 2.2, speedAgility: 1.9 };

// The same apex bands stage06b classifies measured flights with, so "how
// often does the simulator loft it" and "how often did they loft it on the
// footage" are one question rather than two.
const APEX_GROUND = 0.45;
const APEX_DRIVEN = 1.80;
export const apexBand = (apex) =>
  (apex < APEX_GROUND ? 'ground' : apex < APEX_DRIVEN ? 'driven' : 'lofted');

const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const clamp01 = (v) => (v < 0 ? 0 : v > 1 ? 1 : v);
const dist2 = (ax, ay, bx, by) => Math.hypot(ax - bx, ay - by);
const wrapPi = (a) => {
  let r = a;
  while (r > Math.PI) r -= 2 * Math.PI;
  while (r < -Math.PI) r += 2 * Math.PI;
  return r;
};
const r3 = (v) => Math.round(v * 1000) / 1000;
const r2 = (v) => Math.round(v * 100) / 100;

const emptyTeamStats = () => ({
  possession: 50, passes: 0, passesCompleted: 0, passAccuracy: 0,
  shots: 0, shotsOnTarget: 0, xg: 0, goals: 0, saves: 0,
  corners: 0, throwIns: 0, goalKicks: 0, freeKicks: 0, penalties: 0,
  offsides: 0, fouls: 0, yellows: 0, reds: 0,
  tackles: 0, interceptions: 0, distance: 0,
});

const emptyPlayerStats = () => ({
  passes: 0, completed: 0, touches: 0, distance: 0, topSpeed: 0,
  shots: 0, goals: 0, assists: 0, tackles: 0, interceptions: 0,
  duels: 0, duelsWon: 0, offsides: 0, fouls: 0, saves: 0, minutes: 0,
});

export class Match {
  /**
   * @param {object} opts
   * @param {{a: object[], b: object[]}} opts.squads  SimPlayer profiles, 11 or fewer a side
   * @param {number} [opts.seed]
   * @param {[number,number]} [opts.pitch]
   * @param {object} [opts.ball]   BallAdapter (sim/physics.js). Null => the
   *                               engine integrates the ball itself, which is
   *                               the only configuration that is deterministic.
   * @param {object} [opts.rules]  overrides merged onto rules.js DEFAULTS
   */
  constructor(opts = {}) {
    const squads = opts.squads;
    if (!squads || !Array.isArray(squads.a) || !Array.isArray(squads.b))
      throw new Error('Match: opts.squads must be { a: SimPlayer[], b: SimPlayer[] }');
    if (!squads.a.length || !squads.b.length)
      throw new Error('Match: both sides need at least one player');

    this.pitch = opts.pitch ? [opts.pitch[0], opts.pitch[1]] : [105, 68];
    this.L = this.pitch[0];
    this.W = this.pitch[1];
    this.m = marks(this.pitch);
    this.rules = { ...DEFAULTS, ...(opts.rules || {}) };
    this.adapter = opts.ball || null;
    this.squads = { a: squads.a.slice(0, 11), b: squads.b.slice(0, 11) };
    for (const side of ['a', 'b'])
      for (const p of this.squads[side]) assertSim(p);

    this._sortBuf = [];
    this.reset(opts.seed ?? 1);
  }

  // -------------------------------------------------------------------------
  // Lifecycle
  // -------------------------------------------------------------------------
  reset(seed = this.seed) {
    this.seed = seed >>> 0;
    this.rng = makeRng(this.seed);
    this._events = [];
    this._history = [];
    this._discipline = Object.create(null);
    this._poss = { a: 0, b: 0 };
    this._prevBallP = [0, 0, LAWS.ballRadius];
    // See _updateBall: true whenever the engine has authored the ball's state
    // and an external ball has not been told about it yet.
    this._ballDirty = false;

    this.s = {
      t: 0,
      period: 1,
      periodClock: 0,
      phase: 'kickoff',
      restart: null,
      score: { a: 0, b: 0 },
      ball: {
        p: [this.L / 2, this.W / 2, LAWS.ballRadius],
        v: [0, 0, 0],
        curve: 0,          // lateral acceleration from sidespin, m/s^2
        ownerId: null,
        lastTouchId: null,
        lastTouchSide: null,
      },
      players: [],
      stats: { a: emptyTeamStats(), b: emptyTeamStats() },
      perPlayer: Object.create(null),
      // Extras beyond the contract, all read-only, all cheap: rules.js needs
      // them and the UI wants them.
      pitch: this.pitch,
      rules: this.rules,
      attackDir: { a: 1, b: -1 },
      discipline: this._discipline,
      recent: this._history,
      matchIndex: 0,
    };

    this._startMatch('a', 0);
  }

  /** A fresh match with the current squads, keeping the PRNG stream running —
   *  so a kiosk left running never stops and never repeats itself. Everyone
   *  sent off in the previous match is available again. */
  _startMatch(kickoffSide, matchIndex) {
    const s = this.s;
    s.t = 0;
    s.period = 1;
    s.periodClock = 0;
    s.score.a = 0;
    s.score.b = 0;
    s.stats.a = emptyTeamStats();
    s.stats.b = emptyTeamStats();
    s.matchIndex = matchIndex;
    this._poss.a = 0;
    this._poss.b = 0;
    for (const id of Object.keys(this._discipline)) delete this._discipline[id];
    s.players.length = 0;
    s.perPlayer = Object.create(null);
    for (const side of ['a', 'b']) this._buildSide(side, this.squads[side]);
    for (const p of s.players) s.perPlayer[p.id] = emptyPlayerStats();
    this._beginPeriod(1, kickoffSide);
  }

  _beginPeriod(period, kickoffSide) {
    const s = this.s;
    s.period = period;
    s.periodClock = 0;
    // Sides change ends at half time; odd periods have 'a' attacking +x.
    const flip = period % 2 === 1 ? 1 : -1;
    s.attackDir.a = flip;
    s.attackDir.b = -flip;
    this._formationReset();
    this._award(restartSpec({ type: 'kick_off', side: kickoffSide }, this.pitch,
                            { rules: this.rules, attackDir: s.attackDir }));
    this._kickoffSide = kickoffSide;
  }

  _buildSide(side, squad) {
    // Assign profiles to formation slots in slot-priority order, best affinity
    // first, so a short squad still fields a keeper and two centre-backs.
    const taken = new Set();
    const order = [...SLOTS].sort((u, v) => u.prio - v.prio);
    const n = Math.min(squad.length, SLOTS.length);
    for (let k = 0; k < n; k++) {
      const slot = order[k];
      let best = -1;
      let bestScore = -Infinity;
      for (let i = 0; i < squad.length; i++) {
        if (taken.has(i)) continue;
        const sc = affinity(squad[i], slot) * 100 - i; // index breaks ties stably
        if (sc > bestScore) { bestScore = sc; best = i; }
      }
      taken.add(best);
      const agent = this._makeAgent(side, squad[best], SLOTS.indexOf(slot));
      agent._roster = best;              // substitutions write back through this
      this.s.players.push(agent);
    }
  }

  _makeAgent(side, profile, slotIndex) {
    const slot = SLOTS[slotIndex];
    return {
      id: profile.id,
      side,
      label: profile.label || profile.id,
      position: profile.position || slot.want,
      role: slot.role,
      p: [0, 0],
      v: [0, 0],
      heading: 0,
      stamina: 1,
      hasBall: false,
      action: 'hold',
      sim: { ...profile.sim },
      profile,
      _slot: slotIndex,
      _speed: 0,
      _load: 0,
      _target: [0, 0],
      _urgency: 0.5,
      _think: 0,
      _decide: 0,
      _duelWait: 0,
      _markId: null,
      _onPitch: true,
    };
  }

  /** Everyone to their formation anchor, ball on the centre spot. */
  _formationReset() {
    const s = this.s;
    for (const a of s.players) {
      const [ax, ay] = this._anchor(a, true);
      a.p[0] = ax; a.p[1] = ay;
      a.v[0] = 0; a.v[1] = 0;
      a._speed = 0;
      a.heading = s.attackDir[a.side] > 0 ? 0 : Math.PI;
      a.hasBall = false;
      a.action = 'hold';
    }
    const b = s.ball;
    b.p[0] = this.L / 2; b.p[1] = this.W / 2; b.p[2] = LAWS.ballRadius;
    b.v[0] = 0; b.v[1] = 0; b.v[2] = 0;
    b.curve = 0;
    b.ownerId = null;
    this._clearIntent();
    this._prevBallP[0] = b.p[0];
    this._prevBallP[1] = b.p[1];
    this._prevBallP[2] = b.p[2];
  }

  substitute(side, outId, inPlayer) {
    assertSim(inPlayer);
    const a = this.s.players.find((q) => q.side === side && q.id === outId);
    if (!a) return false;
    if (this.s.ball.ownerId === outId) this.s.ball.ownerId = null;
    if (this.s.restart && this.s.restart.takerId === outId) this.s.restart.takerId = null;
    a.id = inPlayer.id;
    a.label = inPlayer.label || inPlayer.id;
    a.position = inPlayer.position || SLOTS[a._slot].want;
    a.sim = { ...inPlayer.sim };
    a.profile = inPlayer;
    a.stamina = 1;
    a._load = 0;                                   // a substitute comes on fresh
    if (a._roster != null) this.squads[side][a._roster] = inPlayer;
    this.s.perPlayer[a.id] = emptyPlayerStats();
    this._prunePerPlayer();
    return true;
  }

  get state() { return this.s; }

  drainEvents() {
    const out = this._events;
    this._events = [];
    return out;
  }

  // -------------------------------------------------------------------------
  // The step
  // -------------------------------------------------------------------------
  step(dt) {
    if (!(dt > 0)) return;
    if (dt > TUNING.maxDt) dt = TUNING.maxDt;
    const s = this.s;

    if (s.phase === 'half_time' || s.phase === 'full_time') {
      this._breakClock -= dt;
      this._prepare();
      for (const a of s.players) this._setTarget(a, ...this._anchor(a), 0.35, 'hold');
      this._movePlayers(dt);
      if (this._breakClock <= 0) this._afterBreak();
      return;
    }

    s.t += dt;
    s.periodClock += dt;

    this._prepare();
    this._think(dt);
    this._movePlayers(dt);
    this._updateBall(dt);
    if (this.s.phase !== 'half_time' && this.s.phase !== 'full_time') {
      this._contest(dt);
      this._restartTick(dt);
    }
    this._tallies(dt);
    this._periodTick();
    // _keeperSave, _contest and _restartTick all run after _updateBall and all
    // of them can strike the ball. Flush before returning, so the caller steps
    // an external ball that already knows about the save, the block or the
    // restart rather than one frame behind it.
    if (this._ballDirty && this.adapter) this._pushAdapter();
  }

  // Per-step caches. Recomputed once so the behaviour code can be O(1) per
  // lookup without allocating.
  _prepare() {
    const s = this.s;
    this._owner = s.ball.ownerId != null ? this._byId(s.ball.ownerId) : null;
    if (this._owner && !this._owner._onPitch) this._owner = null;
    for (const a of s.players) a.hasBall = this._owner === a;

    // How long the current carrier has held it. This is the only thing standing
    // between the match and an absorbing state: _carryDecide can, for a keeper
    // with no opponent inside 22 m and a pass candidate it then declines to
    // play, return to exactly the situation it started in — and _thinkKeeper's
    // carry target is the keeper's own angle-play position, so nothing moves
    // and nothing ever will. Measured before this guard: 1 seed in 6 froze
    // permanently within twenty minutes. A watchdog is the right shape of fix
    // because it does not depend on knowing which decision path failed.
    if (this._owner !== this._heldBy) {
      this._heldBy = this._owner;
      this._heldSince = s.t;
    }

    // Press ladder: who is nearest the ball on each side.
    for (const side of ['a', 'b']) {
      const buf = this._sortBuf;
      buf.length = 0;
      for (let i = 0; i < s.players.length; i++) {
        const a = s.players[i];
        if (a.side !== side || a.position === 'GK') continue;
        buf.push([dist2(a.p[0], a.p[1], s.ball.p[0], s.ball.p[1]), i]);
      }
      buf.sort((u, v) => u[0] - v[0] || u[1] - v[1]);
      for (let k = 0; k < buf.length; k++) s.players[buf[k][1]]._pressRank = k;
    }
    this._offside = {
      a: offsideLine(s, 'a', s.attackDir.a),
      b: offsideLine(s, 'b', s.attackDir.b),
    };
    this._assignMarks();
  }

  /**
   * Man-marking assignment, recomputed each step. Zonal defending alone lets
   * three defenders track the same runner while the striker stands free, which
   * is what turned the penalty area into a shooting gallery. The three
   * opponents nearest our goal get a dedicated marker; the rest of the block
   * keeps its shape.
   */
  _assignMarks() {
    const s = this.s;
    for (const a of s.players) a._markId = null;
    for (const side of ['a', 'b']) {
      const dir = s.attackDir[side];
      const gx = this.m.goalLineX[ownGoalLine(dir)];
      const threats = [];
      const markers = [];
      for (let i = 0; i < s.players.length; i++) {
        const q = s.players[i];
        if (!q._onPitch || q.position === 'GK') continue;
        if (q.side === side) {
          if (q.role === 'centre_back' || q.role === 'full_back' || q.role === 'pivot')
            markers.push(q);
        } else {
          threats.push([Math.abs(q.p[0] - gx), i, q]);
        }
      }
      threats.sort((u, v) => u[0] - v[0] || u[1] - v[1]);
      const used = new Set();
      for (let k = 0; k < Math.min(3, threats.length); k++) {
        const t = threats[k][2];
        let pick = null;
        let pickD = Infinity;
        for (const mk of markers) {
          if (used.has(mk)) continue;
          const d = dist2(mk.p[0], mk.p[1], t.p[0], t.p[1]);
          if (d < pickD) { pickD = d; pick = mk; }
        }
        if (!pick) break;
        used.add(pick);
        pick._markId = t.id;
      }
    }
  }

  // -------------------------------------------------------------------------
  // Behaviour selection — one of chase / press / mark / hold / support / run /
  // carry / receive / restart / retreat / keep, chosen from the phase, the
  // player's tactical duty and where the ball is.
  // -------------------------------------------------------------------------
  _think(dt) {
    const s = this.s;
    for (const a of s.players) {
      a._think -= dt;
      a._duelWait = Math.max(0, a._duelWait - dt);
      if (a._think > 0 && a.action !== 'carry') continue;
      a._think = TUNING.thinkMin + this.rng() * TUNING.thinkVar;
      if (s.phase !== 'open') this._thinkRestart(a);
      else if (a.position === 'GK') this._thinkKeeper(a);
      else this._thinkOpen(a);
    }
    if (this._owner && s.phase === 'open') this._carryDecide(this._owner, dt);
  }

  _thinkOpen(a) {
    const s = this.s;
    const b = s.ball;
    const dir = s.attackDir[a.side];
    const [ax, ay] = this._anchor(a);

    if (a.hasBall) {
      const drive = this._bestDrive(a);
      // Never drive at the line itself: you shoot from the six-yard box, you
      // do not walk the ball into the net.
      const cx = clamp(a.p[0] + drive[0] * 8, 2.5, this.L - 2.5);
      const cy2 = clamp(a.p[1] + drive[1] * 8, 1.5, this.W - 1.5);
      this._setTarget(a, cx, cy2, 0.82, 'carry');
      // In the area you decide now, not on the next beat — otherwise a carrier
      // simply walks the ball over the line.
      const gx = this.m.goalLineX[targetGoalLine(dir)];
      if (dist2(a.p[0], a.p[1], gx, this.W / 2) < 15) a._decide = Math.min(a._decide, 0.35);
      return;
    }

    const intent = this._intent;
    if (intent && intent.toId === a.id && b.ownerId == null) {
      // Running onto a pass: meet the ball where it was meant to arrive.
      const aim = intent.expect || intent.target;
      this._setTarget(a, aim[0], aim[1], 0.95, 'receive');
      return;
    }

    // Who the ball belongs to for the purposes of shape. A ball in flight is
    // still the passing side's until somebody else takes it — without this the
    // whole defence switched off between every pass.
    const possSide = this._owner ? this._owner.side : b.lastTouchSide;
    const mine = possSide === a.side;
    const theirs = possSide != null && possSide !== a.side;

    if (!this._owner && a._pressRank <= 1) {
      // Loose ball: the two nearest go for it.
      const q = this._interceptPoint(a);
      this._setTarget(a, q[0], q[1], 0.95, 'chase');
      return;
    }

    if (theirs) {
      const holder = this._owner;
      if (holder && this._keeperInControl(holder)) {
        const area = this.m.penaltyArea[ownGoalLine(s.attackDir[holder.side])];
        if (inArea(a.p, area)) {
          // Step out of the area and wait for the distribution.
          const outX = Math.abs(a.p[0] - area.x0) < Math.abs(a.p[0] - area.x1)
            ? area.x0 - 1.5 : area.x1 + 1.5;
          this._setTarget(a, clamp(outX, 1.5, this.L - 1.5), a.p[1], 0.7, 'retreat');
          return;
        }
      }
      if (holder && a._pressRank === 0) {
        // Press the carrier from the goal side, not from behind.
        this._setTarget(a, holder.p[0] - dir * 0.7, holder.p[1], 0.85, 'press');
        return;
      }
      if (a._pressRank === 1) {
        const q = this._interceptPoint(a);
        this._setTarget(a, q[0], q[1], 0.88, 'chase');
        return;
      }
      // Inside the last 25 m a defender near the ball closes it down rather
      // than holding a mark: nobody stands and watches a shot being lined up.
      const ownGx = this.m.goalLineX[ownGoalLine(dir)];
      if (holder && Math.abs(holder.p[0] - ownGx) < 25 && a._pressRank <= 3 &&
          dist2(a.p[0], a.p[1], holder.p[0], holder.p[1]) < 11) {
        this._setTarget(a, holder.p[0] - dir * 0.7, holder.p[1], 0.92, 'press');
        return;
      }
      // Defenders take the man they were assigned in _assignMarks, goal side
      // of them; the rest of the block holds its shape.
      if (a._markId) {
        const mk = this._byId(a._markId);
        if (mk) {
          this._setTarget(a, mk.p[0] - dir * 1.7, mk.p[1], 0.50, 'mark');
          return;
        }
      }
    } else if (mine) {
      // Forwards run the shoulder of the last defender; the line is where
      // rules.js says it is, so runs stay onside more often than not — and
      // when they do not, Law 11 catches them.
      const line = this._offside[a.side];
      if ((a.role === 'striker' || a.role === 'winger') && line != null &&
          (b.p[0] - a.p[0]) * dir > -6 && this.rng() < 0.55) {
        const adv = (x) => x * dir;
        // On the shoulder of the last defender — and sometimes half a stride
        // beyond it, which is what Law 11 is for.
        const target = adv(line) - 1.1 + this.rng() * 3.0;
        const tx = target * dir;
        this._setTarget(a, tx, ay + (this.rng() - 0.5) * 6, 0.85, 'run');
        return;
      }
      // Support: show for the ball, away from the nearest opponent.
      const near = this._nearestOpponent(a);
      let sx = ax, sy = ay;
      if (near && near.d < 6) {
        sx += (a.p[0] - near.q.p[0]) * 0.8;
        sy += (a.p[1] - near.q.p[1]) * 0.8;
      }
      this._setTarget(a, sx, sy, 0.40, 'support');
      return;
    }

    this._setTarget(a, ax, ay, 0.26, 'hold');
  }

  _thinkKeeper(a) {
    const s = this.s;
    const b = s.ball;
    const dir = s.attackDir[a.side];
    const gx = this.m.goalLineX[ownGoalLine(dir)];
    const cy = this.W / 2;
    const away = Math.abs(b.p[0] - gx);
    // Off the line in proportion to how far away the ball is — a sweeper
    // keeper, capped so they are never caught in midfield.
    const depth = clamp(1.2 + away * 0.14, 1.2, a.hasBall ? 8 : 13);
    // Angle play: stand on the line from the ball to the middle of the goal,
    // not merely level with it, so a shot to either corner is the same length
    // of dive.
    const ux = gx - b.p[0];
    const uy = cy - b.p[1];
    const ul = Math.hypot(ux, uy) || 1;
    const tx = gx - (ux / ul) * depth;
    const ty = clamp(cy - (uy / ul) * depth, cy - 5.2, cy + 5.2);
    if (a.hasBall) {
      this._setTarget(a, tx, ty, 0.5, 'carry');
      return;
    }
    const claim = away < LAWS.penaltyAreaDepth &&
                  dist2(a.p[0], a.p[1], b.p[0], b.p[1]) < 9 && b.ownerId == null;
    if (claim) {
      const q = this._interceptPoint(a);
      this._setTarget(a, q[0], q[1], 0.95, 'chase');
      return;
    }
    // An opponent carrying the ball into the area gets closed down. A keeper
    // who stays on their line lets people walk the ball in.
    const carrier = this._owner;
    if (carrier && carrier.side !== a.side &&
        dist2(carrier.p[0], carrier.p[1], gx, cy) < LAWS.penaltyAreaDepth) {
      this._setTarget(a, carrier.p[0], carrier.p[1], 1.0, 'press');
      return;
    }
    this._setTarget(a, tx, ty, 0.45, 'keep');
  }

  _thinkRestart(a) {
    const s = this.s;
    const r = s.restart;
    const spec = this._spec;
    if (!r || !spec) { const [ax, ay] = this._anchor(a); this._setTarget(a, ax, ay, 0.35, 'hold'); return; }
    const spot = r.spot;

    if (a.id === r.takerId) {
      // Stand at the ball, a step behind it relative to the pitch centre.
      const inx = Math.sign(this.L / 2 - spot[0]) * 0.6;
      const iny = Math.sign(this.W / 2 - spot[1]) * 0.6;
      this._setTarget(a, spot[0] - inx * 0.6, spot[1] - iny * 0.6, 0.85, 'restart');
      return;
    }

    if (a.side !== r.side) {
      // Retreat: outside the required distance, and out of any keep-out area.
      let tx = a.p[0], ty = a.p[1];
      const d = dist2(tx, ty, spot[0], spot[1]);
      const need = spec.minOpponentDistance + 0.7;
      if (d < need) {
        const ux = d > 1e-3 ? (tx - spot[0]) / d : 1;
        const uy = d > 1e-3 ? (ty - spot[1]) / d : 0;
        tx = spot[0] + ux * need;
        ty = spot[1] + uy * need;
      }
      if (spec.keepOut && inArea([tx, ty], spec.keepOut)) {
        // Push out of the penalty area the short way.
        const dirOut = Math.abs(tx - spec.keepOut.x0) < Math.abs(tx - spec.keepOut.x1)
          ? spec.keepOut.x0 - 0.8 : spec.keepOut.x1 + 0.8;
        tx = clamp(dirOut, 0.5, this.L - 0.5);
      }
      if (spec.behindBall) {
        const dir = s.attackDir[r.side];
        const behind = spot[0] - dir * 1.0;
        if ((tx - behind) * dir > 0) tx = behind;
      }
      this._setTarget(a, clamp(tx, 0.5, this.L - 0.5), clamp(ty, 0.5, this.W - 0.5), 0.45, 'retreat');
      return;
    }

    // Team-mates of the taker: offer for a corner in the box, otherwise show
    // short from the formation anchor.
    if (r.type === 'corner' && a.position !== 'GK') {
      const dir = s.attackDir[a.side];
      const gx = this.m.goalLineX[targetGoalLine(dir)];
      const k = a._slot;
      const bx = gx + (gx === 0 ? 1 : -1) * (5 + (k % 4) * 2.6);
      const by = this.W / 2 + ((k % 5) - 2) * 3.4;
      this._setTarget(a, bx, by, 0.7, 'support');
      return;
    }
    const [ax, ay] = this._anchor(a);
    const ux = spot[0] - ax, uy = spot[1] - ay;
    const d = Math.hypot(ux, uy) || 1;
    const pull = clamp(1 - 12 / d, 0, 1);
    this._setTarget(a, ax + ux * pull * 0.5, ay + uy * pull * 0.5, 0.6, 'support');
  }

  // -------------------------------------------------------------------------
  // Movement. Everything a body can do is bounded here by a measured number.
  // -------------------------------------------------------------------------
  _movePlayers(dt) {
    const s = this.s;
    for (const a of s.players) {
      const sim = a.sim;

      // ← MEASURED  work rate integrates (v / v_max)²: the same absolute speed
      // costs a fast player less. `capacity` is how much work a full match is.
      const rel = a._speed / sim.v_max;
      a._load += (rel * rel + TUNING.baseLoad) * dt
               - TUNING.recovery * Math.max(0, 0.22 - rel) * dt;
      if (a._load < 0) a._load = 0;
      a.stamina = clamp(1 - a._load / TUNING.capacity, TUNING.minStamina, 1);

      // ← MEASURED  v_max is the top speed off the footage; `endurance` is the
      // fraction of it still available when stamina is gone, so this line is
      // the whole of "he fades in the last twenty minutes".
      const vcap = sim.v_max * (sim.endurance + (1 - sim.endurance) * a.stamina);

      const dx = a._target[0] - a.p[0];
      const dy = a._target[1] - a.p[1];
      const d = Math.hypot(dx, dy);

      // ← MEASURED  d_max (braking ceiling) also sets how fast you may approach
      // a target without overshooting it.
      const arrive = Math.sqrt(Math.max(0, 2 * sim.d_max * Math.max(0, d - 0.2)));
      // Urgency is a floor, not a ceiling: a player near their position jogs,
      // one caught 20 m out of it sprints back.
      const urg = a._urgency + clamp((d - 10) / 30, 0, 1) * (1 - a._urgency);
      let want = d < 1.2 ? 0 : Math.min(vcap * urg, arrive);   // settle, do not jitter
      // ← MEASURED  control caps carrying speed: a poor first touch cannot run
      // with the ball at top speed.
      if (a.hasBall) want = Math.min(want, vcap * TUNING.dribbleCap * (0.72 + 0.28 * a.sim.control));

      const wantHeading = d > 1e-4 ? Math.atan2(dy, dx) : a.heading;
      // ← MEASURED  agility sets the turn-rate ceiling, and turning is harder
      // the faster you are already going.
      const turn = (TUNING.turnMin + sim.agility * (TUNING.turnMax - TUNING.turnMin))
                 * (0.35 + 0.65 * (1 - Math.min(1, rel)));
      const dh = clamp(wrapPi(wantHeading - a.heading), -turn * dt, turn * dt);
      a.heading = wrapPi(a.heading + dh);

      // You cannot sprint sideways: hold only the speed your heading supports.
      const align = Math.cos(wrapPi(wantHeading - a.heading));
      want *= Math.max(0.2, align);

      // ← MEASURED  a_max is the acceleration ceiling, scaled by stamina;
      // d_max is the braking ceiling.
      if (want > a._speed) a._speed = Math.min(want, a._speed + sim.a_max * a.stamina * dt);
      else a._speed = Math.max(want, a._speed - sim.d_max * dt);
      if (a._speed > vcap) a._speed = vcap;
      if (a._speed < 0) a._speed = 0;

      a.v[0] = Math.cos(a.heading) * a._speed;
      a.v[1] = Math.sin(a.heading) * a._speed;
      a.p[0] += a.v[0] * dt;
      a.p[1] += a.v[1] * dt;

      // Players may step over the line; the restart taker may go further.
      const pad = (this.s.restart && this.s.restart.takerId === a.id) ? 3.0 : 1.0;
      a.p[0] = clamp(a.p[0], -pad, this.L + pad);
      a.p[1] = clamp(a.p[1], -pad, this.W + pad);

      const st = s.perPlayer[a.id];
      if (st) {
        st.distance += a._speed * dt;
        st.minutes += dt / 60;
        if (a._speed > st.topSpeed) st.topSpeed = a._speed;
      }
      s.stats[a.side].distance += a._speed * dt;
    }
    this._separate(dt);
  }

  /**
   * Positional collision between players.
   *
   * Gauss-Seidel over the overlapping pairs, in a fixed order, so it stays
   * deterministic: the same seed gives the same shove. Corrections are
   * positional only — a player who has been pushed does not acquire velocity
   * from it, because their speed is bounded by numbers measured off footage
   * and a collision has no business adding to them. What it does do is bleed
   * the component of their own velocity that is driving them into the other
   * body, which is what stops two players grinding against each other forever.
   */
  _separate(dt) {
    const s = this.s;
    const P = s.players;
    const n = P.length;
    if (n < 2) return;
    const R2 = TUNING.bodyRadius * 2;
    const restartTaker = s.restart ? s.restart.takerId : null;

    const mass = (a) => (a.id === restartTaker ? TUNING.massRestart
                       : a.hasBall ? TUNING.massCarrier
                       : a.position === 'GK' ? TUNING.massKeeper : 1);

    for (let pass = 0; pass < TUNING.separationIters; pass++) {
      let moved = false;
      for (let i = 0; i < n; i++) {
        const a = P[i];
        if (!a._onPitch) continue;
        for (let j = i + 1; j < n; j++) {
          const b = P[j];
          if (!b._onPitch) continue;
          let dx = b.p[0] - a.p[0];
          let dy = b.p[1] - a.p[1];
          let d = Math.hypot(dx, dy);
          if (d >= R2) continue;
          if (d < 1e-4) {
            // Exactly coincident: separate along a stable axis rather than a
            // random one, or the result depends on floating-point noise.
            dx = (i < j) ? -1 : 1; dy = 0; d = 1;
          }
          const push = (R2 - d);
          const ux = dx / d;
          const uy = dy / d;
          const ma = mass(a);
          const mb = mass(b);
          const wa = mb / (ma + mb);
          const wb = ma / (ma + mb);
          a.p[0] -= ux * push * wa; a.p[1] -= uy * push * wa;
          b.p[0] += ux * push * wb; b.p[1] += uy * push * wb;
          moved = true;
          if (pass === 0) {
            // Kill only the closing part of each velocity, and only on the
            // first pass, so a player running past a crowd is slowed rather
            // than stopped.
            const closing = (b.v[0] - a.v[0]) * ux + (b.v[1] - a.v[1]) * uy;
            if (closing < 0) {
              const k = -closing * 0.5;
              a._speed = Math.max(0, a._speed - k * wa);
              b._speed = Math.max(0, b._speed - k * wb);
            }
          }
        }
      }
      if (!moved) break;
    }

    // A shove must not put anybody off the pitch, and must not push the
    // keeper through his own goal line.
    for (const a of P) {
      const pad = (a.id === restartTaker) ? 3.0 : 1.0;
      a.p[0] = clamp(a.p[0], -pad, this.L + pad);
      a.p[1] = clamp(a.p[1], -pad, this.W + pad);
    }
  }

  // -------------------------------------------------------------------------
  // The ball: carried, or integrated, then judged against Law 9 / Law 10.
  // -------------------------------------------------------------------------
  _updateBall(dt) {
    const s = this.s;
    const b = s.ball;
    const R = LAWS.ballRadius;
    this._prevBallP[0] = b.p[0];
    this._prevBallP[1] = b.p[1];
    this._prevBallP[2] = b.p[2];

    if (s.phase !== 'open' && s.restart) {
      // Dead ball sits on the spot until it is taken.
      b.p[0] = s.restart.spot[0];
      b.p[1] = s.restart.spot[1];
      b.p[2] = R;
      b.v[0] = 0; b.v[1] = 0; b.v[2] = 0;
      b.curve = 0;
      this._pushAdapter();
      return;
    }

    if (this._owner) {
      // Carried: the ball sits a stride in front of the carrier.
      const c = this._owner;
      b.p[0] = c.p[0] + Math.cos(c.heading) * 0.55;
      b.p[1] = c.p[1] + Math.sin(c.heading) * 0.55;
      b.p[2] = R;
      b.v[0] = c.v[0]; b.v[1] = c.v[1]; b.v[2] = 0;
      b.curve = 0;
      this._pushAdapter();
    } else if (this.adapter && this._ballDirty) {
      // The engine has just struck the ball — a pass, a shot, a clearance, a
      // restart. _think runs *before* this method, so reading the adapter here
      // would overwrite the kick with the rigid body still sitting at the
      // carrier's feet, and every open-play pass in the match would be
      // swallowed. Measured: 22 passes and a 521 s dead ball over ten minutes,
      // against 125 passes on the engine's own ball. The engine wrote it, so
      // the engine pushes it.
      this._pushAdapter();
    } else if (this.adapter) {
      // An external rigid-body ball is authoritative while it is free and
      // nobody has kicked it. This is the one path that is not
      // bit-deterministic; the caller opts into it.
      const p = this.adapter.p, v = this.adapter.v;
      b.p[0] = p[0] ?? p.x; b.p[1] = p[1] ?? p.z; b.p[2] = p[2] ?? p.y;
      b.v[0] = v[0] ?? v.x; b.v[1] = v[1] ?? v.z; b.v[2] = v[2] ?? v.y;
    } else {
      // The shared ball model — the same integrator sim/aiming.js traces
      // candidate shots through and pipeline/stage06b fits measured flights
      // with. A second copy here is a second physics, and the two would drift.
      stepBall(b.p, b.v, b.curve || 0, dt);
      this._pushAdapter();
    }

    if (s.phase !== 'open') return;

    // A shot on its way in gets one attempt from the keeper, judged where it
    // will cross the goal line rather than where the ball is now.
    this._keeperSave(dt);

    const out = checkOutOfPlay(b, { p: this._prevBallP }, this.pitch, { attackDir: s.attackDir });
    if (!out) return;

    if (out.type === 'goal') { this._goal(out); return; }

    const kind = out.type === 'throw_in' ? 'out_touchline' : 'out_goalline';
    this._emit(kind, {
      side: b.lastTouchSide, playerId: b.lastTouchId,
      at: [out.at[0], out.at[1]],
      detail: { restart: out.type, awardedTo: out.side },
    });
    // A pass that runs out of play never arrived.
    this._settlePass(null);
    this._clearOffsideFlag();
    this._award(restartSpec(out, this.pitch, { rules: this.rules, attackDir: s.attackDir }));
  }

  _keeperSave(dt) {
    const s = this.s;
    const b = s.ball;
    const it = this._intent;
    if (!it || it.kind !== 'shot' || it.saveTried || b.ownerId != null) return;
    const defSide = it.side === 'a' ? 'b' : 'a';
    const gk = s.players.find((q) => q.side === defSide && q.position === 'GK');
    if (!gk) return;
    const dir = s.attackDir[defSide];
    const gx = this.m.goalLineX[ownGoalLine(dir)];
    const vx = b.v[0];
    if (Math.abs(vx) < 1e-3) return;
    const tCross = (gx - b.p[0]) / vx;
    if (!(tCross > 0) || tCross > 0.14) return;      // judged at the line

    const yc = b.p[1] + b.v[1] * tCross;
    const zc = b.p[2] + b.v[2] * tCross - 0.5 * 9.81 * tCross * tCross;
    it.saveTried = true;
    // Off target: no attempt to make. The shot was already logged when it was
    // struck; the out_goalline event that follows says where it went.
    if (Math.abs(yc - this.W / 2) > LAWS.goalWidth / 2 + 0.4 || zc > LAWS.goalHeight + 0.4) return;
    s.stats[it.side].shotsOnTarget += 1;
    // The save is judged with the SAME arithmetic the scoring field used to
    // predict it. It had its own reach formula before, and the two disagreed:
    // the field expected 3.3 goals from a set of shots that produced 6.7, so a
    // striker's published conversion was not the conversion they got. One model
    // or the outcome means nothing.
    //
    // ← MEASURED  agility sets how much of the goal a dive covers and how fast
    // the rest of it can be closed; the flight time decides how much of that is
    // usable, which is why a penalty gives them almost none of it.
    const flight = Math.max(0.12, it.flight || 0.5);
    const envelope = reachableBy({
      reach: KEEPER.reach + KEEPER.reachAgility * gk.sim.agility,
      speed: KEEPER.speed + KEEPER.speedAgility * gk.sim.agility,
    }, flight);
    const gap = Math.hypot(gx - gk.p[0], yc - gk.p[1]) - envelope;
    // ← MEASURED  control decides whether the save is held or spilled, and how
    // much of a marginal one is got to at all.
    const p = (1 - beatsBlocker(gap)) * (0.72 + 0.28 * gk.sim.control);
    if (this.rng() >= p) return;

    // The save is made: from here every branch writes the ball itself, so an
    // external ball has to be told rather than read.
    this._ballDirty = true;
    const st = s.perPlayer[gk.id];
    if (st) st.saves += 1;
    s.stats[defSide].saves += 1;
    this._emit('save', { side: defSide, playerId: gk.id, at: [r2(gk.p[0]), r2(gk.p[1])],
                         detail: { shooterId: it.fromId } });
    b.lastTouchId = gk.id;
    b.lastTouchSide = defSide;
    if (this.rng() < 0.35 * gk.sim.control) {
      b.ownerId = gk.id;
      b.v[0] = 0; b.v[1] = 0; b.v[2] = 0;
      gk._decide = 1.2;
      this._settlePass(gk);
      this._clearIntent();
    } else if (this.rng() < 0.5) {
      // Tipped behind: the corner is the price of the save.
      b.v[0] = (gx === 0 ? -1 : 1) * (4 + this.rng() * 4);
      b.v[1] = (this.rng() - 0.5) * 6;
      b.v[2] = 2.5;
      this._settlePass(null);
      this._clearIntent();
      return;
    } else {
      // Parried away from the middle.
      const away = gx === 0 ? 1 : -1;
      b.v[0] = away * (5 + this.rng() * 5);
      b.v[1] = (this.rng() - 0.5) * 12;
      b.v[2] = 2 + this.rng() * 3;
      this._settlePass(null);
      this._clearIntent();
    }
  }

  _goal(out) {
    const s = this.s;
    const it = this._intent;
    const scorer = it && it.fromSide === out.side ? it.fromId : s.ball.lastTouchId;
    s.score[out.side] += 1;                       // the only place a score changes
    s.stats[out.side].goals += 1;
    if (it && it.kind === 'shot' && !it.saveTried) s.stats[out.side].shotsOnTarget += 1;
    const st = s.perPlayer[scorer];
    if (st) st.goals += 1;
    if (it && it.assistId && it.assistId !== scorer) {
      const ast = s.perPlayer[it.assistId];
      if (ast) ast.assists += 1;
    }
    this._emit('goal', {
      side: out.side, playerId: scorer,
      at: [r2(out.at[0]), r2(out.at[1])],
      detail: { score: `${s.score.a}-${s.score.b}`, xg: it ? it.xg ?? null : null,
                assistId: it ? it.assistId ?? null : null },
    });
    this._settlePass(null);
    this._clearOffsideFlag();
    this._clearIntent();

    const conceding = out.side === 'a' ? 'b' : 'a';
    this._pendingKickoff = conceding;
    s.phase = 'goal';
    s.restart = {
      type: 'kick_off', side: conceding, spot: [...this.m.centre],
      takerId: null, readyAt: s.t + this.rules.goalCelebration,
    };
    this._spec = null;
    const b = s.ball;
    b.ownerId = null;
    b.v[0] = 0; b.v[1] = 0; b.v[2] = 0;
    b.curve = 0;
  }

  // -------------------------------------------------------------------------
  // Contested balls, receptions, interceptions.
  // -------------------------------------------------------------------------
  _contest(dt) {
    const s = this.s;
    if (s.phase !== 'open') return;
    const b = s.ball;

    if (b.ownerId == null) {
      this._looseFor = (this._looseFor || 0) + dt;
      const speed = Math.hypot(b.v[0], b.v[1]);
      let claimer = null;
      let claimD = Infinity;
      for (const a of s.players) {
        if (!a._onPitch) continue;
        if (this._intent && this._intent.noPickupId === a.id && this._intent.age < 0.25) continue;
        const target = this._intent && this._intent.toId === a.id;
        // A defender in his own box throws his body at a shot.
        const blocking = this._intent && this._intent.kind === 'shot' &&
          this._intent.side !== a.side && a.position !== 'GK' &&
          inArea(a.p, this.m.penaltyArea[ownGoalLine(s.attackDir[a.side])]);
        const d = dist2(a.p[0], a.p[1], b.p[0], b.p[1]);
        const reach = target ? TUNING.reachExpecting
                    : a.position === 'GK' ? TUNING.keeperReach
                    : blocking ? TUNING.reachBlocking : TUNING.reach;
        if (d > reach || b.p[2] > 2.2) continue;
        if (d < claimD) { claimD = d; claimer = a; }
      }

      // Loose-ball watchdog. A player's steering brakes to a stop a little
      // short of its target, and that stopping distance can exceed TUNING.reach
      // — measured, three players parked 1.2 m from a dead ball, all in
      // 'chase', none of them able to claim it, and the match never restarted.
      // Nobody stands over a stationary ball for four seconds, so after that we
      // give it to whoever is nearest, reach or no reach. This is the guarantee
      // that open play cannot deadlock; without it "simulate indefinitely" is
      // not true.
      if (!claimer && speed < 0.35 && this._looseFor > 4.0 && b.p[2] < 2.2) {
        let best = null, bestD = Infinity;
        for (const a of s.players) {
          if (!a._onPitch) continue;
          const d = dist2(a.p[0], a.p[1], b.p[0], b.p[1]);
          if (d < bestD) { bestD = d; best = a; }
        }
        if (best && bestD < 6.0) {
          this._emit('loose_ball', {
            side: best.side, playerId: best.id,
            at: [r2(b.p[0]), r2(b.p[1])],
            detail: { seconds: r2(this._looseFor), distance: r2(bestD) },
          });
          this._gain(best, true);
          this._looseFor = 0;
          return;
        }
      }
      if (claimer && this._intent && this._intent.kind === 'shot' &&
          claimer.side !== this._intent.side &&
          inArea(claimer.p, this.m.penaltyArea[ownGoalLine(s.attackDir[claimer.side])]) &&
          this.rng() < 0.55) {
        // Blocked, and it goes behind. Credit the keeper with the save.
        if (claimer.position === 'GK') {
          s.stats[this._intent.side].shotsOnTarget += 1;
          s.stats[claimer.side].saves += 1;
          const gst = s.perPlayer[claimer.id];
          if (gst) gst.saves += 1;
          this._emit('save', { side: claimer.side, playerId: claimer.id,
                               at: [r2(claimer.p[0]), r2(claimer.p[1])],
                               detail: { shooterId: this._intent.fromId, blocked: true } });
        }
        const gx = this.m.goalLineX[ownGoalLine(s.attackDir[claimer.side])];
        b.v[0] = (gx === 0 ? -1 : 1) * (6 + this.rng() * 5);
        b.v[1] = (this.rng() - 0.5) * 9;
        b.v[2] = 2.2;
        b.lastTouchId = claimer.id;
        b.lastTouchSide = claimer.side;
        this._ballDirty = true;         // a block is a strike; push, do not read
        this._settlePass(null);
        this._clearIntent();
        return;
      }
      if (claimer) {
        // ← MEASURED  `receive` is first-touch retention, derived in stage07
        // from the player's own measured time on the ball. sim/aiming.js turns
        // it into a probability given how fast and how high the ball arrives
        // and how tightly they are marked — the three things that make a ball
        // hard to take, and the three stage06b measured at every arrival it
        // could see.
        const press = this._pressure(claimer);
        const arrival = { speed: Math.hypot(b.v[0], b.v[1], b.v[2]), height: b.p[2] };
        const pTake = receptionP(claimer.sim, arrival, press);
        const expecting = this._intent && this._intent.toId === claimer.id ? 2.2 : 1;
        const rate = TUNING.takeRate * expecting * pTake;
        const forced = this._looseFor > TUNING.looseClaim && speed < 1.2;
        if (forced || 1 - Math.exp(-rate * dt) > this.rng()) {
          this._gain(claimer);
        } else if (this._intent && this._intent.toId === claimer.id) {
          // Remember that the intended receiver got to it. Whether that was a
          // failed first touch or merely a slow one is not knowable until the
          // pass settles, so the judgement is deferred to _settlePass — firing
          // here would report a `reception_failed` on every step of a ball the
          // player takes down cleanly a tenth of a second later.
          this._intent.reached = true;
          this._intent.reachedP = pTake;
          this._intent.reachedAt = [b.p[0], b.p[1]];
          this._intent.reachedSpeed = arrival.speed;
          this._intent.reachedHeight = arrival.height;
          this._intent.reachedPress = press;
        }
      }
      if (this._intent) this._intent.age += dt;
      return;
    }

    this._looseFor = 0;
    const owner = this._owner;
    if (!owner) return;
    if (this._keeperInControl(owner)) return;
    for (const q of s.players) {
      if (q.side === owner.side || !q._onPitch || q._duelWait > 0) continue;
      const d = dist2(q.p[0], q.p[1], owner.p[0], owner.p[1]);
      if (d > TUNING.duelRadius) continue;

      // ← MEASURED  press_resist and control keep the ball; the challenger's
      // own press_resist and agility take it.
      const keep = 0.35 + owner.sim.press_resist * 0.50 + owner.sim.control * 0.25;
      const win = 0.30 + q.sim.press_resist * 0.35 + q.sim.agility * 0.35;
      const rate = TUNING.duelRate * (win / (win + keep)) * clamp01(1.6 - d);
      if (1 - Math.exp(-rate * dt) <= this.rng()) continue;

      q._duelWait = TUNING.duelCooldown;
      owner._duelWait = TUNING.duelCooldown * 0.5;
      const ost = s.perPlayer[owner.id];
      const qst = s.perPlayer[q.id];
      if (ost) ost.duels += 1;
      if (qst) qst.duels += 1;
      const ballWon = this.rng() < win / (win + keep);
      const dir = s.attackDir[owner.side];
      const foul = foulCheck(s, {
        side: q.side, offenderId: q.id, victimId: owner.id,
        at: [owner.p[0], owner.p[1]],
        // How late and how fast the challenge was: a sprinting lunge that does
        // not win the ball is the dangerous one.
        intensity: clamp(0.14 + q._speed / 22 + (ballWon ? 0 : 0.14), 0, 1),
        speed: q._speed,
        ballWon,
        dogso: this._isDogso(owner, q),
        // A promising attack: the carrier was running at the defence in the
        // attacking half when they were stopped.
        tactical: !ballWon && owner._speed > 4 && (owner.p[0] - this.L / 2) * dir > 0,
      }, this.rng);

      if (foul) { this._foul(foul, q, owner); return; }
      if (ballWon) {
        if (qst) { qst.tackles += 1; qst.duelsWon += 1; }
        s.stats[q.side].tackles += 1;
        this._emit('tackle', { side: q.side, playerId: q.id, targetId: owner.id,
                               at: [r2(owner.p[0]), r2(owner.p[1])] });
        this._settlePass(q);
        this._clearOffsideFlag();
        this._gain(q, true);
        return;
      }
      if (ost) ost.duelsWon += 1;
    }
  }

  /** Law 12: a keeper in control of the ball inside their own penalty area may
   *  not be challenged, and play cannot restart until they release it. */
  _keeperInControl(a) {
    if (!a || a.position !== 'GK') return false;
    const dir = this.s.attackDir[a.side];
    return inArea(a.p, this.m.penaltyArea[ownGoalLine(dir)]);
  }

  /** A player takes possession. */
  _gain(a, silent = false) {
    const s = this.s;
    const b = s.ball;
    const it = this._intent;
    const st = s.perPlayer[a.id];
    if (st) st.touches += 1;

    // A keeper who gets a body in the way of a shot has made a save — the
    // geometric dive in _keeperSave only covers what goes past them.
    if (it && it.kind === 'shot' && it.side !== a.side && a.position === 'GK') {
      s.stats[it.side].shotsOnTarget += 1;
      s.stats[a.side].saves += 1;
      if (st) st.saves += 1;
      this._emit('save', { side: a.side, playerId: a.id, at: [r2(a.p[0]), r2(a.p[1])],
                           detail: { shooterId: it.fromId, blocked: true } });
    }

    // Offside is punished at the moment the flagged player plays the ball.
    if (this._offsideFlag && this._offsideFlag.playerId === a.id) {
      const flag = this._offsideFlag;
      this._offsideFlag = null;
      const against = a.side;
      const awarded = against === 'a' ? 'b' : 'a';
      s.stats[against].offsides += 1;
      const ost = s.perPlayer[a.id];
      if (ost) ost.offsides += 1;
      this._emit('offside', { side: against, playerId: a.id,
                              at: [r2(flag.at[0]), r2(flag.at[1])] });
      this._settlePass(null);
      this._clearIntent();
      b.ownerId = null;
      this._award(restartSpec({ type: 'free_kick', side: awarded, spot: flag.at },
                              this.pitch, { rules: this.rules, attackDir: s.attackDir }));
      return;
    }
    if (this._offsideFlag && this._offsideFlag.side !== a.side) this._clearOffsideFlag();

    if (!silent) this._settlePass(a);
    b.ownerId = a.id;
    b.lastTouchId = a.id;
    b.lastTouchSide = a.side;
    b.v[0] = 0; b.v[1] = 0; b.v[2] = 0;
    b.curve = 0;                        // a controlled ball carries no spin
    b.p[2] = LAWS.ballRadius;
    this._ballDirty = true;             // taking a ball down stops it dead
    a._decide = a.position === 'GK'
      ? 1.0 + this.rng() * 1.5
      : TUNING.decideMin + this.rng() * TUNING.decideVar;
    this._clearIntent();
  }

  /** Book a pass as complete or incomplete once we know who ended up with it. */
  _settlePass(receiver) {
    const it = this._intent;
    if (!it || !it.isPass || it.settled) return;
    it.settled = true;
    const s = this.s;
    const from = it.fromSide;
    if (receiver && receiver.side === from) {
      s.stats[from].passesCompleted += 1;
      const st = s.perPlayer[it.fromId];
      if (st) st.completed += 1;
      this._emit('pass_complete', {
        side: from, playerId: it.fromId, targetId: receiver.id,
        at: [r2(receiver.p[0]), r2(receiver.p[1])],
        detail: { intended: receiver.id === it.toId },
      });
    } else {
      // The pass reached the man it was aimed at and he did not keep it. That
      // is a failure of first touch, not of the pass, and the two are worth
      // telling apart — it is the event the reception model exists to produce.
      if (it.reached && (!receiver || receiver.id !== it.toId)) {
        this._emit('reception_failed', {
          side: from, playerId: it.toId, targetId: it.fromId,
          at: [r2(it.reachedAt[0]), r2(it.reachedAt[1])],
          detail: { p: r3(it.reachedP), speed: r2(it.reachedSpeed),
                    height: r2(it.reachedHeight), pressure: r2(it.reachedPress),
                    technique: it.technique || null },
        });
      }
      if (receiver) {
        const st = s.perPlayer[receiver.id];
        if (st) st.interceptions += 1;
        s.stats[receiver.side].interceptions += 1;
        this._emit('interception', { side: receiver.side, playerId: receiver.id,
                                     at: [r2(receiver.p[0]), r2(receiver.p[1])] });
      }
      this._emit('pass_incomplete', {
        side: from, playerId: it.fromId, targetId: it.toId,
        at: [r2(this.s.ball.p[0]), r2(this.s.ball.p[1])],
        detail: { to: receiver ? receiver.id : null },
      });
    }
  }

  _foul(foul, offender, victim) {
    const s = this.s;
    const against = offender.side;
    s.stats[against].fouls += 1;
    const st = s.perPlayer[offender.id];
    if (st) st.fouls += 1;
    this._emit('foul', {
      side: against, playerId: offender.id, targetId: victim ? victim.id : null,
      at: [r2(foul.spot[0]), r2(foul.spot[1])],
      detail: { reason: foul.reason, penalty: foul.type === 'penalty' },
    });
    if (foul.card) {
      const rec = this._discipline[offender.id] || (this._discipline[offender.id] = { y: 0, r: 0 });
      if (foul.card === 'y') { rec.y += 1; s.stats[against].yellows += 1; }
      else { rec.r += 1; s.stats[against].reds += 1; }
      this._emit('card', {
        side: against, playerId: offender.id,
        at: [r2(offender.p[0]), r2(offender.p[1])],
        detail: { card: foul.card, reason: foul.reason },
      });
      if (foul.card === 'r') this._sendOff(offender);
    }
    this._settlePass(null);
    this._clearOffsideFlag();
    this._clearIntent();
    s.ball.ownerId = null;
    this._award(restartSpec(foul, this.pitch, { rules: this.rules, attackDir: s.attackDir }));
  }

  _sendOff(a) {
    const s = this.s;
    const i = s.players.indexOf(a);
    if (i >= 0) s.players.splice(i, 1);
    if (s.ball.ownerId === a.id) s.ball.ownerId = null;
    a._onPitch = false;
    // Law 3: a match may not continue with fewer than seven players a side.
    const left = s.players.filter((q) => q.side === a.side).length;
    if (left < 7 && this.squads[a.side].length >= 7) this._abandon(a.side);
  }

  _abandon(side) {
    const s = this.s;
    this._emit('period_end', {
      side, playerId: null, at: [r2(s.ball.p[0]), r2(s.ball.p[1])],
      detail: { period: s.period, score: `${s.score.a}-${s.score.b}`,
                abandoned: true, reason: 'fewer than seven players' },
    });
    s.phase = 'full_time';
    s.restart = null;
    this._spec = null;
    this._clearIntent();
    s.ball.ownerId = null;
    this._breakClock = this.rules.fullTimeBreak;
  }

  // -------------------------------------------------------------------------
  // The carrier's decision: shoot, pass, or keep going.
  // -------------------------------------------------------------------------
  _carryDecide(c, dt) {
    const s = this.s;

    // Law 12: a goalkeeper may not control the ball with the hands for more
    // than six seconds. Enforcing the actual law is also the deadlock guard —
    // it fires before any decision path can loop. Outfield carriers get a
    // longer leash (no law bounds them) purely so that no carrier can ever
    // become an absorbing state; twelve seconds of one player dribbling
    // unchallenged is already far outside anything the behaviour model
    // produces, so this only ever triggers on a bug.
    const held = s.t - (this._heldSince ?? s.t);
    const leash = c.position === 'GK' ? LAWS.keeperSeconds : 12.0;
    if (held > leash) {
      this._clear(c);
      this._emit('release', {
        side: c.side, playerId: c.id, at: [r2(c.p[0]), r2(c.p[1])],
        detail: { law: c.position === 'GK' ? 'six-second rule' : 'held too long',
                  seconds: r2(held) },
      });
      return;
    }

    c._decide -= dt;
    if (c._decide > 0) return;
    c._decide = TUNING.decideMin + this.rng() * TUNING.decideVar;
    const dir = s.attackDir[c.side];
    const gx = this.m.goalLineX[targetGoalLine(dir)];
    const gy = this.W / 2;
    const gd = dist2(c.p[0], c.p[1], gx, gy);
    const press = this._pressure(c);

    if (c.position === 'GK') {
      const opp = this._nearestOpponent(c);
      if (!opp || opp.d < 22) { this._clear(c); return; }
    }

    const best = this._bestPass(c);

    if (c.position !== 'GK' && gd < TUNING.shootRange) {
      // A rebound scramble must not become a shooting gallery.
      const ready = s.t - (this._lastShotAt || -99) > TUNING.shotGap;
      if (ready) {
        const plan = this._shotPlan(c);
        if (plan) {
          this.s.aim = { playerId: c.id, side: c.side, field: plan.field,
                         aim: plan.aim, sigma: plan.sigma, t: s.t };
          // A shot is not judged against zero, it is judged against the pass
          // that was also available. Squaring up from eighteen metres with a
          // team-mate free in the six-yard box is not a shot, and the first
          // version of this — a fixed bar — took it every time and produced
          // fifty-seven shots a game.
          const alt = best ? best.p ?? best.score ?? 0 : 0;
          const bar = (gd < 15 ? TUNING.shootPClose : TUNING.shootP)
                    * (1 + TUNING.shootVsPass * alt);
          const p = plan.aim.pGoal;
          if (p > bar || (gd < 20 && press > 0.55 && this.rng() < p * 2.5)) {
            this._shoot(c, plan);
            return;
          }
        }
      }
    }

    // A keeper with nothing on must still release the ball. Every other carrier
    // that finds no pass drives with it, which moves the ball and produces a
    // new situation; _thinkKeeper's carry target is the keeper's own angle-play
    // position, so "drive and look again" is a fixed point and the match stops
    // for good. Law 12 gives them six seconds in any case.
    if (c.position === 'GK' && !best) { this._clear(c); return; }

    // Pressed in your own third with nothing on, you clear it. This is where
    // long balls and half the throw-ins in a match come from.
    const ownGx = this.m.goalLineX[ownGoalLine(dir)];
    if (Math.abs(c.p[0] - ownGx) < this.L / 3 && press > 0.45 &&
        (!best || best.score < 0.50)) {
      this._clear(c);
      return;
    }

    if (best && (best.score > 0.42 || press > 0.5 || c.position === 'GK')) {
      this._playPass(c, best, {});
      return;
    }
    // Nothing on: drive, and look again in a beat.
  }

  /** Hit long and hope. Not a pass, so it is not booked as one. */
  _clear(c) {
    const s = this.s;
    const b = s.ball;
    const dir = s.attackDir[c.side];
    const ownGx = this.m.goalLineX[ownGoalLine(dir)];
    // Cornered on your own line, you put it behind and take the corner kick
    // rather than the goal. This is where most corners in a match come from.
    if (c.position !== 'GK' && Math.abs(c.p[0] - ownGx) < 13 && this.rng() < 0.45) {
      const tx0 = ownGx + (ownGx === 0 ? -3 : 3);
      const ty0 = clamp(c.p[1] + (this.rng() - 0.5) * 8, 1, this.W - 1);
      const d0 = Math.max(2, dist2(c.p[0], c.p[1], tx0, ty0));
      b.p[0] = c.p[0]; b.p[1] = c.p[1]; b.p[2] = LAWS.ballRadius;
      b.v[0] = ((tx0 - c.p[0]) / d0) * 14;
      b.v[1] = ((ty0 - c.p[1]) / d0) * 14;
      b.v[2] = 3.0;
      this._release(c);
      b.lastTouchId = c.id;
      b.lastTouchSide = c.side;
      this._intent = { kind: 'clear', isPass: false, settled: true, side: c.side,
                       fromId: c.id, fromSide: c.side, toId: null, target: [tx0, ty0],
                       noPickupId: c.id, age: 0, saveTried: true };
      const st0 = s.perPlayer[c.id];
      if (st0) st0.touches += 1;
      c._decide = 1.0;
      return;
    }
    const ang = (this.rng() - 0.5) * 0.85;
    const reach = 30 + this.rng() * 16;
    const tx = clamp(c.p[0] + dir * Math.cos(ang) * reach, 1, this.L - 1);
    const ty = clamp(c.p[1] + Math.sin(ang) * reach, 1, this.W - 1);
    // A clearance is the archetypal ball in the air, and it is solved through
    // the same model as everything else rather than by a hand-written parabola.
    const sol = solveLaunch([c.p[0], c.p[1]], [tx, ty], 'lofted', {});
    const d = Math.max(4, dist2(c.p[0], c.p[1], tx, ty));
    b.p[0] = c.p[0]; b.p[1] = c.p[1]; b.p[2] = LAWS.ballRadius;
    if (sol) {
      b.v[0] = sol.v[0]; b.v[1] = sol.v[1]; b.v[2] = sol.v[2];
    } else {
      const T = clamp(d / 17, 0.8, 2.4);
      const speed = clamp(d / T, 8, BALL.maxKick);
      b.v[0] = ((tx - c.p[0]) / d) * speed;
      b.v[1] = ((ty - c.p[1]) / d) * speed;
      b.v[2] = 0.5 * 9.81 * T;
    }
    b.curve = 0;
    this._release(c);
    b.lastTouchId = c.id;
    b.lastTouchSide = c.side;
    this._intent = {
      kind: 'clear', isPass: false, settled: true, side: c.side,
      fromId: c.id, fromSide: c.side, toId: null, target: [tx, ty],
      noPickupId: c.id, age: 0, saveTried: true,
    };
    const st = s.perPlayer[c.id];
    if (st) st.touches += 1;
    c._decide = 1.0;
  }

  /**
   * The geodesic scoring surface for one player, right now.
   *
   * This is the thing the Simulator scene draws: a grid of launch directions
   * around the striker, each traced through the ball model, each labelled with
   * whether it goes in and how far it passes from anybody who could stop it.
   * The engine uses the same object to decide the shot, so what the user sees
   * in red and yellow is not an illustration of the decision — it IS the
   * decision.
   *
   * @param {object} c the player
   * @param {object} [grid] grid override, e.g. a finer one for drawing
   */
  aimField(c, grid) {
    if (!c || !c._onPitch) return null;
    const s = this.s;
    const dir = s.attackDir[c.side];
    const gx = this.m.goalLineX[targetGoalLine(dir)];
    const gy = this.W / 2;
    const gd = dist2(c.p[0], c.p[1], gx, gy);
    const blockers = [];
    for (const q of s.players) {
      if (q.side === c.side || !q._onPitch || q === c) continue;
      // Keeper and outfielder have different envelopes, and the difference is
      // the whole geometry of shooting: a keeper covers a wide arc slowly, a
      // defender a narrow one quickly.
      if (q.position === 'GK') {
        blockers.push({
          p: q.p, up: 2.6,
          // ← MEASURED  agility sets how much of the goal a dive covers, and
          // how fast the rest of it can be closed.
          reach: KEEPER.reach + KEEPER.reachAgility * q.sim.agility,
          speed: KEEPER.speed + KEEPER.speedAgility * q.sim.agility,
        });
      } else {
        blockers.push({ p: q.p, up: 2.3, reach: TUNING.reachBlocking,
                        speed: Math.min(q.sim.v_max, 6.5) * 0.55 });
      }
    }
    const speed = clamp(TUNING.shotSpeedBase + gd * TUNING.shotSpeedPerM,
                        12, BALL.maxKick);
    return scoringField({
      from: [c.p[0], c.p[1]],
      goal: { x: gx, y: gy, halfWidth: LAWS.goalWidth / 2, height: LAWS.goalHeight },
      blockers, speed,
    }, grid);
  }

  /** The shooter's own view of the field: where they aim and what it is worth. */
  _shotPlan(c) {
    const field = this.aimField(c);
    if (!field || field.nGoal === 0) return null;
    const gd = dist2(c.p[0], c.p[1],
                     this.m.goalLineX[targetGoalLine(this.s.attackDir[c.side])],
                     this.W / 2);
    const sigma = aimSigma(c.sim, 'shot', gd, this._pressure(c));
    const aim = chooseAim(field, sigma);
    if (!aim) return null;
    return { field, sigma, aim, gd };
  }

  _shoot(c, plan) {
    const s = this.s;
    const { field, sigma, aim, gd } = plan;
    // ← MEASURED  aim_sigma is where the shot actually goes: the intended
    // direction plus this player's own angular error, drawn once. Everything
    // else about the shot — whether it is on target, whether the keeper can
    // reach it, whether it goes in — follows from the ball model afterwards
    // rather than from a separate roll.
    const az = field.centre + aim.az + this.rng.gauss() * sigma.az;
    // NOT clamped to a sensible range. A clamp on a Gaussian draw does not
    // discard the tail, it piles it up on the boundary: clamping elevation to
    // 0.55 rad turned every skied shot into a shot under the bar and doubled
    // the on-target rate the aiming model had predicted. A shot forty degrees
    // up is a shot into the stands, and the simulator should show one.
    const el = clamp(aim.el + this.rng.gauss() * sigma.el, -0.45, 1.00);
    const speed = field.speed * (0.92 + 0.16 * this.rng());
    const b = s.ball;
    b.p[0] = c.p[0]; b.p[1] = c.p[1]; b.p[2] = LAWS.ballRadius;
    b.v[0] = Math.cos(az) * speed * Math.cos(el);
    b.v[1] = Math.sin(az) * speed * Math.cos(el);
    b.v[2] = speed * Math.sin(el);
    // ← MEASURED  curve is the lateral acceleration this player puts on a
    // ball, pooled in stage07 from the flights stage06b fitted. A shot bends
    // away from the keeper.
    const gk = s.players.find((q) => q.side !== c.side && q.position === 'GK');
    const side = gk && gk.p[1] > this.W / 2 ? 1 : -1;
    b.curve = (c.sim.curve || 0) * side * (this.rng() < 0.65 ? 1 : 0);
    this._release(c);
    b.lastTouchId = c.id;
    b.lastTouchSide = c.side;

    const flight = Math.max(0.12, gd / Math.max(6, speed));
    this._intent = {
      kind: 'shot', isPass: false, settled: true, side: c.side,
      fromId: c.id, fromSide: c.side, toId: null,
      target: [c.p[0] + b.v[0], c.p[1] + b.v[1]], noPickupId: c.id, age: 0,
      xg: r3(aim.pGoal), flight, saveTried: false, assistId: this._lastAssist(c),
    };
    this._lastShotAt = s.t;
    s.stats[c.side].shots += 1;
    s.stats[c.side].xg = r3(s.stats[c.side].xg + aim.pGoal);
    const st = s.perPlayer[c.id];
    if (st) { st.shots += 1; st.touches += 1; }
    this._emit('shot', {
      side: c.side, playerId: c.id, at: [r2(c.p[0]), r2(c.p[1])],
      detail: {
        xg: r3(aim.pGoal), onTarget: r3(aim.pOnTarget), ideal: r3(aim.pIdeal),
        speed: r2(speed), distance: r2(gd), curve: r2(b.curve),
        sigma: r3(sigma.az), zones: { effective: field.nGoal, ideal: field.nIdeal },
      },
    });
    c._decide = 1.0;
  }

  /** Rank team-mates the carrier can actually see, then score the shortlist. */
  _bestPass(c) {
    const s = this.s;
    const dir = s.attackDir[c.side];
    // ← MEASURED  vision (scan rate) is literally how many options get
    // evaluated: a low-scan carrier considers the nearest two, a high-scan one
    // seven. Everything past that shortlist is invisible to them.
    const nEval = 2 + Math.round(clamp01(c.sim.vision) * 5);
    const cand = [];
    for (const q of s.players) {
      if (q.side !== c.side || q === c || !q._onPitch) continue;
      const d = dist2(c.p[0], c.p[1], q.p[0], q.p[1]);
      // ← MEASURED  pass_range bounds what they will even try.
      if (d < 3 || d > c.sim.pass_range * 2.2) continue;
      // What a glance costs you: near options are cheapest to see, but the
      // man in space up the line is the one you are looking for.
      const forward = (q.p[0] - c.p[0]) * dir;
      const wide = Math.abs(q.p[1] - this.W / 2) > this.W * 0.30 ? 7 : 0;
      cand.push({ q, d, glance: d - forward * 0.5 - wide });
    }
    if (!cand.length) return null;
    cand.sort((u, v) => u.glance - v.glance || (u.q.id < v.q.id ? -1 : 1));
    const shortlist = cand.slice(0, nEval);

    const scored = [];
    for (const it of shortlist) {
      const q = it.q;
      const open = this._laneOpenness(c.p[0], c.p[1], q.p[0], q.p[1], c.side);
      const near = this._nearestOpponent(q);
      const space = near ? clamp01(near.d / 9) : 1;
      const progress = clamp(((q.p[0] - c.p[0]) * dir) / 22, -1, 1);
      const backToKeeper = q.position === 'GK' ? -0.35 : 0;
      const score = 0.38 * open + 0.20 * space + 0.34 * (progress * 0.5 + 0.5)
                  + 0.08 * (q.role === 'striker' || q.role === 'winger' ? 1 : 0)
                  + backToKeeper;
      scored.push({ q, d: it.d, open, score, value: score });
    }
    if (!scored.length) return null;
    scored.sort((u, v) => v.score - u.score || (u.q.id < v.q.id ? -1 : 1));

    // The top few get looked at properly: solved through the ball model for
    // each technique, so the option that is blocked along the floor but open
    // over the top is seen as the open option it is. This is the whole reason
    // the simulator plays a ball in the air — not a dice roll on "lofted", a
    // geometry in which the lofted solution is the one that survives.
    const look = scored.slice(0, Math.min(3, scored.length));
    let best = null;
    for (const cand of look) {
      const opts = this._passOptions(c, cand.q, { curls: false });
      const top = opts[0];
      if (!top) continue;
      // Reaching a man is worth nothing on its own; what he can do next is the
      // other half. `score` is that half, already computed.
      const value = top.p * (0.45 + 0.55 * cand.score);
      if (!best || value > best.value) {
        best = { ...cand, value, p: top.p, technique: top.technique };
      }
    }
    return best || scored[0];
  }

  /** Interceptors for the aiming model: everyone on the other side. */
  _interceptors(side, exclude) {
    const out = [];
    for (const q of this.s.players) {
      if (q.side === side || !q._onPitch || q === exclude) continue;
      out.push({
        p: q.p, up: q.position === 'GK' ? 2.6 : 2.3,
        // ← MEASURED  v_max sets how much ground a defender can make up while
        // the ball is travelling; that is what "he read it" means numerically.
        reach: q.position === 'GK' ? TUNING.keeperReach : TUNING.reach,
        speed: Math.min(q.sim.v_max, 8.5) * 0.7,
      });
    }
    return out;
  }

  /** Where a pass to `q` is actually aimed, and every way of getting it there. */
  _passOptions(c, q, extra = {}) {
    const from = extra.from || [c.p[0], c.p[1]];
    const d = dist2(from[0], from[1], q.p[0], q.p[1]);
    // Lead the runner: they will have moved by the time it arrives.
    const eta = clamp(d / 14, 0.15, 1.6);
    const to = [q.p[0] + q.v[0] * eta * 0.75, q.p[1] + q.v[1] * eta * 0.75];
    return passOptions({
      from, to, sim: c.sim,
      receiverSim: q.sim,
      interceptors: this._interceptors(c.side, c),
      pressure: this._pressure(c),
      receiverPressure: this._pressure(q),
      catchRadius: TUNING.reachExpecting,
      curls: extra.curls,
    }).map((o) => ({ ...o, to }));
  }

  /**
   * Strike a pass at `best.q`.
   *
   * The old version of this method chose a target point, rolled once against a
   * completion probability, and — if that roll failed — teleported the target
   * onto a defender or past the receiver to manufacture a bad pass. It worked,
   * but the failure was authored rather than produced, and it could not answer
   * the only question that matters here: WHY did the ball go where it went.
   *
   * Now there is one roll and it is an angle. The technique is chosen by
   * geometry (sim/aiming.js solves the ground, driven and lofted routes and
   * scores each against who can intercept it), the launch vector is the solved
   * one, and the player's own measured angular dispersion is added to it. A
   * pass fails because it was aimed by somebody whose error ellipse is wide
   * enough to miss — which is the same reason it fails on a pitch.
   */
  _playPass(c, best, opts) {
    const s = this.s;
    const q = best.q;
    const b = s.ball;
    // A restart is struck from the spot, not from wherever the taker's feet
    // are — a throw-in taker stands off the pitch.
    const from = opts.from ? [opts.from[0], opts.from[1]] : [c.p[0], c.p[1]];

    let options = this._passOptions(c, q, { from });
    if (opts.loft === 'high') {
      // A corner is put into the box in the air, always. Geometry does not get
      // a vote on this one; the Laws and a century of practice have settled it.
      const high = options.filter((o) => o.technique === 'lofted');
      if (high.length) options = high;
      else options = options.filter((o) => o.technique !== 'ground');
    } else if (opts.loft === true) {
      const air = options.filter((o) => o.technique !== 'ground');
      if (air.length) options = air;
    } else if (opts.loft === false) {
      const low = options.filter((o) => o.technique !== 'lofted');
      if (low.length) options = low;
    }
    let pick = options[0];
    if (!pick) {
      // Nothing solved — too close, too far, or a degenerate geometry. Put it
      // there along the floor and let the contest code sort it out.
      const d0 = Math.max(1.5, dist2(from[0], from[1], q.p[0], q.p[1]));
      const sp = clamp(Math.sqrt(TUNING.passArriveSpeed ** 2 + 2 * BALL.roll * d0),
                       6, BALL.maxKick);
      pick = {
        technique: 'ground', aLat: 0, time: d0 / sp, apex: LAWS.ballRadius,
        arriveSpeed: TUNING.passArriveSpeed, arriveHeight: LAWS.ballRadius,
        p: 0.5, to: [q.p[0], q.p[1]],
        v: [((q.p[0] - from[0]) / d0) * sp, ((q.p[1] - from[1]) / d0) * sp, 0],
      };
    }

    const d = Math.max(1.5, dist2(from[0], from[1], pick.to[0], pick.to[1]));
    // ← MEASURED  aim_sigma. One draw, on the two angles a boot controls.
    const sigma = aimSigma(c.sim, 'pass', d, this._pressure(c));
    const speed = Math.hypot(pick.v[0], pick.v[1], pick.v[2]);
    const az = Math.atan2(pick.v[1], pick.v[0]) + this.rng.gauss() * sigma.az;
    const el = clamp(Math.asin(clamp(pick.v[2] / Math.max(speed, 1e-6), -1, 1))
                     + this.rng.gauss() * sigma.el, -0.45, 1.00);   // see _shoot
    // Weight is the other half of a mishit: a pass is overhit or underhit as
    // often as it is dragged wide, and `pass_acc` is what governs that here.
    const weight = 1 + this.rng.gauss() * 0.10 * (1.6 - c.sim.pass_acc);
    const sp = clamp(speed * weight, 4, BALL.maxKick);

    b.p[0] = from[0]; b.p[1] = from[1]; b.p[2] = LAWS.ballRadius;
    b.v[0] = Math.cos(az) * sp * Math.cos(el);
    b.v[1] = Math.sin(az) * sp * Math.cos(el);
    b.v[2] = sp * Math.sin(el);
    b.curve = pick.aLat || 0;
    this._release(c);
    b.lastTouchId = c.id;
    b.lastTouchSide = c.side;

    // Law 11 is judged now, at the moment the ball is played.
    const flag = offsideOffence(s, c.id, q.id, s.attackDir[c.side]);
    this._offsideFlag = flag ? { ...flag, side: c.side } : null;

    this._intent = {
      kind: opts.restart || 'pass', isPass: true, settled: false, side: c.side,
      fromId: c.id, fromSide: c.side, toId: q.id,
      target: [pick.to[0], pick.to[1]],
      // What the receiver reads off the passer's body shape: the ball they
      // were expecting. They run here, not to wherever a mishit one goes.
      expect: [pick.to[0], pick.to[1]],
      noPickupId: c.id, age: 0, flight: pick.time,
      technique: pick.technique, aLat: pick.aLat,
      arriveSpeed: pick.arriveSpeed, arriveHeight: pick.arriveHeight,
      restart: opts.restart || null, assistId: null, saveTried: true,
    };
    this._lastPassBy = { id: c.id, side: c.side, t: s.t };

    s.stats[c.side].passes += 1;
    const st = s.perPlayer[c.id];
    if (st) { st.passes += 1; st.touches += 1; }
    const type = opts.restart || 'pass';
    this._emit(type, {
      side: c.side, playerId: c.id, targetId: q.id,
      at: [r2(from[0]), r2(from[1])],
      detail: {
        distance: r2(d), technique: apexBand(pick.apex), route: pick.technique,
        lofted: apexBand(pick.apex) === 'lofted',
        apex: r2(pick.apex), curve: r2(pick.aLat || 0), speed: r2(sp),
        p: r3(pick.p), pAim: r3(pick.pAim ?? 0), pLane: r3(pick.pLane ?? 0),
        pCatch: r3(pick.pCatch ?? 0), sigma: r3(sigma.az),
        clearance: r2(pick.clearance ?? 0),
      },
    });
    c._decide = 0.6 + this.rng() * 0.4;
    return true;
  }

  _lastAssist(c) {
    const lp = this._lastPassBy;
    if (!lp || lp.side !== c.side || lp.id === c.id) return null;
    return this.s.t - lp.t < 6 ? lp.id : null;
  }

  // -------------------------------------------------------------------------
  // Restarts
  // -------------------------------------------------------------------------
  _award(spec) {
    const s = this.s;
    this._spec = spec;
    s.phase = spec.phase;
    s.ball.ownerId = null;
    s.ball.v[0] = 0; s.ball.v[1] = 0; s.ball.v[2] = 0;
    s.ball.curve = 0;
    s.ball.p[0] = spec.spot[0];
    s.ball.p[1] = spec.spot[1];
    s.ball.p[2] = LAWS.ballRadius;
    this._clearIntent();
    s.restart = {
      type: spec.type, side: spec.side, spot: [spec.spot[0], spec.spot[1]],
      takerId: this._pickTaker(spec), readyAt: s.t + spec.delay,
    };
    this._restartDeadline = s.t + spec.delay + this.rules.restartTimeout;
    if (spec.type === 'corner') s.stats[spec.side].corners += 1;
    else if (spec.type === 'throw_in') s.stats[spec.side].throwIns += 1;
    else if (spec.type === 'goal_kick') s.stats[spec.side].goalKicks += 1;
    else if (spec.type === 'free_kick') s.stats[spec.side].freeKicks += 1;
    else if (spec.type === 'penalty') s.stats[spec.side].penalties += 1;
  }

  /** The taker the spec asks for, or anyone at all if that side has nobody
   *  matching — a sent-off keeper cannot stop a goal kick being taken. */
  _pickTaker(spec) {
    return this._pickTakerWhere(spec, true) || this._pickTakerWhere(spec, false);
  }

  _pickTakerWhere(spec, strict) {
    const s = this.s;
    const f = strict ? (spec.takerFilter || {}) : {};
    const alt = f.exclude
      ? s.players.some((q) => q.side === spec.side && q._onPitch && !f.exclude.includes(q.position))
      : false;
    let best = null;
    let bestScore = -Infinity;
    for (const a of s.players) {
      if (a.side !== spec.side || !a._onPitch) continue;
      if (f.position && a.position !== f.position) continue;
      if (f.exclude && alt && f.exclude.includes(a.position)) continue;
      const d = dist2(a.p[0], a.p[1], spec.spot[0], spec.spot[1]);
      let score = -d;
      if (f.prefer === 'wide') score += (a.role === 'winger' ? 14 : 0);
      // ← MEASURED  a penalty goes to the best striker of a ball, and a long
      // free kick to the biggest pass range on the pitch.
      if (f.prefer === 'penalty') score = a.sim.pass_acc * 100 - d * 0.05;
      if (f.prefer === 'shooter') score += a.sim.pass_acc * 20 + a.sim.pass_range * 0.4;
      if (f.prefer === 'midfield') score += (a.position === 'MF' ? 12 : 0);
      if (score > bestScore) { bestScore = score; best = a; }
    }
    return best ? best.id : null;
  }

  _restartTick(dt) {
    const s = this.s;
    if (s.phase === 'open') return;
    const r = s.restart;
    if (!r) { s.phase = 'open'; return; }

    if (s.phase === 'goal') {
      // Celebration, then the kick-off proper.
      if (s.t >= r.readyAt) {
        this._formationReset();
        this._award(restartSpec({ type: 'kick_off', side: this._pendingKickoff },
                                this.pitch, { rules: this.rules, attackDir: s.attackDir }));
      }
      return;
    }

    if (s.t < r.readyAt) return;
    let taker = r.takerId ? this._byId(r.takerId) : null;
    if (!taker || !taker._onPitch) {
      r.takerId = this._pickTaker(this._spec);
      taker = r.takerId ? this._byId(r.takerId) : null;
      if (!taker) { s.phase = 'open'; s.restart = null; this._spec = null; return; }
    }
    const d = dist2(taker.p[0], taker.p[1], r.spot[0], r.spot[1]);
    if (d > 1.1 && s.t < this._restartDeadline) return;
    if (d > 1.1) {
      // The referee will not wait forever; the taker is placed at the ball.
      taker.p[0] = r.spot[0];
      taker.p[1] = r.spot[1];
      taker._speed = 0;
    }
    this._takeRestart(taker, r);
  }

  _takeRestart(taker, r) {
    const s = this.s;
    const dir = s.attackDir[taker.side];
    const b = s.ball;
    b.p[0] = r.spot[0]; b.p[1] = r.spot[1]; b.p[2] = LAWS.ballRadius;
    b.v[0] = 0; b.v[1] = 0; b.v[2] = 0;
    this._release(taker);
    taker.heading = Math.atan2(this.W / 2 - taker.p[1], this.L / 2 - taker.p[0]);

    const kind = r.type;
    if (kind === 'penalty') { this._takePenalty(taker, r); return; }

    let best = this._bestPass(taker);
    if (kind === 'corner') {
      // Aim for a team-mate in the six-yard-to-penalty-spot band.
      const gx = this.m.goalLineX[targetGoalLine(dir)];
      let pick = null;
      let pickScore = -Infinity;
      for (const q of s.players) {
        if (q.side !== taker.side || q === taker || !q._onPitch) continue;
        const dg = dist2(q.p[0], q.p[1], gx, this.W / 2);
        const sc = -Math.abs(dg - 9) - Math.abs(q.p[1] - this.W / 2) * 0.2;
        if (sc > pickScore) { pickScore = sc; pick = q; }
      }
      if (pick) best = { q: pick, d: dist2(taker.p[0], taker.p[1], pick.p[0], pick.p[1]), open: 0.3, score: 1 };
    }
    if (kind === 'free_kick' && this._spec && this._spec.takerFilter.prefer === 'shooter') {
      const gx = this.m.goalLineX[targetGoalLine(dir)];
      const gd = dist2(taker.p[0], taker.p[1], gx, this.W / 2);
      // An unopposed strike: the taker gets their pick of the field and the
      // curve to bend it round the wall, so the bar is lower than in open play.
      const plan = gd < 30 ? this._shotPlan(taker) : null;
      if (plan && plan.aim.pGoal > TUNING.shootP * 0.55) {
        s.phase = 'open';
        s.restart = null;
        this._spec = null;
        this._emit('free_kick', { side: taker.side, playerId: taker.id,
                                  at: [r2(taker.p[0]), r2(taker.p[1])],
                                  detail: { outcome: 'shot' } });
        this._shoot(taker, plan);
        return;
      }
    }
    if (!best) {
      // Nobody to aim at: put it into space up the pitch, from the spot.
      const tx = clamp(r.spot[0] + dir * 20, 2, this.L - 2);
      const ty = clamp(this.W / 2 + (this.rng() - 0.5) * 20, 2, this.W - 2);
      const d = Math.max(1.5, dist2(r.spot[0], r.spot[1], tx, ty));
      const speed = clamp(Math.sqrt(TUNING.passArriveSpeed ** 2 + 2 * TUNING.ballRoll * d), 6, TUNING.maxKick);
      b.v[0] = ((tx - r.spot[0]) / d) * speed;
      b.v[1] = ((ty - r.spot[1]) / d) * speed;
      b.lastTouchId = taker.id;
      b.lastTouchSide = taker.side;
      this._intent = { kind, isPass: false, settled: true, side: taker.side,
                       fromId: taker.id, fromSide: taker.side, toId: null,
                       target: [tx, ty], noPickupId: taker.id, age: 0, saveTried: true };
      this._emit(kind, { side: taker.side, playerId: taker.id,
                         at: [r2(r.spot[0]), r2(r.spot[1])], detail: { outcome: 'clearance' } });
      s.phase = 'open';
      s.restart = null;
      this._spec = null;
      return;
    }

    const opts = { restart: kind, from: r.spot };
    if (kind === 'corner') opts.loft = 'high';
    // Law 16: a goal kick is long unless the keeper trusts the short option.
    if (kind === 'goal_kick') opts.loft = best.d > 25 || this.rng() > taker.sim.pass_acc;
    if (kind === 'throw_in') opts.loft = false;
    s.phase = 'open';
    s.restart = null;
    this._spec = null;
    this._playPass(taker, best, opts);
  }

  _takePenalty(taker, r) {
    const s = this.s;
    const dir = s.attackDir[taker.side];
    const gx = this.m.goalLineX[targetGoalLine(dir)];
    s.phase = 'open';
    s.restart = null;
    this._spec = null;
    this._emit('penalty', { side: taker.side, playerId: taker.id,
                            at: [r2(r.spot[0]), r2(r.spot[1])] });
    taker.p[0] = r.spot[0] - Math.sign(gx - r.spot[0]) * 1.2;
    taker.p[1] = r.spot[1];
    // A penalty is a shot from 11 m with nobody in the way but the keeper, and
    // the keeper cannot move until it is struck — so the field is computed with
    // his closing speed set to nothing, which is exactly why the corners of a
    // goal are unsaveable from the spot.
    const gk = this.s.players.find((q) => q.side !== taker.side && q.position === 'GK');
    const field = this.aimField(taker, { nAz: 25, nEl: 13 });
    if (field && gk) {
      // recompute with a frozen keeper
      const frozen = scoringField({
        from: [taker.p[0], taker.p[1]],
        goal: { x: gx, y: this.W / 2, halfWidth: LAWS.goalWidth / 2,
                height: LAWS.goalHeight },
        blockers: [{ p: gk.p, up: 2.6, speed: 0,
                     reach: KEEPER.reach + KEEPER.reachAgility * gk.sim.agility }],
        speed: TUNING.shotSpeedBase + LAWS.penaltyMark * TUNING.shotSpeedPerM,
      });
      const sigma = aimSigma(taker.sim, 'shot', LAWS.penaltyMark, 0);
      const aim = chooseAim(frozen, sigma);
      if (aim) { this._shoot(taker, { field: frozen, sigma, aim, gd: LAWS.penaltyMark }); return; }
    }
    const plan = this._shotPlan(taker);
    if (plan) this._shoot(taker, plan);
    else this._clear(taker);
  }

  // -------------------------------------------------------------------------
  // Clock, stats, events
  // -------------------------------------------------------------------------
  _periodTick() {
    const s = this.s;
    if (s.periodClock < this.rules.periodLength) return;
    const last = s.period >= this.rules.periods;
    this._emit('period_end', {
      side: null, playerId: null, at: [r2(s.ball.p[0]), r2(s.ball.p[1])],
      detail: { period: s.period, score: `${s.score.a}-${s.score.b}`,
                full_time: last },
    });
    s.phase = last ? 'full_time' : 'half_time';
    s.restart = null;
    this._spec = null;
    this._clearIntent();
    s.ball.ownerId = null;
    this._breakClock = last ? this.rules.fullTimeBreak : this.rules.halfTimeBreak;
  }

  _afterBreak() {
    const s = this.s;
    if (s.phase === 'half_time') {
      // The side that did not kick off the match kicks off the second period.
      this._beginPeriod(s.period + 1, this._kickoffSide === 'a' ? 'b' : 'a');
    } else {
      // Full time rolls straight into a fresh match so a running installation
      // never stops — same squads, same PRNG stream, so it never repeats.
      this._startMatch(this._kickoffSide === 'a' ? 'b' : 'a', s.matchIndex + 1);
    }
  }

  _tallies(dt) {
    const s = this.s;
    // Possession is attributed for every second: to the carrier's side, or,
    // when the ball is loose or dead, to whoever touched it last. So the two
    // percentages always sum to 100.
    const side = this._owner ? this._owner.side
               : (s.restart ? s.restart.side : s.ball.lastTouchSide);
    if (side) this._poss[side] += dt;
    const tot = this._poss.a + this._poss.b;
    if (tot > 0) {
      s.stats.a.possession = r2((this._poss.a / tot) * 100);
      s.stats.b.possession = r2(100 - s.stats.a.possession);
    }
    for (const k of ['a', 'b']) {
      const st = s.stats[k];
      st.passAccuracy = st.passes ? r2((st.passesCompleted / st.passes) * 100) : 0;
      st.distance = r2(st.distance);
    }
  }

  _emit(type, o) {
    const e = {
      t: r3(this.s.t),
      type,
      side: o.side ?? null,
      playerId: o.playerId ?? null,
      at: [r2(o.at ? o.at[0] : this.s.ball.p[0]), r2(o.at ? o.at[1] : this.s.ball.p[1])],
    };
    if (o.targetId) e.targetId = o.targetId;
    if (o.detail) e.detail = o.detail;
    this._events.push(e);
    if (this._events.length > TUNING.eventCap) this._events.shift();
    this._history.push(e);
    if (this._history.length > TUNING.historyCap) this._history.shift();
    return e;
  }

  // -------------------------------------------------------------------------
  // Small helpers
  // -------------------------------------------------------------------------
  _byId(id) {
    for (const a of this.s.players) if (a.id === id) return a;
    return null;
  }

  _anchor(a, atRest = false) {
    const s = this.s;
    const slot = SLOTS[a._slot];
    const dir = s.attackDir[a.side];
    const fx = dir > 0 ? slot.pos[0] : 1 - slot.pos[0];
    const fy = dir > 0 ? slot.pos[1] : 1 - slot.pos[1];
    let x = fx * this.L;
    let y = fy * this.W;
    if (atRest) return [x, y];

    const b = s.ball;
    const attacking = this._owner ? this._owner.side === a.side : false;
    const push = attacking ? slot.push[1] : slot.push[0];
    // The whole block slides with the ball, and slides further forward when
    // the team has it.
    const adv = (b.p[0] - this.L / 2) * dir;
    x += dir * (push + (attacking ? clamp(adv * 0.42, -9, 22)
                                  : clamp(adv * 0.62, -30, 12)));
    y += clamp((b.p[1] - this.W / 2) * slot.lateral, -13, 13);
    return [clamp(x, 1.5, this.L - 1.5), clamp(y, 1.5, this.W - 1.5)];
  }

  _setTarget(a, x, y, urgency, action) {
    a._target[0] = x;
    a._target[1] = y;
    a._urgency = urgency;
    a.action = action;
  }

  _interceptPoint(a) {
    const b = this.s.ball;
    // Aim where the ball will be by the time they could get there, once.
    const d = dist2(a.p[0], a.p[1], b.p[0], b.p[1]);
    const t = clamp(d / Math.max(3, a.sim.v_max), 0, 1.6);
    const decay = Math.max(0, 1 - (TUNING.ballRoll * t) / Math.max(1e-3, Math.hypot(b.v[0], b.v[1])));
    return [clamp(b.p[0] + b.v[0] * t * decay, -1, this.L + 1),
            clamp(b.p[1] + b.v[1] * t * decay, -1, this.W + 1)];
  }

  _nearestOpponent(a) {
    let q = null;
    let d = Infinity;
    for (const o of this.s.players) {
      if (o.side === a.side || !o._onPitch) continue;
      const dd = dist2(o.p[0], o.p[1], a.p[0], a.p[1]);
      if (dd < d) { d = dd; q = o; }
    }
    return q ? { q, d } : null;
  }

  _pressure(a) {
    let s = 0;
    for (const o of this.s.players) {
      if (o.side === a.side || !o._onPitch) continue;
      const d = dist2(o.p[0], o.p[1], a.p[0], a.p[1]);
      if (d < 6) s += (6 - d) / 6;
    }
    return clamp01(s * 0.55);
  }

  _laneOpenness(x0, y0, x1, y1, side) {
    const dx = x1 - x0, dy = y1 - y0;
    const len = Math.hypot(dx, dy) || 1e-6;
    const len2 = len * len;
    let worst = 1;
    for (const o of this.s.players) {
      if (o.side === side || !o._onPitch) continue;
      const t = clamp(((o.p[0] - x0) * dx + (o.p[1] - y0) * dy) / len2, 0.05, 0.98);
      const px = x0 + t * dx, py = y0 + t * dy;
      const d = dist2(o.p[0], o.p[1], px, py);
      worst = Math.min(worst, d / (2.0 + len * 0.09));
    }
    return clamp01(worst);
  }

  _bestDrive(a) {
    const s = this.s;
    const dir = s.attackDir[a.side];
    const gx = this.m.goalLineX[targetGoalLine(dir)];
    const gy = this.W / 2;
    if (dist2(a.p[0], a.p[1], gx, gy) < 16)
      return [(gx - a.p[0]) / dist2(a.p[0], a.p[1], gx, gy),
              (gy - a.p[1]) / dist2(a.p[0], a.p[1], gx, gy)];
    let best = [dir, 0];
    let bestScore = -Infinity;
    for (let k = 0; k < 7; k++) {
      const ang = (k / 6 - 0.5) * Math.PI * 0.95;
      const ux = Math.cos(ang) * dir - Math.sin(ang) * 0;
      const uy = Math.sin(ang);
      const px = a.p[0] + ux * 9, py = a.p[1] + uy * 9;
      if (px < 2 || px > this.L - 2 || py < 2 || py > this.W - 2) continue;
      let space = Infinity;
      for (const o of s.players) {
        if (o.side === a.side || !o._onPitch) continue;
        space = Math.min(space, dist2(o.p[0], o.p[1], px, py));
      }
      const score = Math.min(space, 14) + ux * dir * 5;
      if (score > bestScore) { bestScore = score; best = [ux, uy]; }
    }
    return best;
  }

  _isDogso(carrier, offender) {
    const s = this.s;
    const dir = s.attackDir[carrier.side];
    const gx = this.m.goalLineX[targetGoalLine(dir)];
    if (dist2(carrier.p[0], carrier.p[1], gx, this.W / 2) > 32) return false;
    for (const o of s.players) {
      if (o.side === carrier.side || o === offender || o.position === 'GK') continue;
      if ((o.p[0] - carrier.p[0]) * dir > 0) return false;
    }
    return true;
  }

  /** The ball has left this player: drop the step's carrier cache too, or
   *  _updateBall will glue the ball back to their feet this same step. */
  _release(c) {
    this.s.ball.ownerId = null;
    if (c) c.hasBall = false;
    if (this._owner === c) this._owner = null;
    // Every caller of _release has just set, or is about to set, the ball's
    // velocity: this is the one funnel every kick passes through.
    this._ballDirty = true;
  }

  _clearIntent() {
    this._intent = null;
    this._lastPassBy = this._lastPassBy || null;
  }

  _clearOffsideFlag() { this._offsideFlag = null; }

  _pushAdapter() {
    this._ballDirty = false;
    const b = this.s.ball;
    if (!this.adapter || !this.adapter.setPose) return;
    // A rigid-body ball has to be told the spin as well as the velocity, or a
    // curled pass leaves the boot bending and arrives straight — and the two
    // balls, the engine's and Rapier's, end up in different places. `spinFor`
    // inverts the Magnus term the physics world applies.
    this.adapter.setPose(b.p, b.v, b.curve ? spinFor(b.curve, b.v) : null);
  }

  _prunePerPlayer() {
    const s = this.s;
    const keys = Object.keys(s.perPlayer);
    if (keys.length <= TUNING.perPlayerCap) return;
    const live = new Set(s.players.map((a) => a.id));
    for (const k of keys) {
      if (Object.keys(s.perPlayer).length <= TUNING.perPlayerCap) break;
      if (!live.has(k)) delete s.perPlayer[k];
    }
  }
}

function affinity(profile, slot) {
  const pos = profile.position || 'MF';
  if (slot.want === 'GK') return pos === 'GK' ? 10 : -10;
  if (pos === 'GK') return -8;
  if (pos === slot.want) return 6;
  const order = ['DF', 'MF', 'FW'];
  return 3 - Math.abs(order.indexOf(pos) - order.indexOf(slot.want));
}

function assertSim(p) {
  if (!p || !p.id) throw new Error('Match: every SimPlayer needs an id');
  if (!p.sim) throw new Error(`Match: ${p.id} has no sim block — the pipeline has not profiled them`);
  for (const k of SIM_KEYS) {
    const v = p.sim[k];
    if (typeof v !== 'number' || !Number.isFinite(v))
      throw new Error(`Match: ${p.id}.sim.${k} is missing — the engine will not invent it`);
  }
  if (p.sim.v_max <= 0) throw new Error(`Match: ${p.id}.sim.v_max must be positive`);
  for (const k of TECHNIQUE_KEYS) {
    const v = p.sim[k];
    if (typeof v !== 'number' || !Number.isFinite(v)) {
      p.sim[k] = TECHNIQUE_POPULATION[k];
      p.sim._technique_defaulted = true;
    }
  }
}
