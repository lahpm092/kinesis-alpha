#!/usr/bin/env node
/**
 * Reconcile the browser's capital model against stage08_valuation.py.
 *
 *     node web/src/scenes/capital.reconcile.mjs
 *
 * `web/src/scenes/capital.js` re-implements pipeline/stage08_valuation.py so
 * that a reader can move an assumption live. That is only defensible if the two
 * agree when nothing has been moved. This script asserts exactly that: same
 * players, same default assumptions, same `value_eur`, `npv_eur` and
 * `trainability`, to the euro.
 *
 * It has two modes and picks whichever the working tree supports:
 *
 *   artifact   store/valuation.json exists → compare against the file stage08
 *              actually wrote, using store/players.json as the input book. This
 *              is the real test: it checks the shipped artifact, not a rerun.
 *
 *   fixture    the pipeline has not been run → build a deterministic synthetic
 *              book, execute stage08's own `price_player` on it through
 *              python3, and compare against that. stage08 is still the
 *              reference; only the inputs are manufactured. The fixture is
 *              built to reach every branch the artifact would: missing
 *              percentiles, absent pillars, zero-valued metrics, every position
 *              group, PPI at the ends of the range.
 *
 * `--fixture` forces the second mode even when the artifact is present, so the
 * synthetic path stays exercised on a machine that has run the pipeline.
 *
 * Exit code 0 on agreement, 1 on any disagreement or on an inability to obtain
 * a reference at all — a reconciliation that silently skips is worse than none.
 */
import { execFileSync } from 'node:child_process';
import { existsSync, readFileSync, writeFileSync, mkdtempSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join, dirname, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';

import { DEFAULTS, pricePlayer, priceBook } from './capital.js';

const HERE = dirname(fileURLToPath(import.meta.url));
const ROOT = resolve(HERE, '../../..');          // repo root
const TOL_EUR = 1.0;                             // "within a euro"
const TOL_TRAIN = 0.05;                          // trainability is published to 0.1

const readJSON = (p) => JSON.parse(readFileSync(p, 'utf8'));

// ---------------------------------------------------------------------------
// reference: the artifact stage08 wrote

function fromArtifact() {
  const candidates = [
    [join(ROOT, 'store', 'players.json'), join(ROOT, 'store', 'valuation.json')],
    [join(ROOT, 'web', 'public', 'data', 'players.json'),
      join(ROOT, 'web', 'public', 'data', 'valuation.json')],
  ];
  for (const [pp, vp] of candidates) {
    if (existsSync(pp) && existsSync(vp)) {
      const book = readJSON(pp);
      const val = readJSON(vp);
      if (!book.players?.length || !val.players?.length) continue;
      return {
        mode: `artifact · ${vp.replace(`${ROOT}/`, '')}`,
        players: book.players,
        assumptions: { ...DEFAULTS, ...(val.assumptions || {}) },
        positionMult: val.position_multipliers || null,
        expected: new Map(val.players.map((x) => [x.id, x])),
        portfolio: val.portfolio || null,
      };
    }
  }
  return null;
}

// ---------------------------------------------------------------------------
// reference: stage08 executed over a synthetic book

/** xorshift32 — a seeded PRNG so the fixture is byte-identical run to run. */
function rng(seed) {
  let s = seed >>> 0 || 1;
  return () => {
    s ^= s << 13; s >>>= 0;
    s ^= s >> 17;
    s ^= s << 5; s >>>= 0;
    return s / 4294967296;
  };
}

const METRIC_KEYS = [
  'top_speed', 'max_accel', 'max_decel', 'accel_load', 'pass_completion',
  'progressive', 'space_owned', 'pressure', 'knee_rom', 'hip_rom', 'asymmetry',
  'stride_freq', 'scan_rate',
];
const PILLARS = ['athletic', 'technical', 'spatial', 'mechanical', 'cognitive'];
const POSITIONS = ['GK', 'DF', 'MF', 'FW'];

/**
 * A book that exercises the branches: a player with no metrics at all, one
 * with no pillars, one with a zero-valued metric (stage08 skips it in the
 * volatility term because it tests the value for truth), one with a missing
 * asymmetry percentile, PPI at both ends, and an unknown position string.
 */
function fixtureBook(n = 24) {
  const r = rng(0x9E3779B9);
  const players = [];
  for (let i = 0; i < n; i++) {
    const id = `KA-${String(i + 1).padStart(4, '0')}`;
    const position = i === 5 ? 'WING' : POSITIONS[i % POSITIONS.length];
    const ppi = i === 0 ? 12.5 : i === 1 ? 94.0 : 30 + r() * 55;
    const confidence = i === 2 ? 0 : Math.min(1, 0.05 + r() * 0.95);

    const metrics = {};
    if (i !== 3) {                                  // #3 has no metrics at all
      for (const k of METRIC_KEYS) {
        if (k === 'asymmetry' && i === 4) continue; // #4: no asymmetry channel
        const v = k === 'pressure' && i === 6 ? 0 : 1 + r() * 40;
        metrics[k] = {
          v,
          n: 20 + Math.floor(r() * 900),
          sd: i === 7 ? null : r() * 6,             // #7: no dispersion recorded
          pct: i === 8 && k === 'knee_rom' ? null : Number(r().toFixed(4)),
          src: 'measured',
        };
      }
    }
    const pillars = {};
    if (i !== 9) for (const p of PILLARS) pillars[p] = 20 + r() * 70;  // #9: none

    players.push({
      id,
      label: `#${i + 1} Fixture`,
      club: 'FIXTURE-001 · left',
      position,
      ppi,
      confidence,
      seconds: 5 + r() * 400,
      metrics,
      pillars,
    });
  }
  return { generated: 'fixture', pitch: [105, 68], cohort: {}, players };
}

/** Run stage08's own price_player over the fixture, via python3. */
function fromStage08(book) {
  const stage08 = join(ROOT, 'pipeline', 'stage08_valuation.py');
  if (!existsSync(stage08)) return null;
  const dir = mkdtempSync(join(tmpdir(), 'kinesis-reconcile-'));
  const inPath = join(dir, 'book.json');
  writeFileSync(inPath, JSON.stringify(book));

  // stage08 imports `config`, which reads models.json — irrelevant to the
  // valuation and absent on a fresh clone. A stub module standing in for it
  // keeps the reference the real stage08 code and nothing else.
  const driver = `
import json, sys, types, importlib.util
from pathlib import Path
cfg = types.ModuleType("config")
cfg.STORE = Path(${JSON.stringify(dir)})
cfg.WEB_DATA = Path(${JSON.stringify(dir)})
sys.modules["config"] = cfg
spec = importlib.util.spec_from_file_location("stage08", ${JSON.stringify(stage08)})
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
book = json.loads(Path(${JSON.stringify(inPath)}).read_text())
a = dict(m.DEFAULTS)
out = [m.price_player(p, a, {}) for p in book["players"]]
print(json.dumps({"assumptions": a,
                  "position_multipliers": m.POSITION_MULT,
                  "players": out}))
`;
  const py = process.env.PYTHON || 'python3';
  const raw = execFileSync(py, ['-c', driver], { encoding: 'utf8', maxBuffer: 32 << 20 });
  const ref = JSON.parse(raw);
  return {
    mode: 'fixture · stage08 price_player executed via python3',
    players: book.players,
    assumptions: { ...DEFAULTS, ...ref.assumptions },
    positionMult: ref.position_multipliers,
    expected: new Map(ref.players.map((x) => [x.id, x])),
    portfolio: null,
  };
}

// ---------------------------------------------------------------------------
// the comparison

function main() {
  const forceFixture = process.argv.includes('--fixture');
  let ref = forceFixture ? null : fromArtifact();
  if (!ref) {
    process.stdout.write(forceFixture
      ? '[reconcile] --fixture: pricing a synthetic book with stage08 itself\n'
      : '[reconcile] no valuation artifact found — falling back to a synthetic '
        + 'fixture priced by stage08 itself\n');
    ref = fromStage08(fixtureBook());
  }
  if (!ref) {
    process.stderr.write('[reconcile] FAIL — no reference available: neither '
      + 'store/valuation.json nor pipeline/stage08_valuation.py could be used\n');
    return 1;
  }

  const a = { ...ref.assumptions };
  if (ref.positionMult) a.position_mult = ref.positionMult;

  // Assumption parity first: the numbers cannot mean anything if the two sides
  // are not running the same constants.
  const drift = Object.keys(DEFAULTS)
    .filter((k) => ref.assumptions[k] !== DEFAULTS[k])
    .map((k) => `${k}: file ${ref.assumptions[k]} vs DEFAULTS ${DEFAULTS[k]}`);

  // The three the brief names, plus everything else the record publishes: if
  // the model really is the same model, none of it should move either.
  const fields = [
    ['value_eur', TOL_EUR, (x) => x.value_eur],
    ['npv_eur', TOL_EUR, (x) => x.npv_eur],
    ['trainability', TOL_TRAIN, (x) => x.trainability],
    ['projected_value_eur', TOL_EUR, (x) => x.projected_value_eur],
    ['invested_eur', TOL_EUR, (x) => x.invested_eur],
    ['uplift_ppi', 0.005, (x) => x.uplift_ppi],
    ['irr', 5e-5, (x) => x.irr],
    ['moic', 5e-4, (x) => x.moic],
    ['risk.var95_eur', TOL_EUR, (x) => x.risk.var95_eur],
  ];
  const worst = new Map(fields.map(([f]) => [f, { d: 0, id: '—' }]));
  const failures = [];
  let compared = 0;

  for (const p of ref.players) {
    const want = ref.expected.get(p.id);
    if (!want) { failures.push(`${p.id}: absent from the reference`); continue; }
    const got = pricePlayer(p, a, {});
    compared++;
    for (const [f, tol, get] of fields) {
      const gv = get(got), wv = get(want);
      if (gv == null || wv == null) {
        // null is a value here (no IRR, no MOIC); the two must agree on that too
        if (gv !== wv) failures.push(`${p.id}  ${f}: browser ${gv} vs stage08 ${wv}`);
        continue;
      }
      const d = Math.abs(gv - wv);
      if (!(d <= tol)) {
        failures.push(`${p.id}  ${f}: browser ${gv} vs stage08 ${wv}  (Δ ${d})`);
      }
      const w = worst.get(f);
      if (d > w.d) worst.set(f, { d, id: p.id });
    }
  }

  // Aggregates too: the book has to foot, not just agree row by row.
  const mine = priceBook(ref.players, a, {});
  const aggLines = [];
  if (ref.portfolio) {
    for (const k of ['value_eur', 'invested_eur', 'npv_eur']) {
      const d = Math.abs(mine.portfolio[k] - ref.portfolio[k]);
      aggLines.push(`  portfolio.${k.padEnd(13)} browser ${fmtInt(mine.portfolio[k])}  stage08 ${fmtInt(ref.portfolio[k])}  Δ ${d}`);
      if (!(d <= TOL_EUR)) failures.push(`portfolio.${k}: Δ ${d}`);
    }
    if (ref.portfolio.irr != null) {
      const d = Math.abs((mine.portfolio.irr ?? 0) - ref.portfolio.irr);
      aggLines.push(`  portfolio.irr           browser ${mine.portfolio.irr}  stage08 ${ref.portfolio.irr}  Δ ${d.toFixed(6)}`);
      if (!(d <= 1e-4)) failures.push(`portfolio.irr: Δ ${d}`);
    }
  } else {
    aggLines.push(`  portfolio (no reference aggregate) browser NPV ${fmtInt(mine.portfolio.npv_eur)}`);
  }

  const out = [];
  out.push(`[reconcile] mode      ${ref.mode}`);
  out.push(`[reconcile] players   ${compared} compared`);
  out.push(`[reconcile] anchor €${ref.assumptions.anchor_eur} · beta ${ref.assumptions.beta} · `
    + `wacc ${ref.assumptions.wacc} · horizon ${ref.assumptions.horizon_years} · `
    + `dev €${ref.assumptions.dev_cost_eur} · intensity ${ref.assumptions.intensity} · `
    + `age ${ref.assumptions.age_default}`);
  if (drift.length) {
    out.push('[reconcile] note      the artifact was produced with non-default assumptions:');
    for (const d of drift) out.push(`              ${d}`);
    out.push('              compared at the artifact\'s assumptions, which is the honest test.');
  }
  for (const [f] of fields) {
    const w = worst.get(f);
    out.push(`[reconcile] max |Δ| ${f.padEnd(20)} ${w.d}  (${w.id})`);
  }
  out.push(...aggLines);
  process.stdout.write(`${out.join('\n')}\n`);

  if (failures.length) {
    process.stderr.write(`\n[reconcile] FAIL — ${failures.length} disagreement(s):\n`);
    for (const f of failures.slice(0, 40)) process.stderr.write(`  ${f}\n`);
    if (failures.length > 40) process.stderr.write(`  … ${failures.length - 40} more\n`);
    return 1;
  }
  process.stdout.write('[reconcile] PASS — capital.js reproduces stage08 value_eur, '
    + 'npv_eur and trainability to the euro\n');
  return 0;
}

const fmtInt = (v) => (v == null ? '—' : Math.round(v).toLocaleString('en-GB'));

process.exit(main());
