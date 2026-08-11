#!/usr/bin/env python
"""Stage 08 — price the book.

Turns measured performance into an asset valuation. Everything in this file is
`modelled`: it is a stated set of assumptions applied to measured inputs, and
the point of writing it down as code is that a reader can argue with the
assumptions instead of guessing at them.

The thesis being modelled is the one the product exists to serve: buy athletic
capital that the market has not priced, develop it, sell it on. So the output is
not a single number but a position — what it costs, what it becomes, what that
is worth today, and what can go wrong.

    value        = anchor · e^(beta·(PPI−50)) · position · age · reliability
    trainability = f(mechanical headroom, age headroom, ceiling gap)
    projected    = the same valuation at the post-programme PPI and age
    NPV          = −acquisition − Σ dev cost/(1+r)^t + sale/(1+r)^H
    risk         = injury hazard from asymmetry and load, volatility from the
                   dispersion of a player's own observations

Two things are deliberately NOT inferred from footage:
  * AGE. It is the single biggest driver of a transfer price and no camera can
    see it. It enters as an assumption with a default, and the product marks it
    as the loudest modelled input it has.
  * The market anchor. It scales the whole book; it belongs to whoever knows the
    league the footage came from.

`web/src/scenes/capital.js` re-implements this model in the browser so the
assumptions can be moved live. The two must agree at the default assumptions —
`--check-web` prints the numbers a reconciliation test should compare.

    python pipeline/stage08_valuation.py
    python pipeline/stage08_valuation.py --anchor 4e6 --wacc 0.13 --horizon 4
    python pipeline/stage08_valuation.py --age-default 21
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from config import STORE, WEB_DATA

# ---------------------------------------------------------------------------
# assumptions

DEFAULTS = {
    "anchor_eur": 2_500_000.0,   # value of a cohort-median (PPI 50) outfielder
    "beta": 0.045,               # value elasticity per PPI point
    "wacc": 0.11,                # discount rate
    "horizon_years": 3.0,        # holding period
    "dev_cost_eur": 180_000.0,   # development spend per player per year
    "intensity": 1.0,            # programme intensity, 0.5 … 1.5
    "age_default": 23.0,         # assumed when unknown — which is always
    "max_uplift": 12.0,          # PPI points a full programme can add at most
    "uplift_tau": 2.2,           # years; uplift saturates as 1 − e^(−H/tau)
    "peak_age": 27.0,
    "age_width": 6.5,            # how fast value falls away from the peak
    "youth_premium": 0.035,      # per year below the peak, for resale runway
}

POSITION_MULT = {"FW": 1.35, "MF": 1.10, "DF": 0.90, "GK": 0.75}


def age_curve(age: float, a: dict) -> float:
    """A hump in value around the peak age, with a premium for youth.

    Transfer markets pay for remaining peak years, not just current output, so
    the curve is asymmetric: a 21-year-old at a given PPI is worth more than a
    31-year-old at the same PPI.
    """
    peak = math.exp(-((age - a["peak_age"]) ** 2) / (2 * a["age_width"] ** 2))
    runway = 1.0 + a["youth_premium"] * max(0.0, a["peak_age"] - age)
    return peak * runway


def reliability(confidence: float) -> float:
    """Thin evidence is a discount, not a rounding error.

    A player measured for twenty seconds gets 55% of the price their numbers
    would otherwise imply. This is the term that stops the book from being a
    ranking of who happened to sprint during the clip we had.
    """
    return 0.55 + 0.45 * max(0.0, min(1.0, confidence))


def value_of(ppi: float, position: str, age: float, confidence: float,
             a: dict) -> float:
    return (a["anchor_eur"]
            * math.exp(a["beta"] * (ppi - 50.0))
            * POSITION_MULT.get(position, 1.0)
            * age_curve(age, a)
            * reliability(confidence))


# ---------------------------------------------------------------------------
# trainability

def pct(p: dict, key: str) -> float | None:
    m = (p.get("metrics") or {}).get(key)
    if not m:
        return None
    return m.get("pct")


def trainability_of(p: dict, age: float, a: dict) -> tuple[float, list[dict]]:
    """0..100, with the components that produced it.

    Three things make a player worth developing:

      mechanical headroom — a limb asymmetry or a restricted range of motion is
        a deficit that a strength programme genuinely moves. High asymmetry is
        therefore *upside* here, which is why this term is not simply "better
        biomechanics score better";
      age headroom — adaptation falls with age;
      ceiling gap — the distance between what they currently produce and what
        their best pillar says they are physically capable of. A player whose
        athletic pillar is far ahead of their technical one has somewhere to go.
    """
    parts = []

    asym = pct(p, "asymmetry")
    # asymmetry's pct is direction-signed by stage07 (lower is better ⇒ high pct
    # = low asymmetry). Correctable deficit is therefore 1 − pct.
    mech = 0.0 if asym is None else (1.0 - asym)
    rom = [pct(p, k) for k in ("knee_rom", "hip_rom")]
    rom = [r for r in rom if r is not None]
    if rom:
        mech = 0.6 * mech + 0.4 * (1.0 - sum(rom) / len(rom))
    parts.append({"label": "Mechanical headroom", "value": round(mech, 3),
                  "weight": 0.40})

    age_head = max(0.0, min(1.0, (32.0 - age) / 14.0))
    parts.append({"label": "Age headroom", "value": round(age_head, 3),
                  "weight": 0.35})

    pil = p.get("pillars") or {}
    if pil:
        best, mean = max(pil.values()), sum(pil.values()) / len(pil)
        gap = max(0.0, min(1.0, (best - mean) / 40.0))
    else:
        gap = 0.0
    parts.append({"label": "Ceiling gap", "value": round(gap, 3), "weight": 0.25})

    score = sum(x["value"] * x["weight"] for x in parts) * 100.0
    return max(0.0, min(100.0, score)), parts


# ---------------------------------------------------------------------------
# risk

def risk_of(p: dict, value: float) -> dict:
    asym = pct(p, "asymmetry")
    load = pct(p, "accel_load")
    # Both are read as *hazard*: pronounced asymmetry under a high mechanical
    # workload is the combination sports-medicine literature associates with
    # soft-tissue injury. We are not diagnosing anyone; this is a risk weight.
    injury = 0.10
    if asym is not None:
        injury += 0.25 * (1.0 - asym)
    if load is not None:
        injury += 0.15 * load
    injury = max(0.0, min(1.0, injury))

    # Volatility: how much this player's own metrics disagree across the
    # observations we have. Few observations ⇒ we do not know ⇒ high.
    sds, n = [], 0
    for m in (p.get("metrics") or {}).values():
        if m and m.get("sd") is not None and m.get("v"):
            try:
                sds.append(abs(m["sd"] / m["v"]))
                n += 1
            except ZeroDivisionError:
                pass
    disp = (sum(sds) / n) if n else 0.35
    thin = 1.0 - max(0.0, min(1.0, p.get("confidence", 0.0)))
    volatility = max(0.05, min(0.9, 0.5 * disp + 0.5 * thin))

    var95 = value * min(0.95, 1.645 * volatility * 0.35 + 0.45 * injury)
    return {"injury": round(injury, 3), "volatility": round(volatility, 3),
            "var95_eur": round(var95)}


# ---------------------------------------------------------------------------
# cash flows

def irr(flows: list[float], lo=-0.95, hi=5.0, iters=200) -> float | None:
    """Bisection on NPV. Returns None when the sign never changes."""
    def npv(r):
        return sum(f / (1.0 + r) ** t for t, f in enumerate(flows))
    a, b = npv(lo), npv(hi)
    if a * b > 0:
        return None
    for _ in range(iters):
        mid = 0.5 * (lo + hi)
        m = npv(mid)
        if a * m <= 0:
            hi, b = mid, m
        else:
            lo, a = mid, m
    return 0.5 * (lo + hi)


def price_player(p: dict, a: dict, ages: dict) -> dict:
    age = float(ages.get(p["id"], a["age_default"]))
    age_src = "supplied" if p["id"] in ages else "modelled"
    ppi = p.get("ppi") or 50.0
    conf = p.get("confidence") or 0.0
    pos = p.get("position") or "MF"

    value = value_of(ppi, pos, age, conf, a)
    train, train_parts = trainability_of(p, age, a)

    H = a["horizon_years"]
    uplift = (a["max_uplift"] * (train / 100.0) * a["intensity"]
              * (1.0 - math.exp(-H / a["uplift_tau"])))
    proj_ppi = min(99.0, ppi + uplift)
    # confidence improves simply by watching them for another season
    proj_conf = min(1.0, conf + 0.35 * (1.0 - conf))
    proj_value = value_of(proj_ppi, pos, age + H, proj_conf, a)

    # Yearly flows: buy now, spend to develop, sell at the horizon.
    #
    years = int(round(H))
    flows = [-value]
    for t in range(1, years + 1):
        f = -a["dev_cost_eur"] * a["intensity"]
        if t == years:
            f += proj_value
        flows.append(f)
    r = a["wacc"]
    npv = sum(f / (1.0 + r) ** t for t, f in enumerate(flows))
    invested = value + a["dev_cost_eur"] * a["intensity"] * years
    moic = proj_value / invested if invested > 0 else None
    rate = irr(flows)

    risk = risk_of(p, value)

    # what is driving this price: decompose the exponent by pillar
    pil = p.get("pillars") or {}
    drivers = []
    if pil:
        tot = sum(abs(v - 50.0) for v in pil.values()) or 1.0
        for k, v in sorted(pil.items(), key=lambda kv: -abs(kv[1] - 50.0)):
            drivers.append({"label": k.title(),
                            "contribution": round((v - 50.0) / tot, 3)})

    return {
        "id": p["id"],
        "label": p.get("label"),
        "position": pos,
        "age": age, "age_src": age_src,
        "ppi": round(ppi, 2),
        "confidence": round(conf, 3),
        "value_eur": round(value),
        "trainability": round(train, 1),
        "trainability_parts": train_parts,
        "uplift_ppi": round(uplift, 2),
        "projected_ppi": round(proj_ppi, 2),
        "projected_value_eur": round(proj_value),
        "uplift_pct": (round(proj_value / value - 1.0, 4) if value else None),
        "npv_eur": round(npv),
        "irr": (round(rate, 4) if rate is not None else None),
        "moic": (round(moic, 3) if moic else None),
        "invested_eur": round(invested),
        "flows_eur": [round(f) for f in flows],
        "risk": risk,
        "drivers": drivers[:5],
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    for k, v in DEFAULTS.items():
        ap.add_argument(f"--{k.replace('_', '-')}", type=float, default=v)
    ap.add_argument("--ages", type=str, default=None,
                    help='JSON file of {"KA-0001": 22, …} known ages')
    ap.add_argument("--check-web", action="store_true",
                    help="print the reconciliation figures for capital.js")
    args = ap.parse_args()

    a = {k: getattr(args, k) for k in DEFAULTS}
    ages = json.loads(Path(args.ages).read_text()) if args.ages else {}

    src = STORE / "players.json"
    if not src.exists():
        raise SystemExit(f"{src} missing — run stage07_profiles.py first")
    book = json.loads(src.read_text())
    players = book.get("players", [])
    if not players:
        raise SystemExit("no players in store/players.json")

    priced = [price_player(p, a, ages) for p in players]
    priced.sort(key=lambda x: -x["value_eur"])

    total_val = sum(x["value_eur"] for x in priced)
    total_inv = sum(x["invested_eur"] for x in priced)
    total_npv = sum(x["npv_eur"] for x in priced)
    n_years = int(round(a["horizon_years"]))
    agg = [0.0] * (n_years + 1)
    for x in priced:
        for t, f in enumerate(x["flows_eur"]):
            agg[t] += f
    port_irr = irr(agg)

    out = {
        "assumptions": a,
        "position_multipliers": POSITION_MULT,
        "generated_from": str(src),
        "players": priced,
        "portfolio": {
            "n": len(priced),
            "value_eur": round(total_val),
            "invested_eur": round(total_inv),
            "npv_eur": round(total_npv),
            "irr": (round(port_irr, 4) if port_irr is not None else None),
            "flows_eur": [round(f) for f in agg],
        },
        "provenance": "modelled",
    }

    STORE.mkdir(parents=True, exist_ok=True)
    WEB_DATA.mkdir(parents=True, exist_ok=True)
    (STORE / "valuation.json").write_text(json.dumps(out, indent=1))
    (WEB_DATA / "valuation.json").write_text(json.dumps(out))
    print(f"[valuation] {len(priced)} players priced")
    print(f"[valuation] book €{total_val/1e6:.1f}m  invested €{total_inv/1e6:.1f}m  "
          f"NPV €{total_npv/1e6:.1f}m  IRR "
          f"{('%.1f%%' % (port_irr*100)) if port_irr is not None else '—'}")
    print(f"{'id':10s} {'pos':4s} {'PPI':>6s} {'train':>6s} {'value':>12s} "
          f"{'proj':>12s} {'NPV':>12s}")
    for x in priced[:15]:
        print(f"{x['id']:10s} {x['position']:4s} {x['ppi']:6.1f} "
              f"{x['trainability']:6.1f} {x['value_eur']:12,d} "
              f"{x['projected_value_eur']:12,d} {x['npv_eur']:12,d}")

    if args.check_web:
        print("\n-- reconciliation targets for web/src/scenes/capital.js --")
        print(json.dumps({"assumptions": a,
                          "sample": priced[:3]}, indent=1)[:2000])
    return 0


if __name__ == "__main__":
    sys.exit(main())
