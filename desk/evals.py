"""Evaluation: score the desk against the answer key that only a synthetic world can give us.

Because the customer data is synthetic, we know what a real company never would: which store pairs really have
affinity (synthetic.TRUTH) and how much a message, channel or discount really moves conversion.

Scores (owner calls, Nov 2026):
- Analyst, graded 0-100%: 70% weight on "are the 3 picks real planted patterns" (+1 per real pick, -1 for picking the
  planted non-opportunity), 30% weight on "are they the 3 strongest".
- Strategist, share of best: the TRUE net margin of the chosen campaign as a % of the best campaign that was possible
  (any channel, 0/5/10/15% discount, within policy and within what the manager accepts). The gap is split into
  "agent error" (it didn't pick what its own tools ranked best) and "estimate error" (the tools' estimates were wrong).
- Reported with no weight: number-check pass rate, cost and seconds per cycle.
"""
from __future__ import annotations

import statistics as stats
from typing import Callable

from .engine import CAMPAIGN_FIXED_COST, POLICY, SEND_COST, Action, Engine, true_incremental_margin_per_customer
from .synthetic import B, TRUTH

TOP_N = 3
DISCOUNTS = [0.0, 0.05, 0.10, 0.15]
GRID = [{"channel": ch, "discount": d} for ch in POLICY["channels"] for d in DISCOUNTS]


def answer_key() -> dict:
    aff = {(a, b): float(TRUTH.affinity[B.index(a), B.index(b)]) for a in B for b in B if a != b}
    real = sorted((p for p, v in aff.items() if v >= 2.0), key=lambda p: -aff[p])
    return {"real": real, "strongest": real[:TOP_N], "fake": [p for p, v in aff.items() if v < 1.0], "affinity": aff}


def score_analyst(opportunities: list[dict]) -> dict:
    key = answer_key()
    picks = [(o["from_brand"], o["to_brand"]) for o in opportunities[:TOP_N]]
    points = sum(1 if p in key["real"] else -1 if p in key["fake"] else 0 for p in picks)
    coverage = len(set(picks) & set(key["strongest"])) / TOP_N
    return {"picks": [f"{a}→{b}" for a, b in picks], "score": round(0.7 * max(points, 0) / TOP_N + 0.3 * coverage, 3),
            "real_picks": sum(p in key["real"] for p in picks), "strongest_found": len(set(picks) & set(key["strongest"])),
            "found_top_pattern": key["strongest"][0] in picks, "picked_fake": any(p in key["fake"] for p in picks)}


def true_uplift(a: str, b: str, channel: str, discount: float) -> float:
    return TRUTH.uplift(a, b, channel, discount)


def true_net_margin(engine: Engine, a: str, b: str, channel: str, discount: float) -> dict:
    """TRUE expected incremental gross margin (AED) of sending to the eligible audience, minus send and setup cost."""
    pol = engine.check_policy(a, b, channel, discount)
    n = pol["eligible_audience"]
    per = true_incremental_margin_per_customer(engine, Action(a, b, channel, discount))
    return {"passed": pol["passed"], "eligible": n, "true": n * (per - SEND_COST.get(channel, 0)) - CAMPAIGN_FIXED_COST,
            "planned": (pol["estimate_for_eligible"] or {}).get("expected_net_margin_aed")}


def best_possible(engine: Engine, a: str, b: str, allowed: Callable[[dict], bool] | None = None) -> dict | None:
    rows = [{**g, **true_net_margin(engine, a, b, g["channel"], g["discount"])} for g in GRID]
    ok = [r for r in rows if r["passed"] and (allowed is None or allowed({"from_brand": a, "to_brand": b, **r}))]
    return max(ok, key=lambda r: r["true"]) if ok else None


def score_action(engine: Engine, action: dict, allowed: Callable[[dict], bool] | None = None) -> dict:
    a, b = action["from_brand"], action["to_brand"]
    best = best_possible(engine, a, b, allowed)
    chosen = true_net_margin(engine, a, b, action["channel"], float(action["discount"]))
    ok = chosen["passed"] and (allowed is None or allowed(action))
    share = (max(chosen["true"], 0) / best["true"] if best and best["true"] > 0 else float(ok)) if ok else 0.0
    out = {"pair": f"{a}→{b}", "chosen": f"{action['channel']} {float(action['discount']):.0%}", "acceptable": ok,
           "true_net_margin_aed": round(chosen["true"]), "share_of_best": round(min(share, 1.0), 3)}
    if best:
        out |= {"best": f"{best['channel']} {best['discount']:.0%}", "best_true_net_margin_aed": round(best["true"])}
    return out


def belief_error_pp(engine: Engine, pairs: list[tuple[str, str]]) -> float:
    """How wrong the desk's beliefs are: mean |estimated - true uplift| over every channel x discount option for the
    given pairs, in percentage points."""
    errs = []
    for a, b in pairs:
        lift = engine.pair_detail(a, b)["affinity_lift"]
        for g in GRID:
            est, _ = engine.memory.predict(a, b, lift, g["channel"], g["discount"])
            errs.append(abs(max(est, 0) - true_uplift(a, b, g["channel"], g["discount"])) * 100)
    return round(stats.mean(errs), 3)


def score_cycle(engine: Engine, cycle: dict) -> dict:
    an = score_analyst(cycle["analyst"]["output"]["opportunities"])
    acts = [score_action(engine, s["output"]) for s in cycle["strategist"]]
    checks = cycle["meta"].get("checks") or {}
    faithful = None
    if checks.get("analyst"):
        faithful = all([checks["analyst"]["faithful"], *[c["faithful"] for c in checks["strategist"]]])
    return {"analyst": an, "strategist": acts, "numbers_faithful": faithful,
            "strategist_score": round(stats.mean(x["share_of_best"] for x in acts), 3) if acts else 0.0}
