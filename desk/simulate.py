"""12-week simulation: does the desk get better from its own results?

Runs the desk week after week. Each week the agents propose 3 campaigns, a simulated manager approves or rejects each
one (with a reason), approved campaigns are "sent" in the synthetic world and measured against their control group,
and the results go into the desk's memory. The same 12 weeks are also run with learning switched OFF (the static
planning assumption, i.e. a traditional rules-based recommender), so the difference is the value of learning.

Simplification, stated plainly: each week's audience is treated as a fresh cohort of the same size (new customers
become eligible as others convert or age out), so audiences don't shrink over the 12 weeks.

    python -m desk.simulate                 # mock agents (free, ~1 min): both arms, saves runs/learning/mock.json
    python -m desk.simulate --live          # real agents in the learning arm (~12 Claude cycles, roughly $2-3)
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import statistics as stats
import zlib
from pathlib import Path

from .agents import GRID, plan_action, run_agent, mock_analyst, ANALYST_SYSTEM, TOP_N, cost_usd, MODEL
from .engine import Action, Engine, measure_lift, simulate_send
from .evals import score_action, score_analyst, true_uplift
from .learning import CampaignMemory

OUT = Path(__file__).resolve().parents[1] / "runs" / "learning"


class SimManager:
    """A customer growth manager with two preferences the desk is never told up front; it only hears them as
    rejection reasons. (Hidden rules, so we can test whether the desk adapts to human feedback.)"""
    RULES = [
        {"reason": "discount_too_high", "note": "Margin pressure this quarter: 10% off is our ceiling.",
         "test": lambda a: float(a["discount"]) > 0.10 + 1e-9},
        {"reason": "wrong_channel", "note": "Beauty keeps WhatsApp for VIP clienteling only.",
         "test": lambda a: a["to_brand"] == "Beauty" and a["channel"] == "whatsapp"},
    ]

    def review(self, action: dict) -> dict | None:
        for r in self.RULES:
            if r["test"](action):
                return {"reason": r["reason"], "note": r["note"]}
        return None

    def allows(self, action: dict) -> bool:
        return self.review(action) is None


def _seed(*parts) -> int:
    return zlib.crc32("|".join(map(str, parts)).encode())


def run_arm(engine: Engine, weeks: int = 12, learn: bool = True, live: bool = False, model: str | None = None,
            progress: bool = False, seed: int = 0) -> dict:
    engine.memory = CampaignMemory(learn=learn)
    mgr = SimManager()
    rows, cost = [], 0.0
    for w in range(1, weeks + 1):
        engine.memory.new_week(w)
        if progress and (live or w in (1, weeks)):
            print(f"[{'learning' if learn else 'static'}{' live' if live else ''} world {seed}] week {w}", flush=True)
        if live:
            an = run_agent(engine, ANALYST_SYSTEM, f"Week {w}. Find this week's top {TOP_N} cross-brand opportunities.",
                           ["brand_pair_stats", "pair_detail", "compare_pairs"], model=model)
            cost += cost_usd(an["usage"], model or MODEL) or 0
        else:
            an = mock_analyst(engine)
        opps = an["output"]["opportunities"][:TOP_N]
        engine.plan_test([(o["from_brand"], o["to_brand"]) for o in opps], GRID)
        week = {"week": w, "analyst": score_analyst(opps)["picks"], "campaigns": [], "rejections": []}
        for i, o in enumerate(opps):
            feedback = None
            for attempt in range(2):                      # one re-plan after a rejection, then skip the pair this week
                res = plan_action(engine, o, mock=not live, model=model, feedback=feedback)
                cost += cost_usd(res.get("usage") or {}, model or MODEL) or 0
                act = res["output"]
                verdict = mgr.review(act)
                if verdict is None:
                    break
                engine.memory.reject(w, act, verdict["reason"], verdict["note"])
                week["rejections"].append({"pair": f"{act['from_brand']}→{act['to_brand']}",
                                           "proposed": f"{act['channel']} {float(act['discount']):.0%}", **verdict})
                feedback = f"{verdict['reason']}: {verdict['note']}"
                act = None
            if act is None:
                continue
            a, b = act["from_brand"], act["to_brand"]
            lift = engine.pair_detail(a, b)["affinity_lift"]
            sent = simulate_send(engine, Action(a, b, act["channel"], float(act["discount"]),
                                                holdout_share=float(act.get("control_group_share") or 0.2)),
                                 seed=_seed(seed, w, a, b, act["channel"], act["discount"]))
            m = measure_lift(sent)
            rec = engine.memory.record(w, act, lift, m, is_test=bool(act.get("is_test")))
            sc = score_action(engine, act, allowed=mgr.allows)
            week["campaigns"].append({
                "pair": f"{a}→{b}", "channel": act["channel"], "discount": float(act["discount"]),
                "is_test": bool(act.get("is_test")), "learning_note": act.get("learning_note", ""),
                "test_reason": act.get("test_reason", ""), "rationale": act.get("rationale", ""),
                "predicted_uplift_pp": round(rec["predicted_uplift"] * 100, 2),
                "measured_uplift_pp": round(rec["measured_uplift"] * 100, 2),
                "true_uplift_pp": round(true_uplift(a, b, act["channel"], float(act["discount"])) * 100, 2),
                "measured_incremental_margin_aed": m["incremental_gross_margin_aed"], "significant": m["significant"],
                "true_net_margin_aed": sc["true_net_margin_aed"], "best_possible": sc.get("best"),
                "best_true_net_margin_aed": sc.get("best_true_net_margin_aed"), "share_of_best": sc["share_of_best"]})
        c = week["campaigns"]
        week |= {"share_of_best": round(stats.mean(x["share_of_best"] for x in c), 3) if c else 0.0,
                 "true_net_margin_aed": sum(x["true_net_margin_aed"] for x in c),
                 "best_possible_net_margin_aed": sum(x["best_true_net_margin_aed"] or 0 for x in c),
                 "measured_margin_aed": sum(x["measured_incremental_margin_aed"] for x in c),
                 "forecast_error_pp": round(stats.mean(abs(x["predicted_uplift_pp"] - x["true_uplift_pp"]) for x in c), 3) if c else None,
                 "tests": sum(x["is_test"] for x in c),
                 "rejected": len(week["rejections"])}
        rows.append(week)
    return {"learn": learn, "live": live, "weeks": rows, "memory": engine.memory.to_dict(),
            "learned_effects": engine.memory.learned_effects(), "agent_cost_usd": round(cost, 2),
            "seed": seed}


def summarise(learning: dict, static: dict) -> dict:
    def tot(arm, k, wk=None):
        return sum(w[k] for w in arm["weeks"] if wk is None or w["week"] in wk)
    last4 = set(range(len(learning["weeks"]) - 3, len(learning["weeks"]) + 1))
    return {
        "weeks": len(learning["weeks"]),
        "learning_true_net_margin_aed": tot(learning, "true_net_margin_aed"),
        "static_true_net_margin_aed": tot(static, "true_net_margin_aed"),
        "extra_margin_from_learning_aed": tot(learning, "true_net_margin_aed") - tot(static, "true_net_margin_aed"),
        "learning_share_of_best_avg": round(stats.mean(w["share_of_best"] for w in learning["weeks"]), 3),
        "static_share_of_best_avg": round(stats.mean(w["share_of_best"] for w in static["weeks"]), 3),
        "learning_share_of_best_last_4_weeks": round(stats.mean(w["share_of_best"] for w in learning["weeks"] if w["week"] in last4), 3),
        "static_share_of_best_last_4_weeks": round(stats.mean(w["share_of_best"] for w in static["weeks"] if w["week"] in last4), 3),
        "forecast_error_first_4_weeks_pp": round(stats.mean(w["forecast_error_pp"] for w in learning["weeks"][:4]), 3),
        "forecast_error_last_4_weeks_pp": round(stats.mean(w["forecast_error_pp"] for w in learning["weeks"][-4:]), 3),
        "static_forecast_error_pp": round(stats.mean(w["forecast_error_pp"] for w in static["weeks"]), 3),
        "rejections_learning": [w["rejected"] for w in learning["weeks"]],
        "rejections_static": [w["rejected"] for w in static["weeks"]],
        "tests_run": tot(learning, "tests"),
    }


def run(weeks: int = 12, live: bool = False, model: str | None = None, progress: bool = True, seeds: int = 5) -> dict:
    """Static arm once (its decisions don't depend on outcomes). Learning arm: with mock agents, several random worlds
    (different campaign outcomes) so we report a range, not a lucky run; the median world is the one shown in detail.
    With live agents, one world (seed 0)."""
    from .synthetic import generate
    engine = Engine(generate())
    static = run_arm(engine, weeks, learn=False, live=False, progress=progress)
    arms = []
    for sd in range(1 if live else seeds):
        arms.append(run_arm(engine, weeks, learn=True, live=live, model=model, progress=progress, seed=sd))
    sums = [summarise(a, static) for a in arms]
    order = sorted(range(len(arms)), key=lambda i: sums[i]["extra_margin_from_learning_aed"])
    mid = order[len(order) // 2]
    extra = [s["extra_margin_from_learning_aed"] for s in sums]
    out = {"created": dt.datetime.now().isoformat(timespec="seconds"), "agents": (model or MODEL) if live else "mock",
           "summary": sums[mid], "learning": arms[mid], "static": static,
           "across_worlds": {"worlds": len(arms), "shown_world_seed": arms[mid]["seed"],
                             "extra_margin_aed": extra, "extra_margin_median_aed": sorted(extra)[len(extra) // 2],
                             "extra_margin_min_aed": min(extra), "extra_margin_max_aed": max(extra),
                             "positive_in": sum(e > 0 for e in extra),
                             "forecast_error_last_4_weeks_pp": [s["forecast_error_last_4_weeks_pp"] for s in sums]},
           "manager_rules_hidden_from_desk": [{"reason": r["reason"], "note": r["note"]} for r in SimManager.RULES]}
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / ("live.json" if live else "mock.json")
    path.write_text(json.dumps(out, indent=1, ensure_ascii=False, default=str), encoding="utf-8")
    out["path"] = str(path)
    return out


def main():
    ap = argparse.ArgumentParser(description="Run the desk for N simulated weeks, with and without learning.")
    ap.add_argument("--weeks", type=int, default=12)
    ap.add_argument("--live", action="store_true", help="real Claude agents in the learning arm (costs a few dollars)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--seeds", type=int, default=5, help="random worlds for the mock learning arm")
    a = ap.parse_args()
    print("Loading the synthetic customer base…", flush=True)
    r = run(a.weeks, a.live, a.model, seeds=a.seeds)
    s = r["summary"]
    print(f"\nOver {s['weeks']} weeks, true net margin: learning AED {s['learning_true_net_margin_aed']:,.0f} vs "
          f"static AED {s['static_true_net_margin_aed']:,.0f} (+AED {s['extra_margin_from_learning_aed']:,.0f})")
    print(f"Share of best possible, last 4 weeks: learning {s['learning_share_of_best_last_4_weeks']:.0%} vs "
          f"static {s['static_share_of_best_last_4_weeks']:.0%}")
    print(f"Forecast error (predicted vs true uplift of campaigns sent): first 4 weeks {s['forecast_error_first_4_weeks_pp']:.2f}pp "
          f"-> last 4 weeks {s['forecast_error_last_4_weeks_pp']:.2f}pp (static: {s['static_forecast_error_pp']:.2f}pp); tests run: {s['tests_run']}")
    print(f"Manager rejections per week (learning): {s['rejections_learning']}")
    if r["learning"]["agent_cost_usd"]:
        print(f"Agent cost: ${r['learning']['agent_cost_usd']:.2f}")
    aw = r["across_worlds"]
    if aw["worlds"] > 1:
        print(f"Across {aw['worlds']} random worlds: extra margin {aw['extra_margin_aed']} (positive in {aw['positive_in']}); "
              f"showing the median world (seed {aw['shown_world_seed']}).")
    print("Saved", r["path"])


if __name__ == "__main__":
    main()
