"""Deterministic engine: every number the agents use comes from here, never from the model.

Tools exposed to the agents (see TOOLS at the bottom):
  brand_pair_stats      which brand pairs co-occur more than chance (affinity lift), and audience sizes
  pair_detail           the evidence for one pair: audience, natural cross-rate, basket, margin, languages
  estimate_margin       expected incremental gross margin for a proposed action (planning estimate)
  check_policy          consent, contact-frequency, discount and budget rules -> eligible audience
  compare_options       several (channel, discount) options side by side, with test candidates and manager-feedback flags
  past_campaigns        what the desk has already sent, measured results, manager feedback and what it learned
The simulator and lift measurement run after a human approves (not agent tools).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict

import numpy as np
import pandas as pd

from .learning import TEST_RULES, CampaignMemory, chance_better
from .synthetic import B, TRUTH

ACTIVE_DAYS = 90
POLICY = {
    "max_discount": 0.15,          # above this, the action is blocked
    "min_days_since_contact": 7,   # contacted more recently -> excluded
    "max_contacts_30d": 4,         # contacted more often -> excluded
    "campaign_budget_aed": 50_000,  # max expected discount cost per campaign
    "global_holdout": 0.10,        # owner call: 10% of ALL customers never get cross-brand campaigns (programme control)
    "holdout_min": 0.10,           # control group is sized by a power calculation, within these bounds (owner call)
    "holdout_max": 0.50,
    "target_power": 0.80,          # chance of detecting the expected lift if it is real
    "z_alpha": 1.96,               # 95% confidence
    "channels": ["email", "sms", "app_push", "whatsapp"],
}
# Cost per message sent (AED), working assumptions for ROI: typical GCC rates, to replace with real contracts
SEND_COST = {"email": 0.01, "sms": 0.12, "app_push": 0.0, "whatsapp": 0.25}
CAMPAIGN_FIXED_COST = 500.0   # AED per campaign: creative, translation and setup time (working assumption)

# Planning assumption (would come from the group's past campaign tests; synthetic here):
# uplift ~ a little per point of affinity lift + a fixed amount per point of discount.
PLANNING = {"uplift_per_lift_point": 0.010, "uplift_per_discount": 0.10}  # deliberately ~30% conservative vs reality


def plan_holdout(n: int, uplift: float, base: float, basket: float, gm: float, discount: float) -> dict:
    """Smallest control-group share that detects the expected per-customer margin lift with the target power."""
    from statistics import NormalDist
    z_b = NormalDist().inv_cdf(POLICY["target_power"])
    m2 = np.exp(2 * 0.35 ** 2)                     # E[basket^2] / basket^2 for the lognormal basket spread
    p_t, p_h = base + uplift, base
    effect = basket * np.exp(0.35 ** 2 / 2) * (p_t * (gm - discount) - p_h * gm)
    var_t = p_t * (basket * (gm - discount)) ** 2 * m2 - (p_t * basket * (gm - discount)) ** 2
    var_h = p_h * (basket * gm) ** 2 * m2 - (p_h * basket * gm) ** 2
    for h in np.arange(POLICY["holdout_min"], POLICY["holdout_max"] + 1e-9, 0.05):
        se = np.sqrt(var_t / (n * (1 - h)) + var_h / (n * h)) if n > 0 else np.inf
        if effect > 0 and effect >= (POLICY["z_alpha"] + z_b) * se:
            return {"holdout_share": round(float(h), 2), "measurable": True,
                    "reason": f"smallest control group with {POLICY['target_power']:.0%} power to detect the expected lift"}
    return {"holdout_share": POLICY["holdout_max"], "measurable": False,
            "reason": "audience too small to detect the expected lift even with a 50% control group: "
                      "combine with another week or widen the audience"}


class Engine:
    def __init__(self, data: dict[str, pd.DataFrame]):
        self.brands = data["brands"].set_index("brand")
        self.customers = data["customers"].set_index("customer_id")
        self.tx = data["transactions"]
        bought = self.tx.groupby(["customer_id", "brand"]).size().unstack(fill_value=0) > 0
        self.bought = bought.reindex(columns=B, fill_value=False)
        last = self.tx.groupby("customer_id").days_ago.min()
        self.active = last <= ACTIVE_DAYS
        # deterministic, effectively random assignment by customer id (stable across runs)
        ids = self.customers.index.to_numpy()
        spend12 = self.tx[self.tx.days_ago <= 365].groupby("customer_id").amount_aed.sum().reindex(self.customers.index, fill_value=0)
        self.value_tier = pd.qcut(spend12.rank(method="first"), 3, labels=["Low value", "Mid value", "High value"]).astype(str)
        self.global_holdout = pd.Series((ids * 2654435761 % 1000) < POLICY["global_holdout"] * 1000, index=self.customers.index)
        self.memory = CampaignMemory()           # empty memory = exactly the planning assumption
        self._pair_stats = None
        self._details: dict = {}

    # ------------------------------------------------------------------ tools
    def brand_pair_stats(self, top: int = 10) -> list[dict]:
        if self._pair_stats is None:
            self._pair_stats = self._compute_pair_stats()
        return [dict(r) for r in self._pair_stats[:top]]

    def _compute_pair_stats(self) -> list[dict]:
        """Directional affinity lift for A -> B, measured on customers who already shop 2+ brands:
        share of A-home customers who also bought B, divided by the share of all other customers who bought B.
        (Home brand = where a customer shops most; it is what makes the lift directional.)"""
        multi_ids = self.bought.index[self.bought.sum(axis=1) >= 2]
        multi = self.bought.loc[multi_ids]
        home = self.customers.home_brand.reindex(multi_ids)
        out = []
        for a in B:
            in_a = multi[home == a]
            for b in B:
                if a == b or len(in_a) == 0:
                    continue
                others = multi[(home != a) & (home != b)]
                p_b = others[b].mean()
                lift = float(in_a[b].mean() / p_b) if p_b > 0 else 0.0
                aud = self._audience(a, b)
                out.append({"from_brand": a, "to_brand": b, "affinity_lift": round(lift, 2),
                            "multi_brand_evidence_n": int(len(in_a)),
                            "audience_size": int(len(aud))})
        out.sort(key=lambda r: -r["affinity_lift"])
        return out

    def compare_pairs(self, pairs: list[dict]) -> dict:
        """Side-by-side comparison of store pairs: each pair's affinity lift and audience, its rank on each, and its
        difference from the first pair listed, so the agents never subtract or compare numbers themselves."""
        stats = {(r["from_brand"], r["to_brand"]): r for r in self.brand_pair_stats(top=60)}
        rows = [dict(stats[(p["from_brand"], p["to_brand"])]) for p in pairs if (p["from_brand"], p["to_brand"]) in stats]
        if not rows:
            return {"pairs": []}
        ref = rows[0]
        by_lift = sorted(rows, key=lambda r: -r["affinity_lift"])
        by_aud = sorted(rows, key=lambda r: -r["audience_size"])
        for r in rows:
            r["rank_by_affinity_lift"] = by_lift.index(r) + 1
            r["rank_by_audience"] = by_aud.index(r) + 1
            r["audience_difference_vs_first"] = r["audience_size"] - ref["audience_size"]
            r["audience_ratio_vs_first"] = round(r["audience_size"] / ref["audience_size"], 2) if ref["audience_size"] else None
            r["lift_difference_vs_first"] = round(r["affinity_lift"] - ref["affinity_lift"], 2)
        return {"first_pair": f"{ref['from_brand']}->{ref['to_brand']}", "pairs": rows}

    def pair_detail(self, from_brand: str, to_brand: str) -> dict:
        if (from_brand, to_brand) not in self._details:
            self._details[(from_brand, to_brand)] = self._pair_detail(from_brand, to_brand)
        return dict(self._details[(from_brand, to_brand)])

    def _pair_detail(self, from_brand: str, to_brand: str) -> dict:
        aud = self._audience(from_brand, to_brand)
        c = self.customers.loc[aud]
        tb = self.brands.loc[to_brand]
        # natural cross-rate: share of from_brand-home customers whose FIRST to_brand purchase was in the last 90 days
        home = self.customers.index[self.customers.home_brand == from_brand]
        first_b = self.tx[(self.tx.customer_id.isin(home)) & (self.tx.brand == to_brand)].groupby("customer_id").days_ago.max()
        natural = float((first_b <= ACTIVE_DAYS).sum() / max(len(home), 1))
        stats = {r["to_brand"]: r for r in self.brand_pair_stats(top=60) if r["from_brand"] == from_brand}
        return {
            "from_brand": from_brand, "to_brand": to_brand,
            "affinity_lift": stats[to_brand]["affinity_lift"],
            "audience_size": int(len(aud)),
            "audience_definition": f"{from_brand} customers active in the last {ACTIVE_DAYS} days who have never bought {to_brand}",
            "natural_90d_cross_rate": round(natural, 4),
            "to_brand_avg_basket_aed": float(tb.avg_basket),
            "to_brand_gross_margin": float(tb.gross_margin),
            "language_mix": c.language.value_counts(normalize=True).round(2).to_dict(),
            "city_mix": c.city.value_counts(normalize=True).round(2).to_dict(),
            "consent_rates": {ch: round(float(c[f"consent_{ch}"].mean()), 2) for ch in POLICY["channels"]},
        }

    def estimate_margin(self, from_brand: str, to_brand: str, channel: str, discount: float,
                        audience_size: int | None = None) -> dict:
        """Planning estimate BEFORE sending. Starts from the planning assumption and is updated by measured results of
        past campaigns (see learning.py). Never uses the true uplift."""
        d = self.pair_detail(from_brand, to_brand)
        n = audience_size if audience_size is not None else d["audience_size"]
        uplift, uplift_sd = self.memory.predict(from_brand, to_brand, d["affinity_lift"], channel, discount)
        uplift = max(uplift, 0.0)
        basket, gm, base = d["to_brand_avg_basket_aed"], d["to_brand_gross_margin"], d["natural_90d_cross_rate"]
        hold = plan_holdout(n, uplift, base, basket, gm, discount)
        n_treated = int(n * (1 - hold["holdout_share"]))
        incr_margin = n_treated * uplift * basket * (gm - discount)
        # customers who would have bought anyway still redeem the discount: margin given away
        cannibal = n_treated * base * basket * discount
        disc_cost = n_treated * (base + uplift) * basket * discount
        send = n_treated * SEND_COST.get(channel, 0)
        margin = incr_margin - cannibal
        margin_sd = n_treated * uplift_sd * basket * (gm - discount)
        tried = self.memory.times_tried(channel=channel, to_store=to_brand)
        return {"from_brand": from_brand, "to_brand": to_brand, "channel": channel, "discount": discount,
                "treated": n_treated, "assumed_uplift_pp": round(uplift * 100, 2),
                "uplift_range_90_pp": [round(max(uplift - 1.645 * uplift_sd, 0) * 100, 2), round((uplift + 1.645 * uplift_sd) * 100, 2)],
                "estimate_source": (f"learned from {len(self.memory.campaigns)} past campaigns ({tried} on {channel} to {to_brand})"
                                    if self.memory.learn and self.memory.campaigns else "planning assumption (no campaign history yet)"),
                "expected_incremental_conversions": round(n_treated * uplift, 1),
                "expected_incremental_gross_margin_aed": round(margin, 0),
                "send_cost_aed": round(send, 0),
                "expected_net_margin_aed": round(margin - send, 0),
                "net_margin_range_90_aed": [round(margin - send - 1.645 * margin_sd, 0), round(margin - send + 1.645 * margin_sd, 0)],
                "_net_sd": margin_sd,
                "expected_discount_cost_aed": round(disc_cost, 0),
                "control_group": hold,
                "margin_withheld_by_control_aed": round(n * hold["holdout_share"] * uplift * basket * (gm - discount), 0),
                "note": "estimate before sending; the real number comes from the control group after sending"}

    def check_policy(self, from_brand: str, to_brand: str, channel: str, discount: float) -> dict:
        aud = self._audience(from_brand, to_brand)
        c = self.customers.loc[aud]
        violations = []
        if channel not in POLICY["channels"]:
            violations.append(f"unknown channel {channel}")
        if discount > POLICY["max_discount"]:
            violations.append(f"discount {discount:.0%} above the {POLICY['max_discount']:.0%} ceiling")
        excluded = {
            "no_consent": int((~c[f"consent_{channel}"]).sum()) if channel in POLICY["channels"] else len(c),
            "contacted_recently": int((c.days_since_last_contact < POLICY["min_days_since_contact"]).sum()),
            "contact_cap": int((c.contacts_last_30d > POLICY["max_contacts_30d"]).sum()),
            "global_holdout_not_contacted": int(self.global_holdout.reindex(c.index).sum()),
        }
        ok = c[f"consent_{channel}"] if channel in POLICY["channels"] else pd.Series(False, index=c.index)
        ok &= c.days_since_last_contact >= POLICY["min_days_since_contact"]
        ok &= c.contacts_last_30d <= POLICY["max_contacts_30d"]
        eligible = int(ok.sum())
        est = self.estimate_margin(from_brand, to_brand, channel, discount, eligible) if not violations else None
        if est and est["expected_discount_cost_aed"] > POLICY["campaign_budget_aed"]:
            violations.append(f"expected discount cost AED {est['expected_discount_cost_aed']:,.0f} above the "
                              f"AED {POLICY['campaign_budget_aed']:,} budget")
        if est:
            est = {k: v for k, v in est.items() if not k.startswith("_")}
        return {"passed": not violations, "violations": violations, "audience_before_rules": int(len(c)),
                "eligible_audience": eligible, "excluded_by_rule": excluded, "estimate_for_eligible": est,
                "manager_feedback_conflicts": self.memory.conflicts(from_brand, to_brand, channel, discount)}

    def compare_options(self, from_brand: str, to_brand: str, options: list[dict]) -> dict:
        """Evaluate several (channel, discount) options side by side, ranked by expected net margin (after send cost),
        with each option's gap to the best, how sure we are, past manager feedback it would repeat, and whether it is
        worth using this week's test slot on it. The agents never compare numbers themselves."""
        rows = []
        for o in options:
            ch, disc = o["channel"], float(o["discount"])
            pol = self.check_policy(from_brand, to_brand, ch, disc)
            est = None
            if pol["passed"]:
                est = self.estimate_margin(from_brand, to_brand, ch, disc, pol["eligible_audience"])
            est = est or {}
            rows.append({"channel": ch, "discount": disc, "passes_policy": pol["passed"], "violations": pol["violations"],
                         "conflicts_with_manager_feedback": pol["manager_feedback_conflicts"],
                         "eligible_audience": pol["eligible_audience"],
                         "expected_incremental_gross_margin_aed": est.get("expected_incremental_gross_margin_aed"),
                         "send_cost_aed": est.get("send_cost_aed"),
                         "expected_net_margin_aed": est.get("expected_net_margin_aed"),
                         "net_margin_range_90_aed": est.get("net_margin_range_90_aed"),
                         "times_tried": self.memory.times_tried(ch, to_brand, disc),
                         "expected_discount_cost_aed": est.get("expected_discount_cost_aed"),
                         "control_group_share": (est.get("control_group") or {}).get("holdout_share"),
                         "measurable": (est.get("control_group") or {}).get("measurable"),
                         "_sd": est.get("_net_sd", 0.0)})
        ok = [r for r in rows if r["passes_policy"] and not r["conflicts_with_manager_feedback"]]
        best = max(ok, key=lambda r: r["expected_net_margin_aed"]) if ok else None
        best_nd = max((r for r in ok if r["discount"] == 0), key=lambda r: r["expected_net_margin_aed"], default=None)
        tests_left = self.memory.tests_left if self.memory.learn else 0
        for r in rows:
            usable = best and r["passes_policy"] and not r["conflicts_with_manager_feedback"]
            r["gap_vs_best_aed"] = round(best["expected_net_margin_aed"] - r["expected_net_margin_aed"], 0) if usable else None
            r["share_of_best"] = (round(r["expected_net_margin_aed"] / best["expected_net_margin_aed"], 2)
                                  if usable and best["expected_net_margin_aed"] > 0 else None)
            r["chance_better_than_best"] = (round(chance_better(r["expected_net_margin_aed"], r["_sd"],
                                                                best["expected_net_margin_aed"], best["_sd"]), 2)
                                            if usable and r is not best else None)
            r["test_candidate"] = bool(usable and r is not best and tests_left > 0
                                       and r["times_tried"] <= TEST_RULES["max_times_tried"]
                                       and r["chance_better_than_best"] >= TEST_RULES["min_chance_better"]
                                       and r["gap_vs_best_aed"] <= TEST_RULES["max_expected_cost_share"] * max(best["expected_net_margin_aed"], 0))
        cands = [r for r in rows if r["test_candidate"]]
        # most informative test = highest optimistic case (top of the 90% range): favours options we know least about
        best_test = max(cands, key=lambda r: r["net_margin_range_90_aed"][1]) if cands else None
        pt = self.memory.planned_test
        if pt is not None:                       # this week's single test was already chosen across all pairs
            best_test = next((r for r in cands if pt["from_brand"] == from_brand and pt["to_brand"] == to_brand
                              and r["channel"] == pt["channel"] and r["discount"] == pt["discount"]), None)
        for r in rows:
            r["test_candidate"] = r is best_test          # at most one suggested test per pair
            r.pop("_sd")
        rows.sort(key=lambda r: -(r["expected_net_margin_aed"] if r["expected_net_margin_aed"] is not None else -1e9))
        return {"options": rows, "ranked_by": "expected net margin (incremental gross margin minus send cost)",
                "best": best and {"channel": best["channel"], "discount": best["discount"]},
                "best_no_discount": best_nd and {"channel": best_nd["channel"], "discount": 0.0},
                "discount_premium_over_best_no_discount_aed": (round(best["expected_net_margin_aed"]
                    - best_nd["expected_net_margin_aed"], 0) if best and best_nd else None),
                "suggested_test": best_test and {"channel": best_test["channel"], "discount": best_test["discount"],
                                                 "chance_better_than_best": best_test["chance_better_than_best"],
                                                 "expected_cost_vs_best_aed": best_test["gap_vs_best_aed"]},
                "tests_left_this_week": tests_left,
                "test_rules": f"at most {TEST_RULES['max_tests_per_week']} test a week; a test must have at least "
                              f"{TEST_RULES['min_chance_better']:.0%} chance of beating the best-known option and cost at most "
                              f"{TEST_RULES['max_expected_cost_share']:.0%} of its expected margin"}

    def plan_test(self, pairs: list[tuple[str, str]], options: list[dict]) -> dict | None:
        """Pick this week's single test across all of the week's pairs: the candidate with the highest optimistic case.
        Called once a week after the Analyst; compare_options then offers the test only on that pair."""
        self.memory.planned_test = None
        if not self.memory.learn or self.memory.tests_left == 0:
            return None
        best = None
        for a, b in pairs:
            t = self.compare_options(a, b, options)
            if t["suggested_test"]:
                row = next(r for r in t["options"] if r["channel"] == t["suggested_test"]["channel"]
                           and r["discount"] == t["suggested_test"]["discount"])
                if best is None or row["net_margin_range_90_aed"][1] > best["_ucb"]:
                    best = {"from_brand": a, "to_brand": b, **t["suggested_test"], "_ucb": row["net_margin_range_90_aed"][1]}
        self.memory.planned_test = best and {k: v for k, v in best.items() if k != "_ucb"}
        return self.memory.planned_test

    def past_campaigns(self, from_brand: str | None = None, to_brand: str | None = None) -> dict:
        """What the desk has already sent and learned: measured results vs what was predicted, manager feedback,
        and the learned message and discount effects compared with the planning assumption."""
        return self.memory.history(from_brand, to_brand)

    def store_12m_margin_per_new_customer(self, store: str) -> float:
        """Historical: average gross margin a cross-store customer (home store elsewhere) generates at `store` in the
        12 months after their first purchase there (first purchase at least 12 months ago). Used to project customer lifetime value."""
        t = self.tx[self.tx.brand == store]
        first = t.groupby("customer_id").days_ago.max()
        crossers = self.customers.index[self.customers.home_brand != store]
        first = first[first.index.isin(crossers)]          # only customers who crossed over from another store
        cohort = first[first >= 365].index
        tc = t[t.customer_id.isin(cohort)].merge(first.rename("first"), left_on="customer_id", right_index=True)
        win = tc[tc["first"] - tc.days_ago <= 365]
        spend = win.groupby("customer_id").amount_aed.sum().mean()
        return float(spend * self.brands.loc[store].gross_margin) if len(cohort) else 0.0

    # ------------------------------------------------------------------ after approval (not agent tools)
    def eligible_ids(self, from_brand: str, to_brand: str, channel: str) -> np.ndarray:
        c = self.customers.loc[self._audience(from_brand, to_brand)]
        ok = c[f"consent_{channel}"] & (c.days_since_last_contact >= POLICY["min_days_since_contact"]) \
            & (c.contacts_last_30d <= POLICY["max_contacts_30d"])
        return c.index[ok].to_numpy()

    def _audience(self, a: str, b: str) -> pd.Index:
        cust = self.customers
        mask = (cust.home_brand == a) & ~self.bought[b].reindex(cust.index, fill_value=False) & self.active.reindex(cust.index, fill_value=False)
        return cust.index[mask]


@dataclass
class Action:
    from_brand: str
    to_brand: str
    channel: str
    discount: float
    holdout_share: float = 0.20
    message_en: str = ""
    message_ar: str = ""


def simulate_send(engine: Engine, action: Action, seed: int = 11) -> pd.DataFrame:
    """Simulated 90-day outcome. Uses the planted TRUTH; this is the 'real world', not the engine."""
    rng = np.random.default_rng(seed)
    ids = engine.eligible_ids(action.from_brand, action.to_brand, action.channel)
    in_global = engine.global_holdout.reindex(ids).to_numpy()
    # campaign control = the global-holdout customers in this audience, topped up to the planned share if needed
    g = POLICY["global_holdout"]
    extra = max(action.holdout_share - g, 0) / (1 - g)
    treated = ~in_global & (rng.random(len(ids)) >= extra)
    base = TRUTH.base_rate(action.from_brand, action.to_brand)
    p = base + treated * TRUTH.uplift(action.from_brand, action.to_brand, action.channel, action.discount)
    converted = rng.random(len(ids)) < p
    tb = engine.brands.loc[action.to_brand]
    basket = np.where(converted, tb.avg_basket * rng.lognormal(0, 0.35, len(ids)), 0.0)
    discount = np.where(treated, action.discount, 0.0)
    margin = basket * (tb.gross_margin - discount)
    # day of first purchase at the new store within the 90-day window (responses cluster early after a send)
    scale = np.where(treated, 18.0, 40.0)            # truncated exponential within the 90-day window
    u = rng.random(len(ids)) * (1 - np.exp(-90 / scale))
    day = np.where(converted, np.clip(np.ceil(-scale * np.log(1 - u)), 1, 90), np.nan)
    c = engine.customers.loc[ids]
    return pd.DataFrame({"customer_id": ids, "treated": treated, "global_holdout": in_global, "converted": converted,
                         "conversion_day": day, "basket_aed": basket.round(2),
                         "discount_aed": (basket * discount).round(2), "gross_margin_aed": margin.round(2),
                         "city": c.city.values, "language": c.language.map({"en": "English", "ar": "Arabic"}).values,
                         "value_tier": engine.value_tier.reindex(ids).values,
                         "channel": action.channel, "campaign": f"{action.from_brand} to {action.to_brand}",
                         "to_store": action.to_brand})


def measure_lift(results: pd.DataFrame) -> dict:
    """Treated vs holdout: incremental gross margin per customer with a 95% confidence interval."""
    t, h = results[results.treated], results[~results.treated]
    diff = t.gross_margin_aed.mean() - h.gross_margin_aed.mean()
    se = np.sqrt(t.gross_margin_aed.var() / len(t) + h.gross_margin_aed.var() / len(h))
    n_t = len(t)
    from statistics import NormalDist
    p_value = 2 * (1 - NormalDist().cdf(abs(diff) / se)) if se > 0 else 1.0
    cr_t, cr_h = float(t.converted.mean()), float(h.converted.mean())
    rev_diff = t.basket_aed.mean() - h.basket_aed.mean() if "basket_aed" in t else 0.0
    disc = float(t.discount_aed.sum()) if "discount_aed" in t else 0.0
    ch = t.channel.iloc[0] if "channel" in t and len(t) and t.channel.nunique() == 1 else None
    send = float(sum(SEND_COST.get(c, 0) for c in t.channel)) if "channel" in t else 0.0
    n_campaigns = t.campaign.nunique() if "campaign" in t else 1
    cost = disc + send + CAMPAIGN_FIXED_COST * n_campaigns
    return {
        "p_value": round(float(p_value), 4),
        "cr_test": round(cr_t, 4), "cr_control": round(cr_h, 4),
        "uplift_pp": round((cr_t - cr_h) * 100, 2),
        "relative_uplift": round(cr_t / cr_h - 1, 2) if cr_h > 0 else None,
        "incremental_customers": round((cr_t - cr_h) * n_t, 1),
        "incremental_revenue_aed": round(float(rev_diff * n_t), 0),
        "discount_cost_aed": round(disc, 0), "send_cost_aed": round(send, 2),
        "roi": round(float(diff * n_t) / cost, 1) if cost > 0 else None,
        "channel": ch,
        "treated": int(n_t), "holdout": int(len(h)),
        "conversion_treated": round(float(t.converted.mean()), 4),
        "conversion_holdout": round(float(h.converted.mean()), 4),
        "incremental_margin_per_customer_aed": round(float(diff), 2),
        "ci95_per_customer_aed": [round(float(diff - 1.96 * se), 2), round(float(diff + 1.96 * se), 2)],
        "incremental_gross_margin_aed": round(float(diff * n_t), 0),
        "ci95_total_aed": [round(float((diff - 1.96 * se) * n_t), 0), round(float((diff + 1.96 * se) * n_t), 0)],
        "significant": bool(diff - 1.96 * se > 0),
    }


def measure_programme(all_results: list[pd.DataFrame]) -> dict:
    """Programme level: everyone contacted across all campaigns vs everyone held back (global + campaign controls)."""
    r = pd.concat(all_results, ignore_index=True)
    out = measure_lift(r)
    out["campaigns"] = len(all_results)
    return out


def true_incremental_margin_per_customer(engine: Engine, action: Action) -> float:
    """Ground truth for evaluation only: expected treated-minus-holdout margin per customer."""
    tb = engine.brands.loc[action.to_brand]
    base = TRUTH.base_rate(action.from_brand, action.to_brand)
    up = TRUTH.uplift(action.from_brand, action.to_brand, action.channel, action.discount)
    return float(tb.avg_basket * np.exp(0.35 ** 2 / 2) * ((base + up) * (tb.gross_margin - action.discount) - base * tb.gross_margin))


def action_dict(a: Action) -> dict:
    return asdict(a)
