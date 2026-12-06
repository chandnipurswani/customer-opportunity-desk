"""Campaign memory: how the desk learns from what it has already sent.

Owner calls (Dec 2026):
- The ENGINE learns, the agents explain. Each measured campaign result updates the uplift estimates with a small
  Bayesian model (no AI involved in the maths). The agents read the history through a `past_campaigns` tool and say
  what it changed.
- Small test budget: at most one "test" a week. A test is a campaign that is not the best-known option, chosen only when
  there is a real chance it is better and the expected short-term cost is small. Tests are labelled for the manager.
- The manager can reject a proposal with a reason. Reasons are stored and future options that conflict with them are
  flagged, so the desk stops proposing what the manager has already turned down.

The model
---------
Expected conversion uplift for a campaign from store A to store B on channel c with discount d:

    uplift = m[A->B]  +  o[c]  +  k[B] * d

m[A->B]: how much a relevant message moves this pair's shoppers (starts at the planning assumption, 0.010 per point of
         affinity lift above 1)
o[c]:    how much better or worse channel c works than average (starts at 0: the plan assumes channels are equal)
k[B]:    how much a discount moves shoppers of store B (starts at 0.10 for every store)

Each campaign's measured uplift (treated minus control conversion, with its standard error) updates all three by
standard Bayesian linear regression, so small noisy campaigns move the estimates less than big clean ones, and
estimates nobody has tested stay at the plan with a wide range.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from statistics import NormalDist

import numpy as np

CHANNELS = ["email", "sms", "app_push", "whatsapp"]
STORES = ["Fashion", "Home", "Sports", "Beauty", "Kids", "Electronics"]
PRIOR = {"message_per_lift_point": 0.010, "message_sd": 0.006, "channel": 0.0, "channel_sd": 0.004,
         "discount": 0.10, "discount_sd": 0.07}
TEST_RULES = {"max_tests_per_week": 1, "min_chance_better": 0.15, "max_expected_cost_share": 0.40, "max_times_tried": 1}
REJECTION_REASONS = {
    "discount_too_high": "Discount too high",
    "wrong_channel": "Wrong channel for this store",
    "not_now": "Not this week (timing / brand calendar)",
    "other": "Other",
}


@dataclass
class CampaignMemory:
    learn: bool = True                           # False = static planning assumption (the baseline we compare against)
    campaigns: list[dict] = field(default_factory=list)
    rejections: list[dict] = field(default_factory=list)
    week: int = 1
    tests_used_this_week: int = 0
    planned_test: dict | None = None             # the one test chosen for this week across all pairs (engine.plan_test)

    def __post_init__(self):
        self.pairs: dict[str, float] = {}           # "A->B" -> prior message effect (from its affinity lift)
        for c in self.campaigns:
            self.pairs.setdefault(c["pair"], c["_prior_message"])
        self._fit()

    # ------------------------------------------------------------------ model
    def _index(self) -> tuple[list[str], np.ndarray, np.ndarray]:
        names = [f"channel:{c}" for c in CHANNELS] + [f"discount:{s}" for s in STORES] + [f"pair:{p}" for p in self.pairs]
        mu0 = np.array([PRIOR["channel"]] * len(CHANNELS) + [PRIOR["discount"]] * len(STORES) + list(self.pairs.values()))
        sd0 = np.array([PRIOR["channel_sd"]] * len(CHANNELS) + [PRIOR["discount_sd"]] * len(STORES)
                       + [PRIOR["message_sd"]] * len(self.pairs))
        return names, mu0, sd0

    def _register(self, from_brand: str, to_brand: str, lift: float) -> str:
        key = f"{from_brand}->{to_brand}"
        if key not in self.pairs:
            self.pairs[key] = PRIOR["message_per_lift_point"] * max(lift - 1, 0)
            self._fit()
        return key

    def _x(self, pair: str, channel: str, to_store: str, discount: float) -> np.ndarray:
        x = np.zeros(len(CHANNELS) + len(STORES) + len(self.pairs))
        x[CHANNELS.index(channel)] = 1.0
        x[len(CHANNELS) + STORES.index(to_store)] = discount
        x[len(CHANNELS) + len(STORES) + list(self.pairs).index(pair)] = 1.0
        return x

    def _fit(self):
        self.names, mu0, sd0 = self._index()
        prec0 = np.diag(1 / sd0 ** 2)
        prec, b = prec0.copy(), prec0 @ mu0
        if self.learn:
            for c in self.campaigns:
                x, var = self._x(c["pair"], c["channel"], c["to_brand"], c["discount"]), max(c["uplift_se"], 1e-4) ** 2
                prec += np.outer(x, x) / var
                b += x * c["measured_uplift"] / var
        self.cov = np.linalg.inv(prec)
        self.mu = self.cov @ b
        self.mu0, self.sd0 = mu0, sd0

    def predict(self, from_brand: str, to_brand: str, lift: float, channel: str, discount: float) -> tuple[float, float]:
        key = self._register(from_brand, to_brand, lift)
        x = self._x(key, channel, to_brand, discount)
        return float(x @ self.mu), float(np.sqrt(max(x @ self.cov @ x, 0)))

    def times_tried(self, channel: str | None = None, to_store: str | None = None, discount: float | None = None) -> int:
        return sum(1 for c in self.campaigns if (channel is None or c["channel"] == channel)
                   and (to_store is None or c["to_brand"] == to_store)
                   and (discount is None or abs(c["discount"] - discount) < 1e-9))

    # ------------------------------------------------------------------ recording
    def record(self, week: int, action: dict, lift: float, measurement: dict, is_test: bool = False) -> dict:
        """Store one measured campaign and re-fit. `measurement` is engine.measure_lift output."""
        a, b = action["from_brand"], action["to_brand"]
        key = self._register(a, b, lift)
        n_t, n_h = measurement["treated"], measurement["holdout"]
        p_t, p_h = measurement["conversion_treated"], measurement["conversion_holdout"]
        se = float(np.sqrt(p_t * (1 - p_t) / max(n_t, 1) + p_h * (1 - p_h) / max(n_h, 1)))
        rec = {"week": week, "from_brand": action["from_brand"], "to_brand": action["to_brand"],
               "channel": action["channel"], "discount": float(action["discount"]), "is_test": bool(is_test),
               "pair": key, "_prior_message": self.pairs[key],
               "predicted_uplift": round(self.predict(a, b, lift, action["channel"], action["discount"])[0], 5),
               "measured_uplift": round(p_t - p_h, 5), "uplift_se": round(se, 5),
               "incremental_gross_margin_aed": measurement["incremental_gross_margin_aed"],
               "significant": measurement["significant"]}
        self.campaigns.append(rec)
        self._fit()
        return rec

    def reject(self, week: int, action: dict, reason: str, note: str = "", scope: str | None = None) -> dict:
        """Manager rejection. scope: 'store' (only this target store) or 'all'; default depends on the reason."""
        scope = scope or ("all" if reason == "discount_too_high" else "store")
        rec = {"week": week, "from_brand": action["from_brand"], "to_brand": action["to_brand"],
               "channel": action["channel"], "discount": float(action["discount"]), "reason": reason,
               "reason_label": REJECTION_REASONS.get(reason, reason), "note": note, "scope": scope}
        self.rejections.append(rec)
        return rec

    def conflicts(self, from_brand: str, to_brand: str, channel: str, discount: float) -> list[str]:
        """Past manager feedback this option would repeat."""
        out = []
        for r in self.rejections:
            same_store = r["to_brand"] == to_brand
            if r["scope"] == "store" and not same_store:
                continue
            if r["reason"] == "discount_too_high" and discount >= r["discount"] - 1e-9 and discount > 0:
                out.append(f"Week {r['week']}: manager rejected a {r['discount']:.0%} discount as too high. {r['note']}".strip())
            elif r["reason"] == "wrong_channel" and channel == r["channel"]:
                out.append(f"Week {r['week']}: manager said {channel} is the wrong channel for {to_brand}. {r['note']}".strip())
            elif r["reason"] in ("not_now", "other") and same_store and r["from_brand"] == from_brand \
                    and r["channel"] == channel and abs(r["discount"] - discount) < 1e-9 and r["week"] == self.week:
                out.append(f"Week {r['week']}: manager rejected this exact action this week. {r['note']}".strip())
        return out

    def new_week(self, week: int):
        self.week, self.tests_used_this_week, self.planned_test = week, 0, None

    @property
    def tests_left(self) -> int:
        return max(TEST_RULES["max_tests_per_week"] - self.tests_used_this_week, 0)

    # ------------------------------------------------------------------ what the agents and the app see
    def learned_effects(self) -> dict:
        sd = np.sqrt(np.diag(self.cov))
        out = {"channel_effect_pp": {}, "discount_effect_by_store": {}, "message_effect_by_pair_pp": {}}
        for i, n in enumerate(self.names):
            kind, name = n.split(":", 1)
            scale = 1 if kind == "discount" else 100     # channel & pair effects in percentage points
            row = {"learned": round(float(self.mu[i]) * scale, 3),
                   "range_90": [round(float(self.mu[i] - 1.645 * sd[i]) * scale, 3), round(float(self.mu[i] + 1.645 * sd[i]) * scale, 3)],
                   "planning_assumption": round(float(self.mu0[i]) * scale, 3)}
            if kind == "channel":
                row["campaigns"] = self.times_tried(channel=name)
                out["channel_effect_pp"][name] = row
            elif kind == "discount":
                row["campaigns_with_discount"] = sum(1 for c in self.campaigns if c["to_brand"] == name and c["discount"] > 0)
                out["discount_effect_by_store"][name] = row
            else:
                row["campaigns"] = sum(1 for c in self.campaigns if c["pair"] == name)
                out["message_effect_by_pair_pp"][name] = row
        out["how_to_read"] = ("uplift = pair message effect + channel effect + store discount effect x discount; "
                              "planning_assumption is where each started before any campaign")
        return out

    def history(self, from_brand: str | None = None, to_brand: str | None = None, last: int = 12) -> dict:
        camps = [{k: v for k, v in c.items() if not k.startswith("_")} for c in self.campaigns
                 if (from_brand is None or c["from_brand"] == from_brand) and (to_brand is None or c["to_brand"] == to_brand)]
        rej = [r for r in self.rejections if to_brand is None or r["to_brand"] == to_brand or r["scope"] == "all"]
        return {"campaigns_so_far": len(self.campaigns), "this_week": self.week, "tests_left_this_week": self.tests_left,
                "campaigns": camps[-last:], "manager_feedback": rej[-last:], "learned_effects": self.learned_effects()}

    def to_dict(self) -> dict:
        return {"learn": self.learn, "week": self.week, "campaigns": self.campaigns, "rejections": self.rejections}

    @classmethod
    def from_dict(cls, d: dict) -> "CampaignMemory":
        return cls(learn=d.get("learn", True), campaigns=list(d.get("campaigns", [])),
                   rejections=list(d.get("rejections", [])), week=d.get("week", 1))


def chance_better(mu_a: float, sd_a: float, mu_b: float, sd_b: float) -> float:
    """P(option a beats option b) under independent normal estimates."""
    s = np.sqrt(sd_a ** 2 + sd_b ** 2)
    return float(1 - NormalDist().cdf((mu_b - mu_a) / s)) if s > 0 else float(mu_a > mu_b)


def load_history(runs_dir) -> tuple["CampaignMemory", str | None]:
    """The desk's memory after the saved 12-week simulation (real-agent run if there is one, else mock), ready for
    'next week'. Returns an empty memory if no simulation has been saved."""
    import json
    from pathlib import Path
    for name in ("live", "mock"):
        p = Path(runs_dir) / "learning" / f"{name}.json"
        if p.exists():
            d = json.loads(p.read_text(encoding="utf-8"))
            m = CampaignMemory.from_dict(d["learning"]["memory"])
            m.new_week(len(d["learning"]["weeks"]) + 1)
            return m, name
    return CampaignMemory(), None
