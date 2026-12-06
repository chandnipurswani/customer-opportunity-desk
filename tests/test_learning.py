import pytest

from desk.agents import GRID, mock_strategist, plan_action
from desk.engine import Engine
from desk.learning import TEST_RULES, CampaignMemory
from desk.simulate import SimManager, run_arm, summarise
from desk.synthetic import generate


@pytest.fixture(scope="module")
def eng():
    return Engine(generate(n_customers=30_000, seed=7))


def _meas(pt, ph, n=4000):
    return {"treated": n, "holdout": n, "conversion_treated": pt, "conversion_holdout": ph,
            "incremental_gross_margin_aed": 1000, "significant": True}


def test_empty_memory_equals_planning_assumption():
    m = CampaignMemory()
    mu, sd = m.predict("Fashion", "Beauty", 2.0, "email", 0.10)
    assert mu == pytest.approx(0.010 * 1.0 + 0.10 * 0.10)
    assert sd > 0


def test_results_move_estimates_toward_what_was_measured():
    m = CampaignMemory()
    act = {"from_brand": "Fashion", "to_brand": "Beauty", "channel": "email", "discount": 0.10}
    before, sd0 = m.predict("Fashion", "Beauty", 2.0, "email", 0.10)
    for w in range(5):
        m.record(w + 1, act, 2.0, _meas(0.030, 0.026))       # measured uplift 0.4 pts, far below the plan's 2 pts
    after, sd1 = m.predict("Fashion", "Beauty", 2.0, "email", 0.10)
    assert after < before and sd1 < sd0
    static = CampaignMemory(learn=False)
    static.record(1, act, 2.0, _meas(0.030, 0.026))
    assert static.predict("Fashion", "Beauty", 2.0, "email", 0.10)[0] == pytest.approx(before)


def test_rejections_are_flagged_and_excluded(eng):
    eng.memory = CampaignMemory()
    eng.memory.reject(1, {"from_brand": "Fashion", "to_brand": "Beauty", "channel": "email", "discount": 0.15},
                      "discount_too_high", "10% is our ceiling")
    cmp = eng.compare_options("Kids", "Home", GRID)
    flagged = [r for r in cmp["options"] if r["conflicts_with_manager_feedback"]]
    assert flagged and all(r["discount"] >= 0.15 for r in flagged)   # 'discount too high' applies to all stores
    assert cmp["best"]["discount"] < 0.15


def test_at_most_one_test_a_week(eng):
    eng.memory = CampaignMemory()
    eng.memory.new_week(1)
    pairs = [(p["from_brand"], p["to_brand"]) for p in eng.brand_pair_stats(top=3)]
    eng.plan_test(pairs, GRID)
    tests = 0
    for a, b in pairs:
        out = plan_action(eng, {"from_brand": a, "to_brand": b}, mock=True)["output"]
        tests += out["is_test"]
    assert tests <= TEST_RULES["max_tests_per_week"]


def test_static_desk_never_tests(eng):
    eng.memory = CampaignMemory(learn=False)
    pairs = [(p["from_brand"], p["to_brand"]) for p in eng.brand_pair_stats(top=3)]
    assert eng.plan_test(pairs, GRID) is None
    assert not any(mock_strategist(eng, {"from_brand": a, "to_brand": b})["output"]["is_test"] for a, b in pairs)


def test_simulation_runs_and_reports(eng):
    learn = run_arm(eng, weeks=3, learn=True)
    static = run_arm(eng, weeks=3, learn=False)
    s = summarise(learn, static)
    assert len(learn["weeks"]) == 3 and s["tests_run"] <= 3
    assert all(0 <= w["share_of_best"] <= 1 for w in learn["weeks"])
    assert all(SimManager().allows({"from_brand": c["pair"].split("→")[0], "to_brand": c["pair"].split("→")[1],
                                    "channel": c["channel"], "discount": c["discount"]})
               for w in learn["weeks"] for c in w["campaigns"])      # nothing the manager rejects gets sent
