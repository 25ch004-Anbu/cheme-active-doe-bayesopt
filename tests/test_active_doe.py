from active_doe.bayesopt import run_bo_vs_random


def test_bo_reaches_high_yield_within_budget():
    r = run_bo_vs_random(budget=20, seed=42)
    assert r["final_BO_yield"] > 90.0
    assert r["final_BO_yield"] >= r["final_random_yield"]
