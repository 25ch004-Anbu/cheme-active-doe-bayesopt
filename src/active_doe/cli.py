from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from active_doe.bayesopt import run_bo_vs_random


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", default="results")
    out_dir = Path(p.parse_args().out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    res = run_bo_vs_random(budget=20)
    runs = np.arange(1, 21)
    plt.figure(figsize=(8.4, 4.3), dpi=180)
    plt.plot(runs, res["best_so_far_BO"], "o-", lw=2, color="#0f766e", label=f"GP-EI BO (best={res['final_BO_yield']:.1f}%)")
    plt.plot(runs, res["best_so_far_random"], "s--", lw=1.8, color="#64748b", label=f"Random DoE (best={res['final_random_yield']:.1f}%)")
    plt.xlabel("Experiment Number (20-Run Budget)")
    plt.ylabel("Best Observed Yield (%)")
    plt.title("Active-Learning Bayesian Optimization vs Random Search")
    plt.legend(fontsize=8)
    plt.grid(alpha=0.25)
    plt.tight_layout()
    plt.savefig(out_dir / "overview.png", dpi=180, bbox_inches="tight")
    plt.close()
    (out_dir / "summary.json").write_text(json.dumps({"project_id": "L-05", "data_origin": "synthetic_black_box_yield_surface", **res}, indent=2), encoding="utf-8")
    (out_dir / "VERIFICATION_REPORT.md").write_text(f"# L-05 Verification Report\n\n- **20-run best yield:** BO = {res['final_BO_yield']:.2f}% vs Random = {res['final_random_yield']:.2f}%\n", encoding="utf-8")


if __name__ == "__main__":
    main()
