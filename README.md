# `L-05` — Active-Learning Bayesian Optimization for Low-Budget Lab Experiment Design

![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)
![License: MIT](https://img.shields.io/badge/license-MIT-green.svg)
![Version](https://img.shields.io/badge/version-1.0.0-teal.svg)
![Cost](https://img.shields.io/badge/execution-₹0_open_source-brightgreen.svg)

> **Domain:** ChemE Data Science & AI | **Tier:** Experimental | **Priority Score:** 8.56/10 (Rank #15)  
> **Contribution Class:** `Method Comparison (Sample Efficiency)` | **Data Provenance:** `synthetic_black_box_yield_surface`

## Engineering Problem
Student and industrial wet-labs (like `D-03` biochar adsorption, `E-04` biodiesel, or `F-03` corrosion inhibitor) can afford only **15–30 physical experiments**, whereas grid searches require 100+ runs and miss global optima.

## Scope & Implementation Summary
20-run low-budget Active-Learning Bayesian Optimization (Gaussian Process surrogate + Expected Improvement acquisition) outperforming random search for noisy chemical reaction/adsorption yield optimization.

## Mathematical Model & Governing Equations
- Expected Improvement: $\mathrm{EI}(x) = (\mu(x) - y^* - \xi)\Phi(Z) + \sigma(x)\phi(Z)$

## Verification Plot
![Verification Plot](results/overview.png)



## Quickstart (₹0 Local Reproduction)
```bash
git clone https://github.com/25ch004-Anbu/cheme-active-doe-bayesopt.git
cd cheme-active-doe-bayesopt
python -m pip install -e ".[dev]"
ruff check src tests
pytest -v
python -m active_doe.cli --out-dir results
```

## Repository Layout
```text
cheme-active-doe-bayesopt/
├── src/active_doe/          # Pure typed engineering model & CLI
├── tests/                   # Unit tests, conservation & benchmark checks
├── docs/LIMITATIONS.md      # Honest scope, bounds & upgrade path
├── results/                 # Reproducible summary JSON, report & PNG figure
├── .github/workflows/ci.yml # Automated ruff + pytest CI
├── CITATION.cff
├── LICENSE
└── pyproject.toml
```

## Known Limitations & Honest Scope
See [docs/LIMITATIONS.md](docs/LIMITATIONS.md). All computational results are strictly separated from unperformed physical lab measurements; zero experimental/CFD/GPU data is fabricated.

## References
- Jones, D. R., Schonlau, M., & Welch, W. J. (1998). *J. Global Optim.*, 13, 455-492 (EGO).

## Citation
Cite using [`CITATION.cff`](CITATION.cff) — `https://github.com/25ch004-Anbu/cheme-active-doe-bayesopt`.
