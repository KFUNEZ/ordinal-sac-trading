# Ordinal Pattern-Based SAC Trading

Reproducibility codebase and pre-trained model artifacts for the manuscript:

> **Ordinal Pattern-Based State Representations for Deep Reinforcement Learning in Financial Markets**  
> Kevin Eduardo Fúnez Fúnez (Universidad Loyola Andalucía) & Francisco Fernández-Navarro (Universidad de Málaga)

---

## Overview

This repository provides the standalone Python implementation, cached market data, pre-trained Soft Actor-Critic (`SAC`) checkpoints, monitor logs, exported CSV tables, and vector figure scripts needed to replicate all experiments reported in the paper.

Key implementation features:
- **State encoding (`R^4`):** Causal 60-day rolling window (`W = 60`) mapped to fifth-order rank permutations (`D = 5`, `120` motifs), combining Bandt-Pompe permutation entropy, Lempel-Ziv sequential complexity, cumulative window log-return (all causally Z-scored), and the prior portfolio weight `w_{t-1}`.
- **Policy backbone:** Symmetric Stable-Baselines3 `SAC` (`MlpPolicy [64, 64]`, `50,000` gradient steps per run) with proportional transaction-cost accounting (`0`, `1`, and `5` bps), composite downside/drawdown/turnover regularization, and partial execution smoothing (`alpha_exec = 0.30`).
- **Benchmarks:** Single-asset multi-seed and ablation suite on `SPY`, cross-sectional transfer across 20 liquid ETFs and equities (paired Wilcoxon tests), execution-inertia sweep (`alpha_exec` in `{0.30, 0.50, 1.00}`), and expanding annual Walk-Forward evaluation (`2021-2024`).

---

## Repository Layout

```text
ordinal-sac-trading/
|-- ordinal_sac_trading_system.py       # Main training, evaluation, and replication CLI
|-- generate_paper_figures.py           # Generates vector PDF & 300-DPI PNG figures from CSVs
|-- requirements.txt                    # Python package requirements
|-- LICENSE                             # MIT License
|-- README.md                           # Repository documentation
|-- figures/                            # Generated publication figures (.pdf and .png)
|   |-- paper1_panel_20_assets.{pdf,png}
|   `-- paper1_walkforward_2020_2024.{pdf,png}
|-- saved_models/                       # 55 archived SAC checkpoints (.zip):
|   |                                   #   46 uniquely trained models (40 SPY multi-seed/ablation,
|   |                                   #   2 reward-regime runs, 4 Walk-Forward cuts)
|   |                                   #   + 8 validation-champion copies + 1 best-model alias
|-- logs/                               # 54 Stable-Baselines3 training monitor logs (.monitor.csv)
|   `-- yf_cache/                       # 21 cached daily OHLCV series (20 benchmark assets + extended SPY;
|                                       #   Walk-Forward evaluation truncates strictly at 2024-12-31)
`-- tables_csv/                         # Exported CSV tables matching manuscript Tables 3-7
    |-- Table3_SPY_Before_After_Costs_SAC.csv
    |-- Table4_SPY_Dimensions_and_Ablation_SAC.csv
    |-- Table5_Panel_20_Assets_Fixed_D5_SAC.csv
    |-- Table6_Wilcoxon_Significance_Summary_SAC.csv
    `-- Table7_WalkForward_2020_2024_SAC.csv
```

---

## Environment & Installation

Validated on Python `3.13.13`, PyTorch `2.7.1`, and Stable-Baselines3 `2.8.0` (NVIDIA GeForce RTX 4070 Laptop GPU).

```bash
git clone https://github.com/KFUNEZ/ordinal-sac-trading.git
cd ordinal-sac-trading
pip install -r requirements.txt
```

---

## Reproducing the Paper

### 1. Run Audits, Tables, or Full Retraining

Launch the interactive CLI menu:

```bash
python ordinal_sac_trading_system.py
```

Or run non-interactively via `--option`:

```bash
# Option 1: Mathematical verification (affine standardization, parameter counts, artifact check) [< 2 s]
python ordinal_sac_trading_system.py --option 1

# Option 2: 20-asset cross-sectional evaluation & Wilcoxon tests (Tables 5 & 6) [~25 s]
python ordinal_sac_trading_system.py --option 2

# Option 3 (Recommended): Full offline replication using archived checkpoints (Tables 3-7) [~198 s]
python ordinal_sac_trading_system.py --option 3

# Option 4: Live demo training a single SAC model from scratch on SPY (50,000 steps) [~90 s]
python ordinal_sac_trading_system.py --option 4

# Option 5: Retrain all 46 unique models from scratch (50,000 steps each) [~19,825 s]
python ordinal_sac_trading_system.py --option 5
```

### 2. Regenerate Figures 2 & 3

Reads `./tables_csv/Table5_Panel_20_Assets_Fixed_D5_SAC.csv` and `./tables_csv/Table7_WalkForward_2020_2024_SAC.csv`, recomputes summary statistics and Wilcoxon p-values dynamically, and writes vector PDFs and 300-DPI PNGs to `./figures/`:

```bash
python generate_paper_figures.py
```

---

## Verification Checkpoints (`kappa = 5 bps`)

Running `--option 3` followed by `generate_paper_figures.py` reproduces the following reference metrics (full breakdowns are written to `./tables_csv/`):

| Experiment | Reference Benchmark Outcome (`SAC + Ordinal D=5`) | Output CSV |
| :--- | :--- | :--- |
| Parameter Complexity (`MLP [64, 64]`) | `13,828` trainable params vs. `24,772` Raw (`-44.18%`) | Console (`--option 1`) |
| `SPY` 2022 Cost Audit (Regime 3) | `+11.41%` net PnL, Sharpe `+1.85`, Sortino `+2.52`, MaxDD `-5.19%` | `Table3_SPY_Before_After_Costs_SAC.csv` |
| `SPY` 2022 Multi-Seed (`N = 5`) | `5/5` positive seeds, mean `+7.64% +/- 2.63%` | `Table4_SPY_Dimensions_and_Ablation_SAC.csv` |
| 20-Asset Cross-Section (2022) | `14/20` profitable, mean `+3.70%`, Sharpe `+0.51`, MaxDD `-7.35%` | `Table5_Panel_20_Assets_Fixed_D5_SAC.csv` |
| Paired Wilcoxon (Sharpe, `N = 20`) | `p = 0.00365` vs. Raw; `p = 0.00051` vs. Tech (`20/20` MaxDD wins vs. Raw) | `Table6_Wilcoxon_Significance_Summary_SAC.csv` |
| Expanding Walk-Forward (`2021-2024`) | `4/4` positive years, `+16.68%` compounded, mean Sharpe `+0.94` | `Table7_WalkForward_2020_2024_SAC.csv` |

---

## Citation

```bibtex
@article{funez2026ordinal,
  title   = {Ordinal Pattern-Based State Representations for Deep Reinforcement Learning in Financial Markets},
  author  = {F{\'u}nez F{\'u}nez, Kevin Eduardo and Fern{\'a}ndez-Navarro, Francisco},
  journal = {Submitted Manuscript},
  year    = {2026}
}
```