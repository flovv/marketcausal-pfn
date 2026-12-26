# MarketCausal-PFN

**A fast, AI-powered Marketing Mix Model (MMM) that learns cause-and-effect before it ever sees your data.**

Traditional marketing models often take hours to run, need years of clean history, and frequently mistake correlation for causation—for example, giving **Brand Search** credit for sales that would have happened anyway, or picking a model simply because it "fits the past" best.

**MarketCausal-PFN** takes a different approach. Instead of fitting a brand-new model from scratch for every advertiser, it is **pre-trained once on hundreds of thousands of simulated business worlds** where the true impact of every ad dollar is known. When you give it a real brand's weekly data, it estimates what actually drove sales—and recommends how to shift budgets—**in less than a second**.

---

## Why Traditional MMM Often Gets It Wrong

Recent marketing and AI research highlights three common traps that this project is built to solve:

1. **Good fit does not equal true ROI.**
   In real advertiser studies, two models can both fit historical sales almost identically (98%+ accuracy) yet disagree wildly on which channels actually work—sometimes by a factor of two or more ([Chen & Lim, 2026](https://arxiv.org/abs/2611.06111v3)). That is why MarketCausal-PFN is graded on **incremental lift** ("what happens if we turn a channel up or down?"), not just curve-fitting past sales.
2. **Noisy tests can mislead just as much as no tests.**
   Passing a geo-lift or holdout experiment into a model only helps if the model knows **how trustworthy** that test is. Every experiment you feed into MarketCausal-PFN includes its margin of error and receives an automatic **trust rating** (`HIGH`, `MODERATE`, or `LOW_NOISY_WARNING`), so strong tests override guesswork while noisy tests trigger a warning.
3. **Brand Search and seasonal spikes steal credit.**
   When people hear about a brand from TV, social media, or a holiday sale, they search for it and buy—causing Brand Search spend to rise right alongside revenue. This project explicitly teaches the model that high correlation does **not** automatically mean high incremental value, and widens its uncertainty range whenever the data alone cannot tell two channels apart.

---

## How It Works (In Plain English)

- **Step 1 — Learn from Realistic Practice Worlds:** We generate realistic weekly marketing scenarios complete with seasonality, holiday spikes, promotions, price changes, disappearing channels, creative fatigue, and Brand Search that tracks overall demand.
- **Step 2 — Ask "What If?" Instead of "What Happened?":** During training, the model practices answering concrete budget questions (*"What if we cut TV in half or raise Paid Search by 50%?"*) and checks its answers against the simulator's true hidden outcome.
- **Step 3 — Stay Honest About Uncertainty:** Instead of giving a single overconfident ROI number, it gives a realistic **range** (50% and 90% confidence bands). When channels move together and can't be separated cleanly, the range widens automatically.
- **Step 4 — Update Instantly With Real Tests & Optimize Budgets:** Plug in any geo-lift, holdout, or brand-lift study to update the model in milliseconds (no slow retraining), then reallocate budgets with built-in risk guardrails.

---

## What It Supports Today

- **Sub-second scenario planning:** Instant zero-shot estimates of incremental lift and diminishing-returns curves (`<150 ms` per brand on CPU).
- **Uncertainty-aware budget optimizer:** Smoothly reallocates spend across channels to maximize expected lift while penalizing high-uncertainty channels (`optimize_budget`).
- **AI assistant / agent integration (MCP):** Ready-to-run `marketcausal-mcp` tool server so AI assistants can load brand data, run simulations, grade & apply geo-lift tests, and optimize budgets.
- **Sales MMM + Brand KPI support:** Works for weekly revenue/units **and** includes a dedicated **Brand KPI** simulator preset (`prior_brand_kpi.yaml`) with up to 24-week memory, 0–100% survey ceilings, and sparse/monthly tracker waves.
- **Real-data validation suite:** Loaders and benchmarks for Dominick's Finer Foods, Dunnhumby, Hillstrom Email RCT, Criteo Uplift, and the public `mmm_stan` weekly dataset.

---

## Early Benchmark Results (`320,000` Practice Worlds, `15.6M` Parameters)

Evaluated on real weekly retail baseline data (`mmm_stan`, tens of millions in weekly sales) with injected ground-truth media response:

- **3–5× lower ROI error** than a standard regularized regression baseline (`54.5%` vs. `260.5%` median iROAS error on 3-year data; `64.7%` vs. `202.3%` on 1-year data).
- **100% directional accuracy** and **93–96% honest range coverage** (90% confidence bands).
- **Instant geo-lift learning:** Adding a single noisy holdout test cut error on a heavily confounded channel by **23% to 65%** in milliseconds with zero retraining.
- **Full 10-channel budget optimization:** Solved in **`~80 ms` on CPU**.

---

## Project Layout

```text
marketcausal-pfn/
├── configs/
│   ├── prior_v1_clean.yaml        # Stage 1: clean causal scenarios
│   ├── prior_v2_realistic.yaml    # Stage 2: pulsing, collinearity, Brand Search mediation
│   ├── prior_v3_adversarial.yaml  # Stage 3: heavy confounding, outliers, stockouts
│   └── prior_brand_kpi.yaml       # Brand KPI preset (24-week memory, 0-100% ceiling, sparse waves)
├── notebooks/
│   └── train_kaggle.ipynb         # Ready-to-run Kaggle GPU training & evaluation notebook
├── src/marketcausal_pfn/
│   ├── scm_prior/                 # Realistic synthetic marketing-world simulator
│   ├── model/                     # Core prediction model & uncertainty estimator
│   ├── optimizer.py               # Uncertainty-aware budget allocation optimizer
│   ├── mcp_server.py              # FastMCP agentic tool server + experiment trust ratings
│   ├── training/                  # Training loop, multi-GPU support & checkpoint resume
│   └── eval/                      # Benchmarks & sanity checks against real marketing data
└── tests/                         # Automated checks (26 passing tests)
```

---

## Quickstart

Install and verify:

```bash
uv venv
uv pip install -e ".[dev,eval]"
pytest
```

Run the real-baseline benchmark (`mmm_stan`):

```bash
marketcausal-tier3 checkpoints/marketcausal_latest.pt --baseline-csv data/mmm_stan.csv
```

Launch the AI assistant tool server (MCP):

```bash
uv pip install -e ".[mcp]"
marketcausal-mcp --checkpoint checkpoints/marketcausal_latest.pt --device cpu
```

Train on a GPU machine (or use [notebooks/train_kaggle.ipynb](notebooks/train_kaggle.ipynb) for free Kaggle `T4 x2`):

```bash
marketcausal-train --steps 62500 --batch-size 16 --lr 2e-4 --num-workers 2 --device cuda --multi-gpu --output-dir checkpoints
```

---

## Research Foundation

This project draws directly on four recent papers:

- **Experimental RoAS Benchmarks Over Curve-Fitting:** [Chen & Lim (2026), *When Predictive Fit Misleads*](https://arxiv.org/abs/2611.06111v3)
- **Interventional Time-Series Simulators:** [Thumm & Chen (2026), *CausalTimePrior*](https://arxiv.org/abs/2603.11090v3)
- **Multivariate Causal Forecasting Under Sequences of Actions:** [Balik, Marttinen & Lähdesmäki (2026), *MTS-CFM*](https://arxiv.org/abs/2612.05159v1)
- **Lightweight Experimental Flag Conditioning:** [Petrović et al. (2026), *Predict and Intervene (IPFN)*](https://arxiv.org/abs/2612.22012v1)

---

## Status

Currently experimental. Version 3 (`320,000` practice worlds) has completed training and real-baseline benchmarking; Version 4 (`1,000,000` practice worlds including Brand-Search mediation) is queued on Kaggle GPU.
