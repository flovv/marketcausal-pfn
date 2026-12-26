# MarketCausal-PFN

**A fast, AI-powered Marketing Mix Model (MMM) that learns cause-and-effect before it ever sees your data.**

Traditional marketing models often take hours to run, need years of clean history, and frequently mistake correlation for causation—for example, giving **Brand Search** credit for sales that would have happened anyway, or picking a model simply because it "fits the past" best.

**MarketCausal-PFN** takes a different approach. Instead of fitting a brand-new model from scratch for every advertiser, it is **pre-trained once on hundreds of thousands of simulated business worlds** where the true impact of every ad dollar is known. When you give it a real brand's weekly data, it estimates what actually drove sales—**in less than a second**.

---

## Why Traditional MMM Often Gets It Wrong

Recent marketing and AI research highlights three common traps that this project is built to solve:

1. **Good fit does not equal true ROI.**
   In real advertiser studies, two models can both fit historical sales almost identically (98%+ accuracy) yet disagree wildly on which channels actually work—sometimes by a factor of two or more ([Chen & Lim, 2026](https://arxiv.org/abs/2611.06111v3)). That is why MarketCausal-PFN is graded on **incremental lift** ("what happens if we turn a channel up or down?"), not just curve-fitting past sales.
2. **Noisy tests can mislead just as much as no tests.**
   Passing a geo-lift or holdout experiment into a model only helps if the model knows **how trustworthy** that test is. Every experiment you feed into MarketCausal-PFN includes its margin of error, so strong tests override guesswork while noisy tests are weighted carefully.
3. **Brand Search and seasonal spikes steal credit.**
   When people hear about a brand from TV, social media, or a holiday sale, they search for it and buy—causing Brand Search spend to rise right alongside revenue. This project explicitly teaches the model that high correlation does **not** automatically mean high incremental value, and widens its uncertainty range whenever the data alone cannot tell two channels apart.

---

## How It Works (In Plain English)

- **Step 1 — Learn from Realistic Practice Worlds:** We generate realistic weekly marketing scenarios complete with seasonality, holiday spikes, promotions, price changes, disappearing channels, creative fatigue, and Brand Search that tracks overall demand.
- **Step 2 — Ask "What If?" Instead of "What Happened?":** During training, the model practices answering concrete budget questions (*"What if we cut TV in half or raise Paid Search by 50%?"*) and checks its answers against the simulator's true hidden outcome.
- **Step 3 — Stay Honest About Uncertainty:** Instead of giving a single overconfident ROI number, it gives a realistic **range** (50% and 90% confidence bands). When channels move together and can't be separated cleanly, the range widens automatically.
- **Step 4 — Update Instantly With Real Tests:** Whenever you run a real geo-experiment or holdout test, you can pass the result straight into the model as a context hint—no slow retraining required.

---

## What It Supports Today

- **Fast scenario planning:** Sub-second zero-shot estimates of incremental sales lift and diminishing-returns curves.
- **Built-in uncertainty bands:** Honest 50% and 90% ranges instead of single-point guesses.
- **Experiment anchoring:** Plug in holdout, partial holdout, or heavy-up test results alongside their uncertainty.
- **Real-world messiness:** Handles zero-spend flights, missing weeks, price changes, holiday spikes, and low-incrementality Brand Search.
- **Real-data validation suite:** Includes loaders and benchmarks for Dominick's Finer Foods, Dunnhumby, Hillstrom Email RCT, Criteo Uplift, and the public `mmm_stan` weekly proxy.

---

## Project Layout

```text
marketcausal-pfn/
├── configs/                  # Three training difficulty stages (clean → realistic → stressful)
├── notebooks/
│   └── train_kaggle.ipynb    # Ready-to-run Kaggle GPU training & evaluation notebook
├── src/marketcausal_pfn/
│   ├── scm_prior/            # Realistic synthetic marketing-world simulator
│   ├── model/                # Core prediction model & uncertainty estimator
│   ├── training/             # Training loop, multi-GPU support & checkpoint resume
│   └── eval/                 # Benchmarks & sanity checks against real marketing data
└── tests/                    # Automated checks (22 passing tests)
```

---

## Quickstart

```bash
uv venv
uv pip install -e ".[dev,eval]"
pytest
```

Run a quick check on real baseline data (`mmm_stan`):

```bash
marketcausal-tier3 checkpoints/marketcausal_latest.pt --baseline-csv data/mmm_stan.csv
```

Train on a GPU machine (or use [notebooks/train_kaggle.ipynb](notebooks/train_kaggle.ipynb) for free Kaggle `T4 x2`):

```bash
marketcausal-train --steps 20000 --batch-size 32 --num-workers 2 --device cuda --multi-gpu --output-dir checkpoints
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

Currently experimental. A full-scale training run (`15.6M` parameters, `640,000` simulated brand worlds) is underway on Kaggle GPU; real-world validation against public retail and randomized ad datasets is the next milestone before production use.
