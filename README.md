<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/marketcausal-lockup-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/marketcausal-lockup-light.svg" />
    <img alt="MarketCausal-PFN" src="assets/brand/marketcausal-lockup-light.svg" width="380" />
  </picture>
</p>

# Most marketing models are great historians. We built a judge.

A model can explain **98%** of last year and still waste next quarter’s budget.

**MarketCausal-PFN** learns cause-and-effect from **one million** simulated business worlds *before* it ever sees your data. Give it a brand’s weekly history and it tells you what actually drove the sale—**in under a second, with an honest range.**

`~3× lower ROI error` · `100% Brand-Search CI90` · `~80 ms CPU budget plan` · **[V4 Weights on Hugging Face →](https://huggingface.co/fteschner/marketcausal-pfn)**

<p align="left">
  <a href="assets/brand/marketcausal_launch.mp4">
    <img alt="MarketCausal-PFN Launch Video (28s, 1080p with audio)" src="assets/brand/marketcausal_launch_preview.gif" width="720" />
  </a>
  <br />
  <sub><em>28-second overview · <a href="assets/brand/marketcausal_launch.mp4">Watch full 1080p MP4 with sound</a></em></sub>
</p>

---

## Three Truths Every Marketer Already Suspects

### 1. Fit is cheap. Truth pays.
Two models can both fit past sales almost identically and still disagree on your return on ad spend by more than **2×** ([Chen & Lim, 2026](https://arxiv.org/abs/2611.06111v3)). We grade every model on *incremental lift*—what happens when you turn a channel up or down—not on curve-fitting yesterday.

### 2. Your Brand Search isn’t growing sales. It’s catching them.
When TV, social, or a holiday sale sparks curiosity, people search your name and buy. Brand Search spend rises right alongside revenue, stealing credit from what actually created demand. MarketCausal-PFN is trained to distrust correlation—and to widen its range whenever two channels move too closely to tell apart.

### 3. An estimate without a range is just a guess in a suit.
Every forecast ships with clear **50% and 90% confidence bands**. When you plug in a real geo-lift, holdout, or brand-lift study, it updates in milliseconds *and* flags noisy tests automatically (`HIGH`, `MODERATE`, or `LOW_NOISY_WARNING`).

---

## How It Works

1. **Practice on realistic worlds.** Weekly simulations with seasonality, holiday spikes, promotions, price changes, creative fatigue, sparse brand surveys, and demand-chasing Brand Search.
2. **Ask “what if?”—not “what happened?”.** Every training step tests a concrete budget change (*cut TV in half, raise Search by 50%*) against the simulator’s true hidden outcome.
3. **Stay honest under uncertainty.** Wide ranges when data is ambiguous; tighter ranges when evidence is clear.
4. **Update instantly with real tests.** Drop in a holdout or geo-lift result—no slow retraining required.

---

## What You Get Today

- **Sub-second scenario planning:** Zero-shot incremental lift and diminishing-returns curves (`<150 ms` per brand on CPU).
- **Uncertainty-aware budget optimizer:** Smooth multi-channel reallocation with risk guardrails (`optimizer.py`).
- **PyMC-Marketing & Google Meridian bridges:** Export tempered empirical-Bayes priors directly into `add_lift_test_measurements()` or `PriorDistribution(roi_m=...)` (`bridges.py`).
- **AI assistant server (MCP):** 6 ready-to-use tools (`marketcausal-mcp`) with automatic uncertainty and noisy-test warnings.
- **Sales MMM + Brand KPI support:** Dedicated **Brand KPI** preset (`prior_brand_kpi.yaml`) with up to 24-week memory, 0–100% survey ceilings, and sparse survey waves.
- **Real-data validation suite:** Loaders and benchmarks for Dominick’s Finer Foods, Dunnhumby, Hillstrom Email RCT, Criteo Uplift, and `mmm_stan`.

---

## Proof So Far (`1,000,000` Practice Worlds · `15.6M` Parameters)

Tested zero-shot on real weekly retail sales (`mmm_stan`, tens of millions in weekly revenue) with injected ground-truth media response:

| Horizon | ROI Error vs. Ridge Baseline | Directional Accuracy | 90% Range Coverage | Anchor Endo MAE Δ |
|---|---|---|---|---|
| **26 weeks** *(cold start)* | **`71.9%`** vs. `204.4%` | **`100.0%`** | **`89.1%`** | **`−45.0%`** |
| **52 weeks** *(1 year)* | **`71.3%`** vs. `218.4%` | **`100.0%`** | `82.8%` | `+29.3%` |
| **156 weeks** *(3 years)* | **`60.8%`** vs. `173.3%` | **`100.0%`** | `81.2%` | **`−55.7%`** |

On the **Brand-Search confounding stress test** (`r = 0.89`, true incremental lift = `$0`), V4 drops hallucinated lift from **`$260.9M` (Ridge)** to **`$15.6M` unanchored** (`90%` zero-in-CI90) and **`$4.9M` with one anchor test** (**`100%` zero-in-CI90**).

Full 10-channel budget optimization runs in **`~80 ms` on CPU**. On real **Dominick’s Finer Foods** scanner data (`wsoa.csv`, flagship SKU, `78` stores × `208` weeks), V4 achieves **`r = +0.48`** on bonus buys (`MAE 12.9` vs. Ridge `13.9`) and **`r = +0.27`** on in-store displays (**`MAE 8.1`** vs. Ridge **`18.9`** / `r = −0.15`).

---

## Quickstart

```bash
uv venv
uv pip install -e ".[dev,eval]"
pytest   # 29 passing tests
```

Download the pretrained **V4 (`1M`-episode)** weights from [Hugging Face](https://huggingface.co/fteschner/marketcausal-pfn):

```python
from huggingface_hub import hf_hub_download
from marketcausal_pfn.model.inference import MarketCausalPredictor

ckpt = hf_hub_download(repo_id="fteschner/marketcausal-pfn", filename="marketcausal_latest.pt")
predictor = MarketCausalPredictor.from_checkpoint(ckpt, device="cpu")
```

Run the real-baseline benchmark (`mmm_stan`):

```bash
marketcausal-tier3 checkpoints/marketcausal_latest.pt --baseline-csv data/mmm_stan.csv
```

Run the Brand-Search confounding stress test or Dominick’s Tier 2 DiD benchmark:

```bash
marketcausal-brand-bench checkpoints/marketcausal_latest.pt --cases 10
marketcausal-tier2 checkpoints/marketcausal_latest.pt --movement-csv data/dominicks/wsoa.csv --top-upcs 1 --promo-col deal_B
```

Launch the AI assistant tool server (MCP):

```bash
uv pip install -e ".[mcp]"
marketcausal-mcp --checkpoint checkpoints/marketcausal_latest.pt --device cpu
```

Train on a GPU (or open [notebooks/train_kaggle.ipynb](notebooks/train_kaggle.ipynb) for free Kaggle `T4 x2`):

```bash
marketcausal-train --steps 62500 --batch-size 16 --lr 2e-4 --num-workers 2 --device cuda --multi-gpu --output-dir checkpoints
```

---

## Project Layout

```text
marketcausal-pfn/
├── assets/brand/              # Vector icons, lockups, BRAND.md & launch video
├── configs/                   # Stage 1–3 sales curricula + prior_brand_kpi.yaml
├── notebooks/
│   └── train_kaggle.ipynb     # Plug-and-play Kaggle GPU training & evaluation
├── src/marketcausal_pfn/
│   ├── scm_prior/             # Synthetic marketing & Brand KPI world simulator
│   ├── model/                 # Permutation-invariant model & uncertainty head
│   ├── optimizer.py           # Uncertainty-aware budget allocation optimizer
│   ├── bridges.py             # PyMC-Marketing & Google Meridian prior exporters
│   ├── mcp_server.py          # FastMCP server + experiment trust ratings
│   ├── training/              # Curriculum, multi-GPU training & checkpoint resume
│   └── eval/                  # Tier 2/3, Brand-Search & mmm_stan diagnostics
└── tests/                     # 29 automated checks
```

---

## Brand Identity

Guided by Japanese design principles (*Ma*, *Kanso*, *Shibui*, *Fukinsei*), bold grotesque typography, and plain factual copywriting. Full palette, clearspace, and voice rules live in [assets/brand/BRAND.md](assets/brand/BRAND.md).

---

## Research Foundation

- **Experimental RoAS Benchmarks Over Curve-Fitting:** [Chen & Lim (2026), *When Predictive Fit Misleads*](https://arxiv.org/abs/2611.06111v3)
- **Interventional Time-Series Simulators:** [Thumm & Chen (2026), *CausalTimePrior*](https://arxiv.org/abs/2603.11090v3)
- **Multivariate Causal Forecasting Under Sequences of Actions:** [Balik, Marttinen & Lähdesmäki (2026), *MTS-CFM*](https://arxiv.org/abs/2612.05159v1)
- **Lightweight Experimental Flag Conditioning:** [Petrović et al. (2026), *Predict and Intervene (IPFN)*](https://arxiv.org/abs/2612.22012v1)

---

## Status & Honest Limitations

**Version 4 (`1,000,000` practice worlds · `15.6M` parameters)** is complete, benchmarked, and published on [Hugging Face (`fteschner/marketcausal-pfn`)](https://huggingface.co/fteschner/marketcausal-pfn) with full JSON evaluation reports.

**Known gaps we are actively fixing for V5:**
- **Bayesian MCMC benchmark:** Current Tier 2/3 baselines compare against Ridge + adstock; a live head-to-head against PyMC-Marketing NUTS is next.
- **Collinearity widening:** Under extreme channel overlap (`ρ = 0.9`), 90% intervals now widen in the right direction (`+0.0064`), but not aggressively enough yet.
- **Retail promo heavy tails:** On real Dominick’s scanner data, `90%` interval coverage (`22.5%–40.0%`) is still under-covered on sharp promotional unit jumps.
