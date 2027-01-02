<p align="left">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/brand/marketcausal-lockup-dark.svg" />
    <source media="(prefers-color-scheme: light)" srcset="assets/brand/marketcausal-lockup-light.svg" />
    <img alt="MarketCausal-PFN" src="assets/brand/marketcausal-lockup-light.svg" width="380" />
  </picture>
</p>

# Most marketing models are great historians. We built a judge.

A model can explain **98%** of last year and still waste next quarter’s budget.

**MarketCausal-PFN** learns cause-and-effect from **1.6 million** simulated business worlds *before* it ever sees your data. Give it a brand’s weekly history and it tells you what actually drove the sale—**in under a second on CPU, with an honest range.**

`88.4% Oracle Budget Recovery` · `82.6% mROI Rank` · `47.1% Cold-Start Error` · **[V7 Weights on Hugging Face →](https://huggingface.co/fteschner/marketcausal-pfn)** · **[Working Paper (PDF) →](paper/marketcausal_pfn_working_paper.pdf)**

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
Every forecast ships with clear **50% and 90% credible intervals**. When you plug in a real geo-lift, holdout, or brand-lift study, precision-gated cross-attention (`v2_precision`) updates in milliseconds, ignores uninformative noisy tests (reverting cleanly as `SE → ∞`), and flags low-SNR experiments automatically (`HIGH`, `MODERATE`, or `LOW_NOISY_WARNING`).

---

## How It Works

1. **Practice on realistic worlds.** Weekly simulations with seasonality, holiday spikes, promotions, price changes, creative fatigue, sparse brand surveys, collinear twin channels, and demand-chasing Brand Search.
2. **Ask “what if?”—not “what happened?”.** Every training step supervises the network on concrete counterfactuals—including full holdouts (`0.0×`), local marginal slopes (`0.8×–1.2×`), and heavy-ups (`1.5×–2.0×`)—against the simulator’s hidden ground truth.
3. **Stay honest under uncertainty.** Wide ranges when data is ambiguous; tighter ranges when evidence is clear.
4. **Update instantly with real tests.** Drop in a holdout or geo-lift result—no slow MCMC refitting required.

---

## What You Get Today

- **Sub-second scenario planning:** Zero-shot incremental lift and diminishing-returns curves (`<250 ms` per brand on CPU).
- **Uncertainty-aware budget optimizer & smooth mROI ranking:** Multi-channel reallocation (`optimize_budget_allocation`) and single-batch isotonic PCHIP marginal iROAS estimation (`estimate_marginal_iroas`) in [optimizer.py](src/marketcausal_pfn/optimizer.py).
- **PyMC-Marketing & Google Meridian bridges:** Export tempered empirical-Bayes priors directly into `add_lift_test_measurements()` or `PriorDistribution(roi_m=...)` ([bridges.py](src/marketcausal_pfn/bridges.py)).
- **AI assistant server (MCP):** 6 ready-to-use tools (`marketcausal-mcp`) with automatic uncertainty and noisy-test warnings.
- **Sales MMM + Brand KPI support:** Dedicated **Brand KPI** (`prior_brand_kpi.yaml`) and **Retail Promo** (`prior_retail_promo.yaml`) curricula alongside Stages 1–3 sales priors.
- **Working paper & practitioner guide:** [Working Paper v0.5 (PDF)](paper/marketcausal_pfn_working_paper.pdf) and R/`reticulate` walkthrough in [docs/blog/2026-12-26-zero-shot-mmm-in-r-zalando-benchmark.md](docs/blog/2026-12-26-zero-shot-mmm-in-r-zalando-benchmark.md).

---

## Proof So Far (`1,600,000` Practice Worlds · `15.6M` Parameters · V7 Default)

### 1. External Budget-Allocation Benchmark (`MMM Truth-Recovery v1.1`, 25 Opaque Scenarios)
Fitted on full 130-week history and queried on recent planning windows (`last 13w / 26w / 39w`) using `optimize_budget_allocation` + `estimate_marginal_iroas`:

| Model / Baseline | % Oracle Revenue | vs. Status Quo | mROI Pairwise Rank | Latency / Scenario | Cost (25) |
|---|---:|---:|---:|---:|---:|
| **`MarketCausal-PFN V7 (last 13w)`** | **`88.4%`** | **`+10.5 pp`** | `81.3%` | `242 ms` | **`$0.00`** |
| **`MarketCausal-PFN V7 (last 26w)`** | **`87.6%`** | **`+9.7 pp`** | `81.4%` | `273 ms` | **`$0.00`** |
| **`MarketCausal-PFN V7 (last 39w)`** | **`87.6%`** | **`+9.7 pp`** | **`82.6%`** | `213 ms` | **`$0.00`** |
| `python_agent_v2` *(structured 5-step LLM agent)* | `86.5%` | `+8.7 pp` | `78.6%` | `57,000 ms` | `$2.60` |
| `Adstock + Hill NLS` *(`lsq_linear`)* | `85.8%` | `+7.9 pp` | `81.8%` | `~800 ms` | `$0.00` |
| `Equal Split` *(20% each)* | `83.7%` | `+5.8 pp` | `41.6%` | `<1 ms` | `$0.00` |
| `Ridge + Adstock + Log` | `82.5%` | `+4.6 pp` | `82.6%` | `~5 ms` | `$0.00` |
| `Status Quo` *(Historical Mean)* | `77.9%` | `0.0 pp` | `41.6%` | `<1 ms` | `$0.00` |

### 2. Cold-Start Horizons (`mmm_stan`, 6 Injected Ground-Truth Channels)

| Horizon | Default PyMC-Marketing NUTS | Ridge + Adstock | **MarketCausal-PFN V7** | Anchor Endo MAE Δ |
|---|---:|---:|---:|---:|
| **26 weeks** *(cold start)* | `1,217.6%` *(26.8 s)* | `192.0%` | **`47.1%`** *(59 ms, `100%` sign)* | **`−19.1%`** |
| **52 weeks** *(1 year)* | `429.7%` *(20.2 s)* | `272.6%` | **`76.5%`** *(88 ms, `100%` sign)* | **`−7.8%`** |
| **156 weeks** *(3 years)* | `75.2%` *(22.1 s)* | `116.7%` | **`60.9%`** *(128 ms, `100%` sign)* | **`−9.6%`** |

### 3. Endogeneity, Brand-Search Confounding & Precision-Gated Anchoring
- **Brand-Search confounding (`r = 0.89`, true lift = `$0`):** V7 drops spurious lift from **`$260.9M` (Ridge)** to **`$19.2M` unanchored** (`80%` zero-in-CI90) and **`$17.0M` anchored** (**`90%` zero-in-CI90**). *(Archived V4 reaches `$15.6M → $4.9M`, `90% → 100%`, without bounded OOD SE gating.)*
- **Precision-gated geo-test safety (Zalando `arXiv:2608.21130`):** Default PyMC-Marketing NUTS overestimates Paid Search at **`10.21×`** (`[6.45×, 13.96×]`, missing the true `4.20×`). V7 stays conservative unanchored, ignores uninformative noise (exact reversion across all ROAS rows at `SE = 100×`), updates monotonically with precise tests (`1.21× → 2.47× → 2.57×`), and pulls downward when a conflicting null test is added (`2.34×`).

---

## Quickstart

```bash
uv venv
uv pip install -e ".[dev,eval]"
pytest   # 32 passing tests
```

Download the pretrained **V7 (`1.6M`-episode)** weights from [Hugging Face](https://huggingface.co/fteschner/marketcausal-pfn) (V6 and V4 are archived under `v6/` and `v4/`):

```python
from huggingface_hub import hf_hub_download
from marketcausal_pfn.model.inference import MarketCausalPredictor
from marketcausal_pfn.optimizer import estimate_marginal_iroas, optimize_budget_allocation

ckpt = hf_hub_download(repo_id="fteschner/marketcausal-pfn", filename="marketcausal_latest.pt")
predictor = MarketCausalPredictor.from_checkpoint(ckpt, device="cpu")

# 1. Fit on full weekly history, then query a recent planning window (e.g. last 26 weeks)
# predictor.fit(df, target_col="sales", media_cols=["tv", "meta", "search"])
# mroi = estimate_marginal_iroas(predictor, win_spend, t_start=len(df) - 26, t_end=len(df))
# plan = optimize_budget_allocation(predictor, win_spend, t_start=len(df) - 26, t_end=len(df))
```

Run the real-baseline benchmark (`mmm_stan`), Brand-Search stress test, or Dominick’s Tier 2 DiD benchmark:

```bash
marketcausal-tier3 checkpoints/marketcausal_latest.pt --baseline-csv data/mmm_stan.csv
marketcausal-brand-bench checkpoints/marketcausal_latest.pt --cases 10
marketcausal-tier2 checkpoints/marketcausal_latest.pt --movement-csv data/dominicks/wsoa.csv --top-upcs 1 --promo-col deal_B
```

Launch the AI assistant tool server (MCP):

```bash
uv pip install -e ".[mcp]"
marketcausal-mcp --checkpoint checkpoints/marketcausal_latest.pt --device cpu
```

Train V7 on GPU (or open [notebooks/train_kaggle.ipynb](notebooks/train_kaggle.ipynb) for free Kaggle `T4 x2`):

```bash
marketcausal-train --steps 100000 --batch-size 16 --lr 2e-4 --num-workers 2 \
  --anchor-encoder v2_precision --anchor-se-scale 0.30 \
  --device cuda --precision auto --multi-gpu --output-dir checkpoints
```

---

## Project Layout

```text
marketcausal-pfn/
├── assets/brand/              # Vector icons, lockups, BRAND.md & launch video
├── configs/                   # Stage 1–3 sales curricula + prior_brand_kpi.yaml + prior_retail_promo.yaml
├── docs/blog/                 # Practitioner R walkthrough & Economist-style charts
├── notebooks/
│   └── train_kaggle.ipynb     # Plug-and-play Kaggle T4 x2 training & evaluation
├── paper/
│   ├── main.tex               # Working paper v0.5 LaTeX source & 26 verified refs
│   └── marketcausal_pfn_working_paper.pdf
├── src/marketcausal_pfn/
│   ├── scm_prior/             # Synthetic marketing, retail promo & Brand KPI simulator
│   ├── model/                 # Permutation-invariant axial Transformer, v2_precision & Riemann head
│   ├── optimizer.py           # Budget optimizer + single-batch PAVA/PCHIP mROI estimator
│   ├── bridges.py             # PyMC-Marketing & Google Meridian prior exporters
│   ├── mcp_server.py          # FastMCP server + experiment trust ratings
│   ├── training/              # Curriculum, multi-GPU training & checkpoint resume
│   └── eval/                  # Tier 2/3, Brand-Search & mmm_stan diagnostics
└── tests/                     # 32 automated checks
```

---

## Brand Identity

Guided by Japanese design principles (*Ma*, *Kanso*, *Shibui*, *Fukinsei*), bold grotesque typography, and plain factual copywriting. Full palette, clearspace, and voice rules live in [assets/brand/BRAND.md](assets/brand/BRAND.md).

---

## Research Foundation

- **Endogenous MMM Benchmark & Geo-Calibration:** [Heusch (2026), *A Synthetic Benchmark Dataset with Endogenous Marketing Spend*](https://arxiv.org/abs/2608.21130) & [*Structural Estimation from Geo-Experiments*](https://arxiv.org/abs/2608.21128)
- **Experimental RoAS Benchmarks Over Curve-Fitting:** [Chen & Lim (2026), *When Predictive Fit Misleads*](https://arxiv.org/abs/2611.06111v3)
- **Interventional Time-Series Simulators:** [Thumm & Chen (2026), *CausalTimePrior*](https://arxiv.org/abs/2603.11090v3)
- **Multivariate Causal Forecasting Under Sequences of Actions:** [Balik, Marttinen & Lähdesmäki (2026), *MTS-CFM*](https://arxiv.org/abs/2612.05159v1)
- **Lightweight Experimental Flag Conditioning:** [Petrović et al. (2026), *Predict and Intervene (IPFN)*](https://arxiv.org/abs/2612.22012v1)

---

## Status & Honest Limitations

**Version 7 (`1,600,000` practice worlds · `15.6M` parameters · `v2_precision`)** is live as the default checkpoint on [Hugging Face (`fteschner/marketcausal-pfn`)](https://huggingface.co/fteschner/marketcausal-pfn), with **V6** (`v6/`) and **V4** (`v4/`) archived alongside all JSON evaluation reports.

**Known limitations:**
- **Real grocery scanner panels remain hard:** Across four **Dominick’s Finer Foods** categories, MarketCausal-PFN beats Ridge across all 8 category × promo cells, but only clearly outperforms zero-lift shrinkage on the two strongest-signal cells, with under-covered 90% intervals (`7.5%–50.0%`) against noisy single-store DiD estimates.
- **Conservative single-test anchor updates:** Precision-gated checkpoints guarantee exact reversion under extreme noise (`SE → ∞`) at the cost of more cautious single-test shifts (`1.21× → 2.47×` on Zalando PLA vs. true `4.20×`).
- **Additional Bayesian frameworks & real ad experiments next:** This release includes 4-chain domain-informative and experiment-calibrated PyMC-Marketing NUTS baselines across multiple seeds; benchmarking against Google Meridian and a public real-world advertising geo-experiment dataset remain top priorities.

## License

MIT — see [LICENSE](LICENSE).
