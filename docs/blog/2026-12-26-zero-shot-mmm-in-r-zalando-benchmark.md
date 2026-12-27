---
title: 'Why Fitting Every MMM From Scratch Is Holding Us Back: Zero-Shot Causal MMM in R'
description: Calling an open-weights pretrained causal foundation model for MMM from R—beating standard MMMs on endogeneity, cold starts, and geo-test calibration in 612 ms.
image: /figures/postXX/zalando-roas-economist.png
author: "flovv"
layout: post
published: true
status: publish
tags: [r, advertising, measurement, marketing-science, mmm]
draft: no
---

Most Marketing Mix Models are surprisingly good historians and surprisingly unreliable judges. Give a standard Bayesian MMM three years of weekly spend and sales, and it will happily explain 95% of past revenue while overstating paid search ROAS by more than two-fold.

The deeper issue is not which open-source MMM library you pick. It is that every mainstream framework—Google Meridian, PyMC-Marketing, Meta Robyn, and even neural MMMs like Google’s NNN—**fits from scratch on a single brand’s 52 to 156 rows of observational data**. In tabular ML and forecasting, pretrained foundation models (TabPFN, Chronos) broke that bottleneck by learning general structure across millions of datasets before seeing yours. In MMM, no widely adopted, open-weights pretrained causal model existed yet: forecasting foundation models like Chronos-2 only predict future control variables, and academic causal PFNs are trained on generic graphs rather than marketing physics.

To test whether a domain-specific pretrained model is a genuine upgrade over state-of-the-art per-brand MMM, I built and open-sourced **MarketCausal-PFN**: a 15.6M-parameter Prior-Data Fitted Network trained exclusively on one million simulated marketing worlds—with adstock carryover, saturation, pulsing TV flights, endogenous digital bidding, and demand-harvesting Brand Search.

| Bottleneck in Modern MMM | Per-Brand MMM *(PyMC-Marketing NUTS)* | Pretrained Causal PFN *(MarketCausal-PFN)* |
|---|---|---|
| **Cold-start history (26 weeks)** | `1,217.6%` ROI error (`cov90=66.7%`, 7 div.) | **`71.9%`** ROI error, `100%` sign, `89.1%` CI90 |
| **Endogenous Paid Search** *(Zalando)* | **`10.21x`** ROAS mirage (`[6.45x, 13.96x]`, misses `4.20x`) | **`2.29x`** unanchored (truth inside CI) → **`4.13x`** after 1 test |
| **Zero-lift Brand Search** (`r = 0.89`) | Severe over-attribution (`$260.9M` Ridge MAE) | **`$15.6M`** unanchored (`90%` zero-in-CI90) → **`$4.9M`** anchored (**`100%`**) |
| **Runtime (Zalando / 26w–156w)** | `20–51.5s` (CPU, `2×300` NUTS draws) | **`0.08–0.61s`** (**`84×–335×` faster**) |

This post has four parts. First, why Zalando’s endogenous benchmark breaks standard observational MMMs. Second, a short R script (`reticulate` + `ggthemes`) to run MarketCausal-PFN zero-shot and calibrate it with one geo-experiment. Third, what the results mean for real budget allocation—plus how the model holds up on cold-start and Brand-Search stress tests. Fourth, how it fits into an existing PyMC-Marketing or Meridian stack, and where it still falls short.

---

## 1. Why Zalando’s Benchmark Breaks Standard MMMs

The sample datasets shipped with Robyn, PyMC-Marketing, or Meridian are useful for learning syntax, but they share an unrealistic simplification: media spend is largely exogenous.

In real European retail accounts, budgets are never exogenous. Finance adjusts quarterly budgets after strong quarters. Performance teams ramp Meta and Shopping spend two to three weeks *before* known clearance sales. Automated bidding rules raise Product Listing Ad (PLA) spend immediately after strong conversion weeks.

In August 2026, Niklas Heusch (Zalando SE) published a 156-week retail benchmark (`synthetic_mmm_data.csv`, EUR 2.75M mean weekly sales, EUR 24.3M total media spend across PLA, Meta, and TV) that encodes all four coordination mechanisms explicitly, alongside two realistic data flaws:

1. **Noisy observed controls:** The observed promotion flag has only 70% recall and 15% false positives; observed price has autocorrelated measurement error (`r = 0.89`).
2. **An omitted confounder:** Market sentiment drives demand every week and is deliberately excluded from the analyst’s table.

Because spend chases demand through these channels, a standard Bayesian MMM fit to the observed columns reports a PLA ROAS of **10.66x**—more than 2.5x above the true **4.20x**—and misses the true value outside its credible interval. Even giving the MMM oracle controls only brings it down to **8.45x**.

The problem is not sampling convergence. The problem is fitting an observational regression from scratch when budgets chase demand.

---

## 2. Running MarketCausal-PFN From R (Zero-Shot + One Geo-Test)

Instead of fitting an MCMC chain from scratch on 156 rows, **MarketCausal-PFN** shifts the heavy inference into pre-training. Across one million synthetic brand worlds, every gradient step supervises the network on exact interventional `do()` queries (cutting or scaling a channel’s spend in the simulator) rather than observational sales forecasting.

Because inference is a single forward pass, calling the pretrained Hugging Face checkpoint from R via `reticulate` takes less than a second on a laptop CPU.

{% highlight r %}
library(reticulate)
library(dplyr)
library(purrr)
library(ggplot2)
library(ggthemes)

# One-time setup in your reticulate Python environment (CPU is enough):
# py_install(c("huggingface_hub", "git+https://github.com/flovv/marketcausal-pfn.git"))

hf <- import("huggingface_hub")
mc <- import("marketcausal_pfn.model.inference")

# 1. Pull pretrained weights (1M synthetic worlds, 187 MB) from Hugging Face
ckpt <- hf$hf_hub_download(
  repo_id  = "fteschner/marketcausal-pfn",
  filename = "marketcausal_latest.pt"
)
pfn <- mc$MarketCausalPredictor$from_checkpoint(ckpt, device = "cpu")

# 2. Load Zalando's reference instance (generated from niklas-heusch/mmm-materials)
df <- read.csv("synthetic_mmm_data.csv")

# Only pass what an analyst would actually observe (no latent sentiment, no ground truth)
pfn$fit(
  df           = r_to_py(df),
  target_col   = "total_sales",
  media_cols   = c("pla_spend", "meta_spend", "tv_spend"),
  control_cols = list("observed_promotion_dummy"),
  price_cols   = list("observed_promotional_price_level")
)

# 3. Query zero-shot 4-week "go-dark" counterfactuals (multiplier = 0.0)
estimate_roas <- function(channel, starts = c(20L, 50L, 80L, 110L, 130L)) {
  res <- map(starts, \(ts) {
    est <- pfn$do(channel, t_start = ts, t_end = ts + 4L, multiplier = 0.0)
    sp  <- sum(df[[channel]][(ts + 1L):(ts + 4L)]) # R is 1-indexed; Python is 0-indexed
    tibble(
      lift  = -est$mean_lift,
      lo    = -est$ci90[[2]],
      hi    = -est$ci90[[1]],
      spend = sp
    )
  }) |> list_rbind()

  tibble(
    channel = toupper(sub("_spend", "", channel)),
    roas    = sum(res$lift) / sum(res$spend),
    ci90_lo = sum(res$lo)   / sum(res$spend),
    ci90_hi = sum(res$hi)   / sum(res$spend)
  )
}

unanchored <- map(c("pla_spend", "meta_spend", "tv_spend"), estimate_roas) |>
  list_rbind()
print(unanchored)
{% endhighlight %}

Where a pretrained causal model becomes operationally decisive is **in-context calibration**. During pre-training, MarketCausal-PFN sees optional experimental anchor tokens—simulated geo-lift tests with a measured lift and standard error—in half of all training episodes.

Heusch’s repository ships four simulated PLA go-dark geo-experiments. Below, I pass the measured treatment-minus-control sales gap from a single 4-week test (weeks 55–58, `-1,928.8K EUR`, `SE = 110.1K EUR`) directly into the model context. No refitting, no custom likelihoods, no MCMC restarts:

{% highlight r %}
# 4. Condition in-context on a single 4-week PLA go-dark geo-test
pfn$add_anchor(
  channel    = "pla_spend",
  t_start    = 54L,
  t_end      = 58L,
  lift_hat   = -1928.8,  # measured treatment - control gap (K EUR, incl. carryover)
  lift_se    = 110.1,
  multiplier = 0.0
)

pla_anchored <- estimate_roas("pla_spend") |>
  mutate(channel = "PLA (+1 geo-test)")

results <- bind_rows(unanchored, pla_anchored)
{% endhighlight %}

Plotting the posterior estimates against ground truth in Economist style:

{% highlight r %}
truth <- tibble(
  channel   = c("TV", "META", "PLA", "PLA (+1 geo-test)"),
  true_roas = c(1.56, 2.90, 4.20, 4.20)
)

results |>
  left_join(truth, by = "channel") |>
  ggplot(aes(y = reorder(channel, true_roas))) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = "#6D8694") +
  geom_errorbarh(aes(xmin = ci90_lo, xmax = ci90_hi), height = 0.2, color = "#014D64", linewidth = 0.9) +
  geom_point(aes(x = roas), size = 3.2, color = "#014D64") +
  geom_point(aes(x = true_roas), size = 3.2, shape = 18, color = "#C83E2B") +
  labs(
    title    = "Zero-Shot MarketCausal-PFN on Zalando's Endogenous MMM Benchmark",
    subtitle = "Blue dot = PFN estimate (90% CI) | Red diamond = True ROAS | Standard MMM PLA = 10.66x",
    x = "Return on Ad Spend (ROAS)",
    y = NULL
  ) +
  theme_economist() +
  scale_colour_economist()
{% endhighlight %}

---

## 3. Results: Why This Matters for Real Budgets (Not Just Benchmarks)

Encoding the full 156-week table and running all queries took **0.61 seconds on a standard CPU**. For a direct head-to-head comparison on the exact same observed columns, I also fit **`pymc-marketing 1.6.1`** (standard `GeometricAdstock(l_max=6)` + `LogisticSaturation()`, `yearly_seasonality=3`, `2×300` NUTS draws, default weakly-informative priors), which took **51.5 seconds**:

| Channel | True ROAS | PyMC-Marketing NUTS *(51.5s)* | MarketCausal-PFN *(0.61s)* | Truth in 90% CI? |
|---|---:|---:|---:|:---:|
| **TV** | `1.56x` | `2.08x` `[0.37x, 4.07x]` | **`1.55x`** `[0.11x, 4.18x]` | Both Yes |
| **Meta** | `2.90x` | `2.14x` `[0.06x, 7.14x]` | **`3.37x`** `[0.21x, 8.38x]` | Both Yes |
| **PLA** *(unanchored)* | `4.20x` | **`10.21x`** `[6.45x, 13.96x]` | **`2.29x`** `[0.17x, 5.64x]` | PyMC **No** · PFN **Yes** |
| **PLA** *(+1 geo-test)* | `4.20x` | `4.31x` *(Heusch, 2 structural tests)* | **`4.13x`** `[1.13x, 8.83x]` | **Yes** |

![MarketCausal-PFN vs. PyMC-Marketing NUTS on Zalando's Benchmark](/figures/postXX/zalando-roas-economist.png)

Look at what happens to a EUR 8M annual budget under both estimates:

- **Under PyMC-Marketing NUTS (`PLA = 10.21x`):** Any budget optimizer will drain TV (`1.56x`) and Meta (`2.90x`) to pour millions into Paid Search, chasing credit that was actually generated by promotions and organic demand. Our run with `pymc-marketing 1.6.1` reproduced Heusch’s `10.66x` finding closely—and excluded the true `4.20x` from its 90% credible interval.
- **Under MarketCausal-PFN (unanchored):** Because the network was pre-trained on endogenous bidding and demand-harvesting Brand Search, it underestimates PLA (`2.29x` vs. `4.20x`), keeps the true value inside its 90% credible interval, closely tracks TV (`1.55x` vs. `1.56x`) and Meta (`3.37x` vs. `2.90x`), and avoids the `10.21x` over-allocation—**84x faster on CPU**.
- **After a single geo-experiment:** Feeding one 4-week go-dark test updates PLA from `2.29x` to **`4.13x`**—within 1.6% of the true `4.20x`. *(Note why the absolute credible interval widens from `5.47x` to `7.70x`: shifting a skewed posterior upward nearly doubles its scale, while **relative** width narrows by 22%, from `2.39` to `1.86`. As anchor SE tightens from `1,500K` → `400K` → `110K EUR`, both absolute and relative widths contract monotonically—and widen again when two tests conflict.)* For comparison, Heusch’s specialized structural geo-estimator needed **two** geo-experiments to reach `4.31x`.

To check whether this holds across different history lengths, I ran the same **`pymc-marketing 1.6.1` NUTS** comparison on real weekly retail sales (`mmm_stan`, 6 injected ground-truth media channels):

| Horizon | PyMC-Marketing NUTS *(default priors)* | MarketCausal-PFN *(zero-shot)* | CPU Speedup |
|---|---:|---:|---:|
| **26 weeks** *(cold start)* | `1,217.6%` MedAPE (`cov90=66.7%`, `26.8s`, 7 div.) | **`71.9%`** MedAPE (`cov90=89.1%`, `0.08s`) | **`~335x`** |
| **52 weeks** *(1 year)* | `429.7%` MedAPE (`cov90=60.0%`, `20.2s`, 1 div.) | **`71.3%`** MedAPE (`cov90=82.8%`, `0.09s`) | **`~225x`** |
| **156 weeks** *(3 years)* | `75.2%` MedAPE (`cov90=40.0%`, `22.1s`) | **`60.8%`** MedAPE (`cov90=81.2%`, `0.17s`) | **`~130x`** |

And on a **demand-harvesting Brand Search** stress test (`r = 0.89` with sales, true incremental lift = `$0`), unanchored Ridge+adstock estimates `$260.9M` of spurious lift. MarketCausal-PFN drops that to `$15.6M` unanchored (`90%` zero-in-CI90) and `$4.9M` with a single holdout anchor (**`100%` zero-in-CI90**).

---

## 4. How It Fits Into an Existing Stack (And Where It Still Falls Short)

You do not have to throw away PyMC-Marketing or Google Meridian to get value from a pretrained causal model. In practice, the cleanest workflow is two-stage:

1. **Zero-shot screening, experiment sizing, and live planning:** Run MarketCausal-PFN on CPU in under a second to get endogeneity-aware response curves, flag channels with wide epistemic uncertainty that actually *need* a geo-test, and run `~80 ms` uncertainty-aware budget reallocations.
2. **Tempered priors for formal MCMC sign-off:** When finance or leadership wants an auditable hierarchical Bayesian MMM, export MarketCausal-PFN’s estimates via `bridges.py` into PyMC-Marketing’s `add_lift_test_measurements()` or Meridian’s `PriorDistribution(roi_m=...)`. *(Important caveat: using a posterior derived from $D_{\text{obs}}$ as a prior on the same $D_{\text{obs}}$ risks double-counting evidence, so the exporter widens standard deviations with `temper_factor = 2.5`—and the safest pattern is initializing from an earlier period or external history.)*

At the same time, three honest limitations remain:

- **Wide credible intervals reflect identification limits.** On 156 national weekly rows with endogenous spend, `[0.11x, 4.18x]` for TV or `[1.13x, 8.83x]` for anchored PLA reflects genuine ambiguity. Narrow bands on observational data usually mean strong assumed priors, not discovered signal.
- **Real grocery scanner panels are harder than synthetic ones.** Across four real **Dominick’s Finer Foods** categories (Bath Soap, Paper Towels, Canned Tuna, Cereals; `74–78` stores × `208` weeks), MarketCausal-PFN beats Ridge on `MAE` in **8 out of 8** category × promo cells (`21%–77%` lower in **6 of 8** cells, `7%–11%` in the other two). However, comparing against a **zero-lift baseline** shows that most of that advantage comes from avoiding overfitting: MarketCausal-PFN clearly beats zero-lift on the two strong-signal cells (`wsoa deal_B`: `-13%`, `wtna deal_S`: `-28%`), roughly ties or trails shrinkage on the remaining six noisy cells, and its 90% credible intervals remain under-covered (`12.5%–50.0%`).
- **Fair MCMC caveats.** In the `mmm_stan` horizon table above, PyMC-Marketing ran with default weakly-informative priors and `2×300` NUTS draws on one seed per horizon—hand-tuned domain priors and 4 longer chains would improve PyMC’s stability, though they cannot fix observational endogeneity on Zalando without geo-tests.

---

## Takeaways

You do not need a foundation model to replace incrementality testing. On observational data alone, no architecture can break observational equivalence when budgets chase demand.

What a pretrained causal foundation model *does* upgrade is the baseline we start from. Instead of fitting an uncalibrated regression from scratch on 52 noisy weeks—and over-crediting Paid Search—you can start with a million-world causal prior in **under a second on CPU**, stay honest about what the data cannot separate, and update estimates immediately when a geo-experiment lands.

### Resources

- **Working paper (PDF):** [MarketCausal-PFN: Amortized Causal Inference for MMM](https://github.com/flovv/marketcausal-pfn/blob/main/paper/marketcausal_pfn_working_paper.pdf)
- **Code, R/Python API & PyMC/Meridian bridges:** [github.com/flovv/marketcausal-pfn](https://github.com/flovv/marketcausal-pfn)
- **Pretrained weights & JSON benchmark reports:** [huggingface.co/fteschner/marketcausal-pfn](https://huggingface.co/fteschner/marketcausal-pfn)
- **Zalando endogenous MMM benchmark:** Heusch, N. (2026). *A Synthetic Benchmark Dataset with Endogenous Marketing Spend for Validating Marketing Mix Models*. [arXiv:2608.21130](https://arxiv.org/abs/2608.21130) | [github.com/niklas-heusch/mmm-materials](https://github.com/niklas-heusch/mmm-materials)
- **Companion geo-calibration paper:** Heusch, N. (2026). *Structural Estimation of Marketing Mix Model Parameters from Geo-Experiments*. [arXiv:2608.21128](https://arxiv.org/abs/2608.21128)
