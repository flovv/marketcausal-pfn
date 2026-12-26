---
title: 'Zero-Shot Marketing Mix Modeling in R: Testing MarketCausal-PFN on Zalando’s Endogenous Benchmark'
description: Calling an open-weights pretrained causal foundation model for MMM from R on Zalando’s endogenous benchmark—in 612 ms on CPU, without MCMC.
image: /figures/postXX/zalando-roas-economist.png
author: "flovv"
layout: post
published: true
status: publish
tags: [r, advertising, measurement, marketing-science, mmm]
draft: no
---

Most Marketing Mix Models are surprisingly good historians and surprisingly unreliable judges. Give a standard Bayesian MMM three years of weekly spend and sales, and it will happily explain 95% of past revenue while overstating paid search ROAS by more than two-fold.

In tabular ML and time-series forecasting, foundation models (TabPFN, Chronos) changed that workflow by shifting the heavy lifting into pre-training. In Marketing Mix Modeling, however, there is still no widely adopted, open-weights pretrained model you can download and run zero-shot on a new brand. Standard frameworks—Google Meridian, PyMC-Marketing, Meta Robyn, and even neural MMMs like Google’s NNN—fit from scratch on every single account. Forecasting foundation models like Chronos-2 predict future control variables rather than causal media lift, and academic causal PFNs are trained on generic tabular or time-series graphs rather than marketing physics.

To test whether a domain-specific pretrained MMM actually works, I built and open-sourced **MarketCausal-PFN**: a 15.6M-parameter Prior-Data Fitted Network trained exclusively on one million simulated marketing worlds—with adstock carryover, saturation, pulsing TV flights, endogenous digital bidding, and demand-harvesting Brand Search. To test it on a benchmark I did not design myself, I ran it from R against the endogenous retail MMM dataset published by Niklas Heusch (Zalando SE) in August 2026.

This post has three parts. First, why Zalando’s benchmark breaks standard observational MMMs. Second, a short R script using `reticulate` and `ggthemes` to run MarketCausal-PFN zero-shot and calibrate it with a single geo-experiment. Third, the empirical results—including where the model works well and where it still falls short.

---

## 1. Why Zalando’s Benchmark Is a Better Test Than Standard MMM Sample Data

The standard sample datasets shipped with Robyn, PyMC-Marketing, or Meridian are useful for learning syntax, but they share an unrealistic simplification: media spend is largely exogenous.

In real European retail accounts, budgets are never exogenous. Finance adjusts quarterly budgets after strong quarters. Performance teams ramp Meta and Shopping spend two to three weeks *before* known clearance sales. Automated bidding rules raise Product Listing Ad (PLA) spend immediately after strong conversion weeks.

Heusch (2026) built a 156-week retail dataset (`synthetic_mmm_data.csv`, EUR 2.75M mean weekly sales, EUR 24.3M total media spend across PLA, Meta, and TV) that encodes all four coordination mechanisms explicitly, alongside two realistic data flaws:

1. **Noisy observed controls:** The observed promotion flag has only 70% recall and 15% false positives; observed price has autocorrelated measurement error (`r = 0.89`).
2. **An omitted confounder:** Market sentiment drives demand every week and is deliberately excluded from the analyst’s table.

Because spend chases demand through these channels, a standard Bayesian MMM fit to the observed columns reports a PLA ROAS of **10.66x**—more than 2.5x above the true **4.20x**—and misses the true value outside its credible interval. Even giving the MMM oracle controls only brings it down to **8.45x**.

The problem is not sampling convergence. The problem is observational confounding.

---

## 2. Running MarketCausal-PFN From R (Zero-Shot + One Geo-Test)

Instead of fitting an MCMC chain from scratch on 156 rows, **MarketCausal-PFN** learns amortized causal inference during pre-training: every training step supervises the network on known interventional `do()` queries (cutting or doubling a channel’s spend in the simulator) rather than observational sales forecasting.

Because inference is a single forward pass, calling the pretrained checkpoint from R via `reticulate` takes less than a second on a laptop CPU.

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

Where a pretrained causal model becomes practically useful is **in-context calibration**. During pre-training, MarketCausal-PFN sees optional experimental anchor tokens—simulated geo-lift tests with a measured lift and standard error—in half of all training episodes.

Heusch’s repository ships four simulated PLA go-dark geo-experiments. Below, I pass the measured treatment-minus-control sales gap from a single 4-week test (weeks 55–58, `-1,928.8K EUR`, `SE = 110.1K EUR`) directly into the model context. No refitting, no MCMC restarts:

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

## 3. Empirical Results: Honest Skepticism First, Precision After One Test

Encoding the full 156-week table and running all queries took **612 ms on a standard CPU**. Here is how MarketCausal-PFN compares to the ground truth and to the standard MMM reported in Heusch (2026):

| Channel | True ROAS | Standard MMM *(Heusch, 2026)* | MarketCausal-PFN | 90% CI | Truth in 90% CI? |
|---|---:|---:|---:|---|:---:|
| **TV** | `1.56x` | — | **`1.55x`** | `[0.11x, 4.18x]` | Yes |
| **Meta** | `2.90x` | — | **`3.37x`** | `[0.21x, 8.38x]` | Yes |
| **PLA** *(unanchored)* | `4.20x` | `10.66x` *(not in CI)* | **`2.29x`** | `[0.17x, 5.64x]` | Yes |
| **PLA** *(+1 geo-test)* | `4.20x` | `4.31x` *(2 structural tests)* | **`4.13x`** | `[1.13x, 8.83x]` | Yes |

![Zero-Shot MarketCausal-PFN on Zalando's Endogenous MMM Benchmark](/figures/postXX/zalando-roas-economist.png)

Two patterns stand out to me:

1. **Without experiments, the network is conservatively skeptical instead of overconfident.** Because it was trained on endogenous bidding and demand-harvesting Brand Search, it refused to take PLA’s strong correlation with weekly sales at face value. It underestimated PLA (`2.29x` vs. `4.20x`), kept the true value inside its 90% interval, and avoided the `10.66x` hallucination that would misallocate millions in a budget optimizer.
2. **One geo-experiment moves the posterior straight onto the truth.** Feeding a single 4-week go-dark test shifted PLA from `2.29x` to **`4.13x`**—within 1.7% of the true `4.20x`—in a fraction of a second.

---

## 4. What This Does Not Prove (And Where the Model Still Falls Short)

It is tempting to look at a single clean chart and declare victory. I would not. Several caveats matter if you are considering this workflow for real client budgets:

- **Wide credible intervals are a feature, not free precision.** Look at the 90% bands above (`[0.11x, 4.18x]` for TV, `[1.13x, 8.83x]` for anchored PLA). On a single 3-year national time series with endogenous spend, the data genuinely cannot pin down ROAS to two decimal places. If a model gives you narrow bands on 156 observational rows, it is usually importing strong priors, not discovering signal.
- **Zalando’s benchmark is still synthetic.** On real grocery scanner data (Dominick’s Finer Foods, 78 stores x 208 weeks), MarketCausal-PFN beats a regularized adstock Ridge baseline on in-store display promotions (`MAE 8.1` vs. `18.9`, `r = +0.27` vs. `-0.15`), but its 90% intervals are still under-covered (`22.5%–40.0%`) on sharp retail unit spikes.
- **This is not a full replacement for a bespoke Bayesian MMM.** Where you need custom hierarchical geo-structures, custom adstock priors, or auditable PyMC/Meridian code for a finance sign-off, full MCMC still wins. That is why the package includes tempered prior bridges (`bridges.py`) that export MarketCausal-PFN’s zero-shot estimates directly into PyMC-Marketing’s `add_lift_test_measurements()` or Google Meridian’s `PriorDistribution`.

---

## Takeaways

You do not need a foundation model to replace incrementality testing. On observational data alone, no architecture can break observational equivalence when budgets chase demand.

What a synthetically trained causal PFN *does* change is the cost of iteration. Getting an endogeneity-aware baseline and honest uncertainty bands in **under a second on CPU**—and updating them instantaneously when a geo-test lands—makes it much easier to screen accounts, size experiments, and feed sensible empirical-Bayes priors into a production MMM.

### Resources

- **Code & R/Python package:** [github.com/flovv/marketcausal-pfn](https://github.com/flovv/marketcausal-pfn)
- **Pretrained weights & benchmark reports:** [huggingface.co/fteschner/marketcausal-pfn](https://huggingface.co/fteschner/marketcausal-pfn)
- **Zalando endogenous MMM benchmark:** Heusch, N. (2026). *A Synthetic Benchmark Dataset with Endogenous Marketing Spend for Validating Marketing Mix Models*. [arXiv:2608.21130](https://arxiv.org/abs/2608.21130) | [github.com/niklas-heusch/mmm-materials](https://github.com/niklas-heusch/mmm-materials)
- **Companion geo-calibration paper:** Heusch, N. (2026). *Structural Estimation of Marketing Mix Model Parameters from Geo-Experiments*. [arXiv:2608.21128](https://arxiv.org/abs/2608.21128)
