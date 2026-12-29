---
title: 'A Fast First Pass for MMM: Using a Pretrained Causal Model in R'
description: How to use MarketCausal-PFN from R for sub-second MMM screening, experiment sizing, and instant geo-test updates without refitting MCMC.
image: /figures/postXX/zalando-roas-economist.png
author: "flovv"
layout: post
published: true
status: publish
tags: [r, advertising, measurement, marketing-science, mmm]
draft: no
---

Most Marketing Mix Modeling projects spend too much time waiting on the model and not enough time making decisions. You pull two or three years of weekly spend, wait for MCMC chains to converge, tweak a prior because paid search came back at 10x ROAS, and run the whole thing again. Two weeks later a geo-test finishes, and you start over.

That workflow makes sense when every model has to learn from scratch on a single brand's 52 to 156 rows. It makes less sense for the first pass, quick scenario checks, or updating an existing view the morning a new experiment lands.

To speed up my own daily workflow, I built and open-sourced **MarketCausal-PFN**: a pretrained causal model for MMM that runs in **under a second on a laptop CPU** and accepts geo-experiment results directly as context—no refitting, no custom likelihoods. You can call it straight from R.

## Short practical advice on using a pretrained MMM

1. **Use it as your Monday-morning baseline, not your final verdict.** Load your weekly CSV, get endogeneity-aware ROAS ranges in less than a second, and see immediately which channels are pinned down and which ones are guesswork.
2. **Use wide intervals to pick your next geo-test.** A wide 90% range is not a bug—it is your testing roadmap. Spend your holdout budget where the uncertainty actually costs you money.
3. **Drop in experiments as they finish—and check how noisy they are.** Pass both the measured lift and its standard error. Noisy, underpowered tests barely move the estimate; precise tests steadily pull it toward the experimental truth; conflicting tests visibly widen the band so your team knows to run a tie-breaker.
4. **Keep PyMC-Marketing or Meridian for formal sign-off.** When finance wants an auditable hierarchical model, hand off tempered priors from an earlier period—just avoid feeding a posterior derived from the exact same data back into itself.
5. **Know where it is weak.** On real retail scanner panels with noisy binary promotions, it still struggles to beat simple zero-lift shrinkage outside strong-signal promotions.

This post focuses on **daily usage**: how to run MarketCausal-PFN from R, how it behaves when you feed it real-world style geo-tests (good, noisy, and conflicting), and how it fits alongside the MMM stack you already use.

---

## 1. The Daily Workflow in R (Zero-Shot in Under a Second)

The setup takes one minute inside R via `reticulate`. You download the pretrained weights once from Hugging Face (`187 MB`), point the model at your weekly table, and ask counterfactual "what if we turned this channel off?" questions.

Below I run it on the public **Zalando endogenous MMM benchmark** (`156` weeks, EUR 2.75M mean weekly sales, EUR 24.3M spend across PLA, Meta, and TV), where budgets deliberately chase promotions and demand—and where a standard observational PyMC-Marketing run reports PLA at **10.21x** instead of the true **4.20x**.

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

# 1. Pull pretrained weights from Hugging Face (cached locally after first run)
ckpt <- hf$hf_hub_download(
  repo_id  = "fteschner/marketcausal-pfn",
  filename = "marketcausal_latest.pt"
)
pfn <- mc$MarketCausalPredictor$from_checkpoint(ckpt, device = "cpu")

# 2. Pass only columns an analyst actually observes
df <- read.csv("synthetic_mmm_data.csv")
pfn$fit(
  df           = r_to_py(df),
  target_col   = "total_sales",
  media_cols   = c("pla_spend", "meta_spend", "tv_spend"),
  control_cols = list("observed_promotion_dummy"),
  price_cols   = list("observed_promotional_price_level")
)

# 3. Query full-horizon counterfactual ROAS (0 = complete holdout)
estimate_roas <- function(channel, label = toupper(sub("_spend", "", channel))) {
  est   <- pfn$do(channel, t_start = 0L, t_end = nrow(df), multiplier = 0.0)
  spend <- sum(df[[channel]])
  tibble(
    channel = label,
    roas    = -est$mean_lift / spend,
    ci90_lo = -est$ci90[[2]] / spend,
    ci90_hi = -est$ci90[[1]] / spend
  )
}

unanchored <- map(c("tv_spend", "meta_spend", "pla_spend"), estimate_roas) |>
  list_rbind()
print(unanchored)
{% endhighlight %}

What you get back is intentionally cautious on the confounded channel:

| Channel | True ROAS | Default PyMC-Marketing *(51.5s)* | MarketCausal-PFN *(CPU, <1s)* | Truth in 90% CI? |
|---|---:|---:|---:|:---:|
| **TV** | `1.56x` | `2.08x` `[0.37x, 4.07x]` | `3.52x` `[0.14x, 11.71x]` | Both Yes |
| **Meta** | `2.90x` | `2.14x` `[0.06x, 7.14x]` | **`3.13x`** `[0.12x, 10.37x]` | Both Yes |
| **PLA** *(unanchored)* | `4.20x` | **`10.21x`** `[6.45x, 13.96x]` | **`1.96x`** `[0.08x, 6.45x]` | PyMC **No** · PFN **Yes** |

Notice the practical difference on a EUR 8M media plan. Default PyMC-Marketing tells you to shift budget *into* Paid Search at `10.21x` and misses the true `4.20x` outside its 90% interval. MarketCausal-PFN keeps all three true values inside its credible intervals and avoids the Paid Search mirage—in under a second on CPU.

---

## 2. Adding Geo-Tests Without Refitting (The Best Part for Daily Use)

In day-to-day measurement, experiments never arrive all at once. One test finishes in March, another in June, and sometimes an agency sends over an underpowered regional test with a huge standard error.

With `add_anchor()`, you pass the measured lift and standard error straight into the model context—no MCMC restart required:

{% highlight r %}
# Add a 4-week PLA go-dark geo-test (measured gap in K EUR, incl. carryover)
pfn$add_anchor(
  channel    = "pla_spend",
  t_start    = 54L,
  t_end      = 58L,
  lift_hat   = -1928.8,  # treatment minus control sales gap
  lift_se    = 110.1,    # standard error from your geo-test tool
  multiplier = 0.0
)

pla_after_1 <- estimate_roas("pla_spend", label = "PLA (+1 geo-test)")
{% endhighlight %}

What makes this genuinely usable in front of stakeholders is how the model treats **test quality**:

| What you feed into `add_anchor()` | PLA ROAS estimate | 90% CI width | What it means operationally |
|---|---:|---:|---|
| **No experiment** | `1.96x` | `6.38x` | Cautious starting view |
| **1 very noisy test** (`SE = 1,500K EUR`) | `1.97x` | `6.41x` | Ignores underpowered noise |
| **1 moderate test** (`SE = 400K EUR`) | `2.23x` | `7.22x` | Modest nudge toward truth |
| **1 precise test** (`SE = 110K EUR`) | `2.50x` | `8.25x` | Meaningful update |
| **2 precise tests** (`SE = 110K EUR` each) | `2.83x` | `9.28x` | Error keeps dropping (`53% → 33%`) |
| **Conflicting tests** (positive + null `0`) | `4.09x` | **`18.39x`** | Uncertainty doubles—flags disagreement |

That last row matters more than any single point estimate. When two clean geo-tests disagree, you do not want a model that quietly averages them and projects false confidence. You want the interval to blow up so everyone in the room sees that the evidence conflicts.

![MarketCausal-PFN vs. PyMC-Marketing NUTS on Zalando's Benchmark](/figures/postXX/zalando-roas-economist.png)

If you want to recreate the chart in your own R session with Economist styling:

{% highlight r %}
truth <- tibble(
  channel   = c("TV", "META", "PLA", "PLA (+1 geo-test)"),
  true_roas = c(1.56, 2.90, 4.20, 4.20)
)

bind_rows(unanchored, pla_after_1) |>
  left_join(truth, by = "channel") |>
  ggplot(aes(y = reorder(channel, true_roas))) +
  geom_vline(xintercept = 1.0, linetype = "dashed", color = "#6D8694") +
  geom_errorbarh(aes(xmin = ci90_lo, xmax = ci90_hi), height = 0.2, color = "#014D64", linewidth = 0.9) +
  geom_point(aes(x = roas), size = 3.2, color = "#014D64") +
  geom_point(aes(x = true_roas), size = 3.2, shape = 18, color = "#C83E2B") +
  labs(
    title    = "Fast First Pass, Honest Ranges, Instant Geo-Test Updates",
    subtitle = "Blue dot = MarketCausal-PFN (90% CI) | Red diamond = True ROAS",
    x = "Return on Ad Spend (ROAS)",
    y = NULL
  ) +
  theme_economist() +
  scale_colour_economist()
{% endhighlight %}

---

## 3. Where It Fits in a Real Team’s Stack

I do not use MarketCausal-PFN to replace PyMC-Marketing or Google Meridian. I use it for the **90% of meetings where speed and honest uncertainty beat waiting for a full refit**:

1. **New-client onboarding & short histories:** When a brand only has 26 to 52 weeks of clean data, default per-brand MCMC struggles badly. On a 26-week semi-synthetic retail test, default PyMC-Marketing had `1,217.6%` median ROI error; MarketCausal-PFN landed at `53.6%` in `0.05s`.
2. **Live budget meetings:** Re-querying holdout and heavy-up scenarios (`multiplier = 0.5`, `1.5`, `2.0`) takes milliseconds instead of hours, so you can explore trade-offs live with planners.
3. **Prioritizing which channel to test next:** Sort channels by interval width and spend at risk. Put your next geo-test where the range is widest—not where the dashboard looks prettiest.
4. **Handoff to formal Bayesian MMM:** When finance needs an auditable final model, export tempered priors with `bridges.py` into PyMC-Marketing or Meridian—ideally derived from an earlier period so you do not count the same weeks twice.

### How it compares for real budget allocation

Across an independent **25-scenario budget-allocation benchmark** (covering clean baselines, collinearity, endogeneity, saturation traps, and structural breaks), querying a **recent planning window** (the last 13–26 weeks) after fitting on full history recovers **87.6%–88.4% of optimal Oracle revenue** in ~240 ms per scenario at \$0.00 cost—beating a structured 5-step coding agent (`86.5%`, `57s`, \$2.60), classical Adstock + Hill NLS (`85.8%`), an equal split (`83.7%`), and keeping historical spend (`77.9%`). Unassisted chat LLMs dropped below doing nothing (`72.6%`).

*Daily usage tip:* always **fit on the full history**, then pass a **recent planning window** (`last 13–26 weeks`) to `optimize_budget_allocation()`. Use the optimizer's smoothed response curve for budget shifts rather than raw `±10%` finite differences.

### Honest limitations to keep in mind

- **Wide bands are real.** With 156 national weekly rows and endogenous spend, a band like `[0.14x, 11.71x]` tells you observational data alone cannot pin TV down. Treat that as a prompt to design a test, not as a reason to hide the uncertainty.
- **Noisy retail promotions are hard.** On four real **Dominick's Finer Foods** grocery categories, MarketCausal-PFN beats Ridge regression across every category and promotion type, but against a simple zero-lift baseline it only clearly wins on the strongest-signal promotions—and its intervals are too narrow there.
- **It moves conservatively on a single test.** Because the model is tuned to ignore noisy, uninformative experiments rather than chase them, one 4-week test nudges the full 3-year PLA estimate (`1.96x → 2.50x`) instead of snapping all the way to `4.20x`. A second consistent test moves it further (`2.83x`).

---

## Takeaways

You do not need a foundation model to replace incrementality testing. No algorithm can read a brand's mind when budgets chase demand.

What you *do* get is a much better daily starting point: a causal baseline that runs in under a second on CPU, refuses to panic over noisy tests, flags conflicting evidence visibly, and plugs cleanly into R and your existing MMM stack.

### Resources

- **Code, R/Python API & PyMC/Meridian bridges:** [github.com/flovv/marketcausal-pfn](https://github.com/flovv/marketcausal-pfn)
- **Pretrained weights (MIT license):** [huggingface.co/fteschner/marketcausal-pfn](https://huggingface.co/fteschner/marketcausal-pfn)
- **Full working paper (for the math and ablations):** [marketcausal_pfn_working_paper.pdf](https://github.com/flovv/marketcausal-pfn/blob/main/paper/marketcausal_pfn_working_paper.pdf)
- **Zalando endogenous MMM benchmark:** Heusch, N. (2026). *A Synthetic Benchmark Dataset with Endogenous Marketing Spend for Validating Marketing Mix Models*. [arXiv:2608.21130](https://arxiv.org/abs/2608.21130) | [github.com/niklas-heusch/mmm-materials](https://github.com/niklas-heusch/mmm-materials)
