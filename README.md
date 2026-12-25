# MarketCausal-PFN

A synthetically trained **Marketing Causal Foundation Model** built on Amortized Bayesian Inference (Prior-Data Fitted Networks) for zero-shot Marketing Mix Modeling (MMM), counterfactual `do()`-interventions, and in-context experimental anchor calibration.

## Repository Structure

```text
marketcausal-pfn/
├── configs/
│   ├── prior_v1_clean.yaml          # Stage 1 curriculum (0-20%): clean causal graphs
│   ├── prior_v2_realistic.yaml      # Stage 2 curriculum (20-70%): pulsing, collinearity, TVP drift
│   └── prior_v3_adversarial.yaml    # Stage 3 curriculum (70-100%): endogeneity, stockouts, heavy tails
├── src/marketcausal_pfn/
│   ├── scm_prior/                   # Vectorized synthetic marketing SCM & exact do()-targets
│   ├── model/                       # Permutation-invariant Axial Transformer + Riemann PPD head
│   ├── training/                    # 3-phase curriculum scheduler & infinite stream training loop
│   └── eval/                        # Loaders (Dominick's, Dunnhumby, Hillstrom, Criteo, mmm_stan) + Tier 1-3 benches
└── tests/                           # Unit tests (including permutation invariance & exact do() tests)
```

## Quickstart

Install dependencies with `uv` (recommended):

```bash
uv venv
uv pip install -e ".[dev,eval]"
```

Run tests:

```bash
pytest
```

Run a fast CPU smoke test:

```bash
marketcausal-train --smoke-test
```

Launch full curriculum training on a GPU server (1x A100 80GB / L40S 48GB):

```bash
marketcausal-train --steps 62500 --batch-size 32 --lr 3e-4 --device cuda --output-dir checkpoints
```
