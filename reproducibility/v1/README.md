# TALA v1 results

This bundle covers the published experiments in [arXiv v1](https://arxiv.org/html/2611.39694v1).
The manifest in each data directory records SHA-256 checksums and row counts.
The repository's code license covers the scripts. The data bundle is shared
with author authorization. It has no separately declared reuse license.

| Source | Scope |
|---|---|
| `paper_tables/` | Published Tables 1–3, 5–6, 10 and 15–17, with their original display precision. |
| `data/isoflops_results.csv` | The 92 arXiv v1 IsoFLOPs endpoints, four architectures × 23 budget/depth settings. |
| `data/training_curves.csv` | 15,290 logged observations for the four Figure 5 models. |
| `data/fixed_depth_metrics.csv` and `data/fixed_depth_task_scores.csv` | Seven Table 2 models and 105 task scores at the 20B endpoints. |
| `data/sharing_span_results.csv` | Five aggregates for the Figure 3 and Table 5 sharing-span sweep. |
| `data/recursion_depth*.csv` and `data/kv_compression*.csv` | Figure 6 aggregates and paired bootstrap intervals. |

The IsoFLOPs training results are limited to the 92 endpoints used for the
v1 paper's scaling analysis. Table 1 selects 16 checkpoints from that same
set. Table 10 gives fitted coefficients. The Figure 5 training trajectories
come from the separate fixed-depth 20B comparison. The validator pins the
approved IsoFLOPs CSV independently of the file manifest.

The original-aggregate files contain selected fields from the v1 research
ledgers. They omit run identifiers, dataset manifests, model states, raw
documents, per-example outputs and the original training order. Non-loop
results use the published rounded values in Tables 3 and 15–17. Figure 2
diagnostics and Figure 7 inputs are outside this data bundle.

`processed_positions` and `tokens` include the training accounting positions
defined in the resolved configs. For scaling, `canonical_flops_per_position`
is in FLOPs and `actual_train_flops` is F × D. The fit uses actual compute.
C1–C4 are the nominal budgets 3e18, 1e19, 3e19 and 1e20 FLOPs. The
`internal_family` column uses the four public identifiers expected by
`analysis/fit_scaling.py`. The retained LPT-MLA C4/L16 point is marked outside
the verified matched stream as in the descriptive fit. Separately, † in
Table 1 marks selected LPT-MLA downstream comparisons with unverified sample
equivalence at the largest two budgets.

KV columns report logical persistent BF16 bytes per token. Table 6 divides
the whole-model value by 18 physical layers. Values labeled `EF` equal
10¹⁸ FLOPs. NLL is in nats per valid target. The `avg9_fraction` and
`avg6_fraction` columns are proportions. Task columns in the published tables
and `score_percent` in the aggregate task file are percentages. The
fixed-depth ledger records 500 examples for each RULER task. The Figure 6
intervals use paired document bootstrap over 1,058 held-out documents with
10,000 repetitions and identify the seed. `delta_ce` is LT-MLA minus TALA.

Figure 5 tracks final-recursion training NLL, smoothed with EMA β=0.98 per
logged observation, initialized with the first raw observation. Rows retain
the logged cadence and the source phase labels. `STABLE` includes the initial
warmup, and `COOLDOWN` denotes learning-rate decay. The plot limits the
display range as in the paper and the CSV retains the earlier observations.

## Validate, fit and plot

From the repository root, using the tested Python 3.12 environment:

```bash
python -m pip install 'numpy==2.5.5' 'scipy==1.18.1' 'matplotlib==3.11.2' 'beautifulsoup4==4.15.0'
python reproducibility/v1/scripts/validate_aggregates.py
python analysis/fit_scaling.py --input reproducibility/v1/data/isoflops_results.csv \
  --output-dir outputs/tala-v1-fit
python reproducibility/v1/scripts/plot_results.py \
  --fit-parameters outputs/tala-v1-fit/fit_parameters.json \
  --output-dir outputs/tala-v1-figures
```

The existing fitter runs 48 seeded initializations per architecture with
Huber loss on log-NLL residuals (δ=0.001). The plot uses the registered
allocation hull in log(F), log(D) to mark extrapolation and writes separate
SVGs for Figures 3–6. Omitting `--fit-parameters` uses the rounded Table 10
coefficients. The endpoint refit yields savings of 23.7%, 32.2% and 57.2%
versus LT-MLA, LPT-MLA and vanilla-LT at NLL 2.65 (last extrapolated), at
the precision printed in the paper.

Figure 5 interpolation at 1.9e20 FLOPs gives ΔNLL −0.06949. TALA passes
downward through the reference NLL twice during the stable phase. The two
crossings give 1.98× and 1.92× respectively. Figure 5 marks the later crossing,
at about 0.990e20 FLOPs. The code writes both ratios and its interpolation
procedure to `training-comparison.json`.

The checks cover allocation uniqueness, resource accounting, 23 matched
rankings, Table 1 minima, fixed-depth task means, sharing endpoints and curve
EMA. Full training and the original benchmark jobs were outside the scope of
these checks. See [reproduction recipes](../../docs/paper_reproduction.md) for
the model and data protocols.
