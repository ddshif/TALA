# TALA v1 results

This bundle transcribes Tables 1–3, 5–6, 10 and 15–17 of
[arXiv v1](https://arxiv.org/html/2611.39694v1) at their original display
precision. The [table manifest](paper_tables/manifest.json) records their
sources, row counts and SHA-256 checksums. Apache-2.0 covers the scripts.
Contact the authors for data reuse terms.

Table 1 reports 16 selected checkpoints from the paper's 92 IsoFLOPs
allocations. Table 5 reports the Base sharing-span sweep, and Table 10 gives
the scaling fit coefficients. The other tables give model resource totals
and evaluation scores.

KV columns report logical persistent BF16 bytes per token. Table 6 reports
the value per physical layer. EF denotes 10¹⁸ FLOPs, NLL is measured in nats
per valid target, and task scores use percentages. The † mark in Table 1
identifies LPT-MLA downstream comparisons with unverified sample
equivalence at the two largest budgets.

## Validate and plot

From the repository root, using the tested Python 3.12 environment:

```bash
python -m pip install 'numpy==2.5.5' 'scipy==1.18.1' 'matplotlib==3.11.2' 'beautifulsoup4==4.15.0'
python reproducibility/v1/scripts/validate_aggregates.py
python reproducibility/v1/scripts/plot_results.py --output-dir outputs/tala-v1-figures
```

The plot script redraws the sharing-span results (Figure 3) from Table 5 and
the fitted scaling frontiers (Figure 4) from Table 10. The scaling plot
marks extrapolation using the registered allocation hull. The paper also
contains the [training trajectories](https://arxiv.org/html/2611.39694v1#S4.F5)
and [recursion and compression sweeps](https://arxiv.org/html/2611.39694v1#S4.F6).

Pass `--aggregate-dir /path/to/aggregates` to the plot script to draw
Figures 5 and 6 from a local set of the trajectory and sweep CSVs. The same
option lets the validator check a local aggregate bundle and its manifest.
Use `--endpoints /path/to/endpoints.csv` to check the registered v1 endpoints.
The [scaling fitter](../../analysis/fit_scaling.py) also accepts an endpoint
CSV via `--input`. See the [reproduction recipes](../../docs/paper_reproduction.md)
for the training and evaluation protocols.
