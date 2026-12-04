# Reproducing the experiments

All public experiment recipes use the shared trainer and model stack.  The
resolved JSON files under `configs/paper/` contain architecture, optimizer,
schedule, training length, batch, precision, and canonical accounting fields;
they contain no observed metrics or model outputs.

- `scaling/resolved/`: four attention families over the registered compute and
  depth grid.
- `fixed_depth/resolved/`: the 20B-position looped comparison and architectural
  ablations.
- `recursion_depth/` and `kv_compression/`: controlled recursion and memory
  sweeps.
- `sharing_span/`: grouped token-Base writers.
- `nonloop/`: standard baselines, TALA variants, and continuation contracts.
- `discovery/`: diagnostic specifications consumed by analysis code rather
  than trainable model configs.

Validate a recipe without allocating the full model:

```bash
python scripts/train.py --config CONFIG.json --backend flex --dry-run
python scripts/count_resources.py CONFIG.json
```

Then provide an explicit packed-data manifest and output directory to the same
training entry point.  The full paper runs require substantial GPU time and a
matching corpus order; this repository does not claim that they were rerun as
part of release validation.

The [v1 results bundle](../reproducibility/v1/) provides the released aggregate
scaling endpoints, training trajectory observations, compact sweep data and
downstream scores. It includes commands to refit the scaling surface and draw
Figures 3–6. The following analysis entry points accept user-generated inputs
for additional studies:

```bash
python analysis/soft_bank.py \
  --snapshot /path/to/soft_bank_snapshot.json \
  --output outputs/soft_bank.csv

python analysis/functional_specialization.py \
  --scores /path/to/query_centered_scores.npz \
  --output outputs/functional_specialization.json

python analysis/context_window.py \
  --per-document /path/to/window_per_document.csv \
  --output outputs/context_window.json
```

The soft-bank program reports a differentiable union-usage proxy, explicitly
not a physical-cache saving. Functional specialization pools query-centered
SSE/SST and performs paired document bootstrap. Context-window analysis uses
paired per-document NLL sums and valid-target counts against each model's FULL
control. These programs preserve the published statistical definitions while
keeping unpublished/raw research data external.

The four non-loop 20B continuation recipes under
`configs/paper/nonloop/continuations/resolved/` require a complete parent
training state. The runtime checks the registered update and processed-position
cursor, optimizer state, CPU/CUDA RNG state, and global data cursor before
continuing. A weight-only or cooled-final checkpoint is deliberately rejected.
