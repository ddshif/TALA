# Installation

The validated RC2 environment is Python 3.12, PyTorch 2.9.1, CUDA 13.0, and
NVIDIA A100 80 GB. PyTorch 2.5 or newer is required for FlexAttention.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[dev]'
python -m pytest -q
```

Install the optional scaling-analysis dependency with `pip install -e
'.[analysis]'`. Select the official PyTorch CUDA wheel appropriate for the
local driver before installing this package. There is no custom extension or
private wheel.

## Troubleshooting

- Use `--backend reference` only for small semantic checks; production training
  requires CUDA and the FlexAttention path.
- Keep Inductor/Triton caches on node-local storage. The torchrun entry point
  automatically isolates caches by host and local rank.
- If memory is limited, lower microbatch size while preserving the global batch
  through gradient accumulation.
- Checkpoint loading is strict. Missing keys indicate a different architecture;
  do not hide them with non-strict loading.
- Always pass explicit dataset and output paths. The repository contains no
  internal data or model location.
