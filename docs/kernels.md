# Attention backends

The model exposes three backends through the same mathematical interface.

- `flex` is the optimized training path.  It uses PyTorch FlexAttention with a
  compiled document-causal block mask and does not materialize a dense score
  matrix.
- `reference` explicitly forms scores and is intended for readability and
  numerical checks on small inputs.
- `sdpa` is available only for mask patterns that PyTorch SDPA can represent
  without changing the model semantics.

TALA decodes Base and Stage content before the attention call.  TALA+SWA
concatenates the full recursion-one bank and the current-recursion Local64 bank
and invokes one FlexAttention softmax.  Overlapping source positions remain two
independent slots, matching the trained architecture.

FlexAttention requires PyTorch 2.5 or newer.  The validated release environment
uses PyTorch 2.9.1, CUDA 13.0, BF16, and A100 80 GB.  Compilation happens on the
first input shape.  Set `--backend reference` when debugging semantics; do not
use reference-backend throughput as a performance estimate.

The implementation uses PyTorch’s attention backends. Backend selection is recorded
in `resolved_runtime.json` and every metrics row.

