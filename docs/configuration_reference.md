# Configuration reference

Resolved paper configs are JSON.  The trainer reads model and training fields
separately, so metadata such as the dataset contract is never passed to a model
constructor.

Important architecture fields are `layers`, `loops`, `hidden_size`, `heads`,
`head_dim`, `ffn_hidden_size`, and `context_length`.  TALA additionally uses
`base_width`, per-recursion Stage widths, `group_size`, and whether Stage codec
parameters are tied.  Global-local variants specify `local_window` and retain
one joint softmax.

Training fields include optimizer betas/epsilon/weight decay, peak and final
learning rates, warmup, stable/decay boundary, total updates, precision, global
batch, and distributed microbatch.  CLI overrides are explicit and are written
to `resolved_runtime.json`.

Use `tala-train --config FILE --dry-run` after any edit.  Validation rejects
inconsistent head geometry, invalid group spans, Stage-width counts that do not
match recursion count, and global batches that cannot be divided across ranks.

