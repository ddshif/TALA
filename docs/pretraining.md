# Pretraining

`scripts/train.py` is the production entry point.  It accepts both small model
configs and the result-free resolved configs under `configs/paper/`.

```bash
torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config configs/paper/fixed_depth/resolved/tala_l18_20b.json \
  --data-manifest /path/to/dataset.json \
  --output-dir outputs/tala_l18_20b --backend flex
```

The runtime implements BF16 autocast, DDP, fused AdamW, gradient clipping,
valid-token-normalized gradient accumulation, final-recursion NTP, Update Norm,
and warmup/stable/linear-decay scheduling.  Global batch size is measured in
packed sequences.  It must be divisible by `world_size * micro_batch_size`;
the quotient is the number of accumulation steps.

Checkpoints are atomic single-file full states containing model weights,
optimizer state, completed update, processed positions, RNG state, and the
global stream cursor.  Resume without resetting the schedule:

```bash
torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config configs/paper/fixed_depth/resolved/tala_l18_20b.json \
  --data-manifest /path/to/dataset.json \
  --output-dir outputs/tala_l18_20b --backend flex \
  --resume outputs/tala_l18_20b/checkpoint-step-00010000.pt
```

The non-loop 20B continuation recipes are stricter: they resolve to 38,147
total updates, 264 original warmup updates, and a cooldown beginning after
update 34,332. They require the registered full-state parent at update 17,166
and 8,999,927,808 processed positions. The runtime rejects missing optimizer,
RNG, or cursor state and rejects any mismatching parent step; it never resets
AdamW or restarts the data stream.

## L26 pretraining recipes

The 100B recipes configure four recursions over 26 layers, a 4,096-token
context, GPT-2 tokenization, and a global batch of 128 sequences. Both
recipes use 190,735 updates, with 500 warmup updates and the final 19,074
updates in linear decay. The original batch layout is 32 ranks with two
sequences per rank and two accumulation steps.

- [TALA L26](../configs/paper/fixed_depth/resolved/tala_l26_100b.json) uses a
  shared Base and a tied Stage codec.
- [LT-MLA L26](../configs/paper/fixed_depth/resolved/lt_mla_l26_100b.json)
  shares the memory projection parameters across recursions.

After installing the package, check both model definitions without allocating
weights or starting training.

```bash
tala-train --backend reference --dry-run \
  --config configs/paper/fixed_depth/resolved/tala_l26_100b.json
tala-train --backend reference --dry-run \
  --config configs/paper/fixed_depth/resolved/lt_mla_l26_100b.json
```

Use the [data preparation guide](data_preparation.md) to construct a packed
FineWeb-Edu stream and supply its `dataset.json` through `--data-manifest`.
Record the input shards, ordering, and filtering when reporting results from
your own stream. The package uses the BF16/DDP runtime described above.

Use `--dry-run` to parse a config and meta-build the model without allocating
weights.  `--max-steps`, `--global-batch-size`, and `--micro-batch-size` are for
software tests; using them changes the experiment contract.

For multi-node jobs, use standard torchrun rendezvous arguments.  Each rank is
assigned a private local Inductor/Triton cache to prevent concurrent compiler
cache corruption.  Do not place that cache on shared network storage.

## Prepare the short UltraChat SFT stream

Use a local snapshot of `HuggingFaceH4/ultrachat_200k` at revision
`8049631c405ae6576f93f445c6b8166f76f5505a`. The snapshot directory must contain
the three `data/train_sft-*.parquet` shards and the `data/test_sft-*.parquet`
shard. Install the data dependencies with the pinned GPT-2 tokenizer version.

```bash
python -m pip install -e '.[data]' 'tiktoken==0.12.0'
python scripts/prepare_ultrachat_sft.py \
  --raw-root /path/to/ultrachat_200k --output-dir outputs/ultrachat-sft
```

The script filters benchmark-related conversations, deduplicates within each
split and orders conversations with a seeded hash. It packs complete
conversations into 4,096-token rows with causal isolation and position resets
at each conversation boundary.
The loss mask selects assistant answer tokens and their terminating EOS. The
full recipe produces 24,416 training rows and 128 held-out rows. Supply
`--train-rows 1 --dev-rows 1` to inspect small prefixes. The manifest records
input hashes, packed-array checksums and whether the job used the full row count.

Use this command for data preparation. Training the short-SFT checkpoint uses
the separate assistant-only objective and warmup/cosine schedule.
