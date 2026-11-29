# Data preparation

TALA trains on fixed-length packed sequences while preserving document
boundaries.  Every row supplies four arrays of equal length: token IDs,
document/segment IDs, reset position IDs, and a next-token loss mask.  Attention
is causal within a segment and is forbidden across segments.  The target after
the final token of a document is masked.

The runtime reads a `dataset.json` manifest through
`tala.data.packed.ShuffledPackedTokenStream`.  A minimal manifest contains a
`context_length`, a train split, and token/segment/position/loss-mask arrays.
The exact accepted v2 physical-row schema is documented by the dataclasses and
validation errors in `tala/data/packed.py`; malformed sizes or row counts fail
before training.

Create a deterministic fixture for software validation:

```bash
python scripts/make_tiny_packed_data.py \
  --output data/quickstart --context 64 --sequences 32 --vocab-size 257
```

For paper-scale training, install the data extra and run the extracted
FineWeb-Edu/GPT-2 builder on legally obtained Parquet shards:

```bash
python -m pip install -e '.[data]'
python scripts/prepare_fineweb_edu.py \
  --input-dir /path/to/fineweb_edu_parquet \
  --output-dir data/fineweb_edu_gpt2_packed \
  --sequences 100000 --context-length 4096 --shuffle-seed 20261027
```

Each Parquet row must provide `id` and `text` by default; use `--id-column`
and `--text-column` to select equivalent columns. Files are read in
lexicographic order, documents are encoded with `tiktoken:gpt2`, and an EOT is
appended to every document. The builder writes `context_length + 1` tokens per
physical row, explicit document-start flags, a seeded bijective row
permutation, and SHA-256 identities in `dataset.json`. It streams input and
uses memory-mapped output rather than retaining the corpus in RAM.

`--sequences` is the number of packed sequence rows to materialize. For a
training recipe, the required capacity is normally
`updates * global_batch_sequences`; it is not merely the number of optimizer
updates. The paper used a fixed ordered stream; changing filtering,
tokenization, packing, or shuffle order creates a different run. The original
corpus and the paper's frozen permutation are not included.

The data loader maps the global sequence index to a physical row before rank
partitioning.  Consequently DDP world-size changes do not change which global
batch is consumed, provided the global batch and resume cursor are unchanged.

The builder refuses to overwrite an existing output directory. An interrupted
build leaves a `.partial` directory for explicit inspection; it is never
silently treated as READY.
