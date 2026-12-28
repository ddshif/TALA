# Benchmark cached inference

Install `python -m pip install -e '.[release,inference]'` in an environment
with a CUDA-enabled PyTorch wheel, the matching Triton runtime, and an
NVIDIA GPU. The original efficiency runs used A100-SXM4-80GB, PyTorch
2.9.1+cu130 and Triton 3.5.1. Some FlashAttention paths also use the
optional `flash-attn` package. Check the runner's options with
`tala-benchmark-inference --help`.

The input is a NumPy integer array with one row per request. For a 3,968-token
prompt and 128 decode steps, each row contains 4,096 GPT-2 token IDs in order.
Use independently prepared text and choose a model bundle with a 4,096-token
context. The runner times the supplied continuation under forced decoding,
separately from any one-time graph capture. Use the same row set for all
backends in a comparison.

```bash
tala-benchmark-inference /path/to/tala-bundle --tokens requests.npy \
  --backend bmm_tensor_core --mode graph --steps 128 \
  --output outputs/tala-direct.json
```

Run this once per independent request cohort, with a separate output file for
each cohort. The output includes per-repeat prefill and capture times, cached
decode latency and throughput, storage-deduplicated request cache bytes,
CUDA allocator peaks and sampled device memory. For a device-memory budget,
check the prefill, capture and decode phases. A cache-path mismatch or
unsupported graph configuration terminates the measurement.

For a shape-only smoke test, use synthetic token arrays and label the output
with the input and weight type. Compare trained-model results using the
same precision, checkpoints, device, request cohorts, backend and memory
budget. Use the [checkpoint guide](model_io.md) for a released model and
[pretraining recipes](pretraining.md) for other model definitions.

## Paired Table 24 protocol

The paired runner compares the full-history 20B TALA and LT-MLA releases
with a common decode backend. Inspect a plan on CPU with `tala-table24`.
Only `--execute` starts GPU work. The examples below require one visible,
BF16-capable CUDA GPU and this checkout's release and inference extras.

For a short, deterministic integration check, concatenate authorized local
text. These independent requests exercise the protocol. They do not recover
the exact historical input rows. Keep the input, raw token arrays and local
profiler traces private if your data requires it.

```bash
python -m pip install '.[release,inference]' 'tiktoken==0.12.0'
tala-models fetch table24 --download
mkdir -p outputs
cat README.md docs/architecture.md docs/pretraining.md docs/evaluation.md \
  docs/inference.md docs/paper_reproduction.md docs/checkpoints.md \
  docs/data_preparation.md docs/configuration_reference.md > outputs/requests.txt
tala-table24 --batches 1
tala-table24 --input outputs/requests.txt --output outputs/single --execute
```

For a sweep, use a larger authorized corpus or a 2D integer NPY file
containing GPT-2 token IDs. Supply at least three times the largest batch
in distinct rows of length 4,096. Record corpus ID, revision, split and
preprocessing next to the results. The runner takes disjoint contiguous
cohorts from offset zero, then the first B rows of each cohort for each B.
A UTF-8 file is encoded as one stream without inserted delimiters. Keep
the cohort size fixed when comparing different sweeps.

```bash
tala-table24 --input requests.npy --output outputs/grid \
  --batches 1 8 32 64 128 256 384 512 576 608 624 632 640 648 \
  --backend bmm_tensor_core --timeout 900 --execute
```

Use `--exclusive` only when the device is dedicated. Refine near the
largest passing batch in a separate directory. A larger sweep needs a
correspondingly larger input and time budget. Check GPU utilization
and the plan before starting. A point outside the 70 GiB budget is
excluded after measurement. The budget filter does not reserve memory
or prevent OOM. Each subprocess has its own CUDA context and timeout.
The sweep continues across failed workers, writes partial results and
returns a nonzero exit status when points are excluded.

- Start with the [FP32 CPU check](checkpoints.md). Each GPU worker
  compares eager decode with CUDA Graph replay on a single request from
  its cohort. It checks the cache layout, cursor and reset, four forced
  steps, finite logits, matching argmax and an absolute BF16 gate of
  0.125. This gate is a local protocol choice. It covers the first row
  and a short prefix of the decode steps.
- A 3,968-token eager prefill includes allocation and first logits.
  After warmup, measure 128 forced steps using synchronized wall time,
  excluding prefill and graph capture. Record TTFT, CUDA timeline,
  per-step timings and the requested and effective backend.
- B=1 uses **two separate workers per cohort**. The low-level CLI
  accepts one or two trials only in explicit `--paper-single` mode.
  Larger batches use three repeats per cohort in one worker each.
  Compute medians within cohorts and then across the three medians.
- For each phase, compare the NVML samples (20 ms, plus boundaries)
  with allocator reserved peak plus untracked memory at entry. All three
  phases and all repeats must fit the budget. A short spike between
  samples can still be missed. Inspect the raw phase records.
- `protocol.json` records input and installed Python source digests,
  environment and cohort construction. `trials.json` and `trials.csv`
  include failures and model revisions. `summary.json` records the
  largest passing B and highest median tokens/s **on the tested grid**
  independently. `summary.csv` contains accepted points. Compare
  results only at matched inputs, B, backend, memory policy and hardware.

Paper reference values for A100 80 GB, BF16 and 4K total positions follow.
The two example commands above produce new measurements. Historical runs
may use different kernels or workspaces.

| v2 model | ms/token at B=1 | Single KV GiB | Largest B | Peak tokens/s |
| --- | ---: | ---: | ---: | ---: |
| Vanilla-LT | 27.07 | 1.898 | 35 | 452.72 |
| LT-MLA | 15.06 | 0.105 | 624 | 4,941.23 |
| LT-MLA wide | 18.42 | 0.422 | 152 | 1,075.55 |
| LPT-MLA | 25.88 | 0.475 | 624 | 1,182.67 |
| TALA | 16.53 | 0.106 | 640 | 1,378.64 |

For profiling, use an independent run of the low-level command above
under `nsys profile --trace=cuda,nvtx,osrt -o outputs/profile` with
`--check-graph` and a separate JSON filename. Inspect GPU kernel and
memory-operation summaries with `nsys stats outputs/profile.nsys-rep`.
Profiler overhead affects timing. Label trace-derived numbers separately.
The 32-GPU training column is a separate experiment.
