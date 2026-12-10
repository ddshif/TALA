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
