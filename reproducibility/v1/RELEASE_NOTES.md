# arXiv v1 reproducibility update

- The native model-only loader checks the architecture manifest, file sizes and SHA-256 digests, and uses strict safetensors loading. It supports a CPU greedy completion and the existing task harness.
- The bundle transcribes the published evaluation, resource, sharing-span and scaling tables at their original display precision.
- The plotting script draws the sharing-span results from Table 5 and the scaling frontiers from Table 10.
- The [project page](https://ddshif.github.io/TALA/) hosts the original paper figures, summary tables and links to the paper and code.

See the [data README](README.md) and [model I/O guide](../../docs/model_io.md) for commands and scope.
