# arXiv v1 reproducibility update

- The native model-only loader checks the architecture manifest, file sizes and SHA-256 digests, and uses strict safetensors loading. It supports a CPU greedy completion and the existing task harness.
- The aggregate bundle includes all 92 original IsoFLOPs endpoints, four logged training trajectories, five sharing-span endpoints, the recursion and compression sweeps, and 105 fixed-depth task scores. Non-loop 20B table scores use the arXiv transcription.
- Running the existing scaling fitter on the release endpoints reproduces the three savings at the paper's display precision. The independent Figure 5 first-crossing procedure gives 1.98×, and the original figure reports 1.92×.
- The [project page](https://ddshif.github.io/TALA/) hosts the original paper figures, summary tables and links to the paper and code.

See the [data README](README.md) and [model I/O guide](../../docs/model_io.md) for commands and scope.
