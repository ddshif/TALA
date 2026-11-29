# Third-party notices

The runtime depends on PyTorch and NumPy. Optional data preparation uses
PyArrow and tiktoken; optional scaling analysis uses SciPy. Official-task
evaluation is pinned to lm-evaluation-harness 0.4.13. These packages are
referenced as upstream dependencies and are not vendored. Users must comply
with their respective upstream licenses.

The paper evaluation used RULER-derived task definitions. RULER task YAML,
datasets, prompts, and generated samples are not vendored in this candidate.
Obtain them from their upstream project and audit the applicable code and data
licenses before redistribution.

The repository's [Apache License 2.0](LICENSE) applies to the TALA files it
covers. It does not grant rights to separately obtained third-party packages,
datasets, model weights, or evaluation assets.
