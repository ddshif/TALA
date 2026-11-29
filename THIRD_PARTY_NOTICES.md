# Third-party notices (release-candidate audit)

The runtime depends on PyTorch and NumPy. Optional data preparation uses
PyArrow and tiktoken; optional scaling analysis uses SciPy. Official-task
evaluation is pinned to lm-evaluation-harness 0.4.13. These packages are
referenced as upstream dependencies and are not vendored. Users must comply
with their respective upstream licenses.

The paper evaluation used RULER-derived task definitions. RULER task YAML,
datasets, prompts, and generated samples are not vendored in this candidate.
Obtain them from their upstream project and audit the applicable code and data
licenses before redistribution.

This file does not grant a license for TALA. Public redistribution remains
blocked until the rights holder approves a repository license and the final
dependency-license review.
