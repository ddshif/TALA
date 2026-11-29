# Reproducibility and validation status

RC1 uses separate gates for provenance, packaging, structural/resource accounting, numerical semantics, optimizer/data behavior, short training, formal checkpoint evaluation, kernels/performance, paper regeneration, and external usability.

The internal validation environment currently has passing CPU-reference evidence for:

- exact state-dict, logits, loss, gradients, and one AdamW step for a tiny TALA historical oracle versus the release path in CPU FP32;
- exact selected-paper TALA+SWA formal-width attention outputs and gradients for two layers and all four recursions in CPU FP32;
- exact overlapping global/local joint-softmax behavior at the Local64 boundary with packed documents;
- exact CPU-FP32 state-dict, parameter, logits, loss, and gradient parity for the distinct execution branches used by all 32 formal non-loop configurations;
- result-independent parsing and meta-device construction of all 32 formal non-loop resolved configurations, including exact internal parameter-ledger agreement;
- result-independent parsing and meta-device construction of all 122 looped
  resolved configurations, including the registered untied LT-MLA and
  tied/untied, uniform/non-uniform TALA branches;
- finite CPU forward/backward checks for the newly exposed untied LT-MLA and
  non-uniform untied TALA paths;
- exact uninterrupted versus save/resume execution for the synthetic public CLI;
- exact parameter and logical-KV anchors for paper TALA and TALA+SWA;
- exact `F_per_position * processed_positions` consistency for the 92 exported scaling configs.

The raw comparison tensors, historical paths, ledgers, logs, and receipts are intentionally retained only in the access-controlled research repository. They are not distributed with this source candidate. These checks do not validate BF16 kernels, distributed reductions, historical optimizer parameter groups, the FineWeb-Edu stream, formal checkpoints, downstream tasks, every paper execution family, or long-run convergence. Historical metrics in the internal audit are evidence about the original experiments; they are not evidence that the release code reproduced them.

Any final release report must retain `PASS`, `FAIL`, `BLOCKED`, `NOT_RUN`, and `HISTORICAL_ONLY` distinctions. Missing tests cannot be promoted to passing status.
