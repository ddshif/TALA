# Reproducibility and validation status

The CPU reference checks cover the following model, data and accounting behaviors:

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

Use the [checkpoint loading guide](model_io.md) for a short CPU run with the released weights. The [v1 results bundle](../reproducibility/v1/) gives the original experimental aggregates and commands to validate, refit and plot them.
