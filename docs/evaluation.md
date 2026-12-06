# Evaluation

The built-in evaluator computes token-weighted validation NLL on packed
documents.  It uses BF16 model forward, FP32 token cross-entropy, FP64 sums, and
distributed reduction.  It emits aggregate JSON and per-document sufficient
statistics.

```bash
torchrun --standalone --nproc-per-node=8 scripts/evaluate.py \
  --config configs/paper/fixed_depth/resolved/tala_l18_20b.json \
  --checkpoint outputs/tala_l18_20b/checkpoint-step-00038147.pt \
  --data-manifest /path/to/dev/dataset.json \
  --output-dir outputs/tala_l18_20b/dev
```

The paper additionally reports zero-shot Commonsense9 tasks (LAMBADA OpenAI,
LAMBADA Standard, HellaSwag, PIQA, WinoGrande, ARC-Easy, ARC-Challenge, SciQ,
and MMLU-continuation) and six RULER needle tasks at context 4096 (S1, S2, S3,
MK1, MV, and MQ). Install the evaluation extra and use the extracted formal
interface:

```bash
python -m pip install -e '.[evaluation]'

tala-evaluate-tasks \
  --config configs/paper/fixed_depth/resolved/tala_l18_20b.json \
  --checkpoint /path/to/checkpoint.pt \
  --suite commonsense9 --batch-size 8 \
  --output outputs/commonsense9.json

tala-evaluate-tasks \
  --config configs/paper/fixed_depth/resolved/tala_l18_20b.json \
  --checkpoint /path/to/checkpoint.pt \
  --suite ruler6 --batch-size 8 \
  --include-path /path/to/audited/ruler_task_yaml \
  --output outputs/ruler6.json
```

The entry point rejects lm-evaluation-harness versions other than 0.4.13 and
uses zero shots, GPT-2 tokenization, greedy generation, fixed random seeds,
10,000 harness bootstrap iterations, and logged per-sample outputs. The task
names, metrics and expected counts are listed in `tala/evaluation/tasks.py`.
The [fixed-depth score table](../reproducibility/v1/paper_tables/looped_20b_scores.csv)
reports task scores for the looped models. Match the task revisions and
sample populations when comparing with those scores.
The paper flags LPT-MLA's two largest-budget scaling comparisons (Table 1)
for separate runs with unverified sample equivalence. Report `--limit` runs
as smoke tests.

Both evaluation entry points also accept `--release /path/to/model-bundle`
in place of `--config` and `--checkpoint`. Install the
[model I/O extra](model_io.md) for this verified safetensors path. The task
runner can use `--device cpu --backend reference` for a local smoke test.
Packed-document validation uses the existing CUDA runner and requires the
prepared data manifest.

The adapter uses the same strict left-padded log-likelihood alignment as the
formal evaluator. Its portable generation path performs full-prefix forward
passes. To reproduce the paper scores, supply the matching RULER task YAML
and data revisions, prompts, sample populations, greedy decoding settings,
and scoring rules.

The public checkpoint loader requires an exact match between model keys and
the resolved architecture.
