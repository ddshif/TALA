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
names, metrics, and full expected populations are frozen in
`tala/evaluation/tasks.py`. `--limit` exists only for smoke tests and must never
be reported as a formal result.

The adapter uses the same strict left-padded log-likelihood alignment as the
formal evaluator. Its portable generation path performs full-prefix forward
passes; it is correct but makes no optimized incremental-decoding throughput
claim. RULER YAML, datasets, frozen paper sample manifests, and original model
outputs are research assets and are not bundled. Reproducing the paper numbers
requires freezing the same upstream revisions, prompts, sample populations,
greedy decoding, and scoring rules.

The public checkpoint loader is strict: missing or unexpected model keys are an
error.  It does not substitute weights or silently load a different variant.
