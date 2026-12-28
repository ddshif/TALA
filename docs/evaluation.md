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

The entry point requires lm-evaluation-harness 0.4.13 and defaults to zero
shots, GPT-2 tokenization, greedy generation, fixed random seeds,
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
Packed-document validation supports the CPU reference and CUDA paths with a prepared data manifest. See the [two-model runner](reproduce.md#6-rerun-a-paper-comparison).

The adapter uses the same strict left-padded log-likelihood alignment as the
formal evaluator. Its portable generation path performs full-prefix forward
passes. To reproduce the paper scores, supply the matching RULER task YAML
and data revisions, prompts, sample populations, greedy decoding settings,
and scoring rules.

The public checkpoint loader requires an exact match between model keys and
the resolved architecture.

## L26 evaluation

For token-weighted validation NLL, prepare a held-out packed split and pass
its manifest. A 100M-position evaluation uses 24,415 physical rows at context
4,096. Supply the exact held-out population to compare against an existing
run. Keep validation documents disjoint from the training stream.

```bash
python scripts/prepare_fineweb_edu.py --input-dir /path/to/held-out-parquet \
  --output-dir /path/to/dev --sequences 24415 --context-length 4096 --split dev
tala-evaluate --release /path/to/model-bundle --data-manifest /path/to/dev/dataset.json \
  --split dev --sequence-start 0 --sequence-end 24415 --aggregate-only \
  --output-dir outputs/dev100m
```

Use `--device cpu --backend reference` with a few rows for a local smoke
test. Aggregate mode supports contiguous and physical-window rows and sums
masked token NLL in FP64.

The Commonsense9 task runner accepts `--shots 0`, `--shots 1` and `--shots 5`.
The one- and five-shot settings use seed 42. LAMBADA OpenAI uses cross-variant
demonstrations from LAMBADA Standard validation, in original validation order
after Unicode-normalized de-duplication and exclusion of OpenAI test overlap.
Results record that protocol separately from the upstream zero-shot task.

```bash
tala-evaluate-tasks --release /path/to/model-bundle --suite commonsense9 \
  --shots 1 --aggregate-only --output outputs/commonsense9-1shot.json
```

### RULER-13 with local task definitions

Use the short-SFT checkpoint and a local, audited YAML directory for all
13 tasks. The YAMLs should refer to the matched 4K prompt populations and
use the scoring functions from `lm_eval==0.4.13`. The QA tasks use the
partial-match scorer. Retain the variable-tracking and common-word extraction
demonstrations. Use the same prompt populations for each model being compared.

```bash
tala-evaluate-tasks --config /path/to/model-config.json \
  --checkpoint /path/to/trusted-short-sft.pt \
  --suite ruler13 --include-path /path/to/audited-task-yamls \
  --aggregate-only --output outputs/ruler13.json
```

The runner checks the task-specific generation limits and requires 500
effective examples per task for the equally weighted suite average. With
`--limit 1`, the output is labeled as a smoke test and includes per-task scores.
