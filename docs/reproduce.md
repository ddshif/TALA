# From a paper result to a running checkpoint

[94 public checkpoints](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints) · [Table and figure index](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/blob/main/INDEX.md) · [Exact settings](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/blob/main/SETTINGS.md) · [Paper v2](https://arxiv.org/abs/2611.39694v2)

**[Run TALA in Colab](https://colab.research.google.com/github/ddshif/TALA/blob/main/examples/tala_cpu.ipynb)** · [Read the notebook](https://github.com/ddshif/TALA/blob/main/examples/tala_cpu.ipynb) · [Download the 606 MB model](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/497d4a8708f0bd603d3b213d9176c0b153b1a14c/ablations/recursion-3b/r02_tala_b384_s096/step-00005722)

Use the same model ID for downloading, generation, scoring and training. If you already have a model directory, follow [step 2](#2-download-or-use-existing-files) and skip the download.

| Goal | Minimum resources | Check for |
| --- | --- | --- |
| 1. Identify a model | CPU, no weights | Right table, training stage, parameter count and config digest |
| 2. Restore it | One bundle and its SHA-256 manifest | Pinned revision, strict load and matching greedy tokens |
| 3. Run inference | CPU or CUDA | Actual text or token IDs from your local files |
| 4. Compare models | One model at a time | Same token count and data digest, NLL and PPL |
| 5. Continue training | Fresh optimizer or your own saved state | Changed weights that reload and resume correctly |
| 6. Reproduce a paper measurement | Matching data, software and hardware | Full task counts, measured results and reference differences |

## 1. Choose the right checkpoint

Use a Python 3.12 environment. Commands assume a POSIX shell in a fresh directory.

```bash
git clone https://github.com/ddshif/TALA.git
cd TALA
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e '.[release]'
tala-models tiny
tala-models list --ref T3
tala-models recipes
```

The tiny check uses synthetic weights. The last command SHA-checks the configuration files and counts parameters on the meta device. Expect `"checked": 94`. Of these, 64 are pretraining models, four use continuation recipes, 24 are B150 diagnostic snapshots and two are SFT children whose architecture comes from the parent. The audit checks construction and size, not training quality.

| Paper target | Model IDs or command |
| --- | --- |
| Table 3 DEV and 0/1/5-shot Commonsense9 | `tala_l26_100b`, `lt_mla_l26_100b` |
| Tables 3 and 15 RULER-13 | `sft_tala_l26_100b`, `sft_lt_mla_l26_100b` after 100M UltraChat positions |
| Tables 2 and 24 looped pair | `tala`, `lt-mla` at 20B |
| Tables 16–21 single-pass models | `tala-models list --family nonloop10b` and `tala-models list --family nonloop20b` |
| Figure 2 gate snapshots | `tala-models list --ref F2` |
| Table 6 and Figure 6 ablations | `tala-models list --all --ref T6` and `tala-models list --ref F6a` |

Use `tala-models list --json` for IDs, revisions, aliases and files. All 94 are unique weight digests. The G12 sharing study reuses R04. Scaling weights and unverified B500 diagnostics are excluded.

## 2. Download or use existing files

The example uses the [152M TALA model](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/497d4a8708f0bd603d3b213d9176c0b153b1a14c/ablations/recursion-3b/r02_tala_b384_s096/step-00005722) from Figure 6a. Its 12 layers run twice with Base width 384 and Stage width 96. The [144M LT-MLA control](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/0a914528936f5bbeb00b86fea0787b3ba16cb40e/ablations/recursion-3b/r02_lt_mla_q096/step-00005722) has latent width 96. Both saw about 3B training tokens and use 6 KiB of logical BF16 KV per token. Their downloads are 606 MB and 577 MB respectively. No login is required.

```bash
export TALA_HOME="$HOME/.cache/tala"
ID=r02_tala_b384_s096
tala-models fetch "$ID"
MODEL=$(tala-models path "$ID")
tala-models check "$ID" --source "$MODEL" --offline
```

The first command after setting the ID prints a space estimate. Only `path` downloads files. It prints the verified path to stdout for use in a shell. Look for `"passed": true` and the first greedy IDs `[17, 42, 17, 42]`. The 94-model archive is about 149 GB. You only need the selected folder.

**Already downloaded from Hugging Face?** Set `MODEL=/absolute/path/to/step-...` and `ID` to its matching catalog ID. Use the directory directly containing `model.safetensors`, `release_manifest.json` and `resolved_config.json`, even for a standalone model. Run the last command above. Copy all three together when moving machines. For a Git LFS pointer or digest mismatch, get fresh files with `tala-models path "$ID"`. No downloaded Python files are imported.

### Run the full CPU example

Run the following from the repository root. The script checks the model, scores five held-out next-token targets and replays the second AdamW step from a saved optimizer state.

```bash
python examples/tala_cpu.py --model "$ID" --source "$MODEL" --offline
```

Expect `"passed": true` with equal `uninterrupted_sha256` and `resumed_sha256` values. Compare hashes within one run. Different CPU libraries can change floating-point results. The default example uses about 1.9 GB of temporary space beyond the download. Set `TMPDIR` to a larger volume if necessary. Training outputs are removed automatically. The original files remain available. To keep a model, use the training commands in step 5.

For a matched control, run `python examples/tala_cpu.py --model r02_lt_mla_q096`. Both generate `[17, 42, 17, 42]` on the first prompt. For `[11, 47, 222]`, TALA gives `[11, 47, 11, 47]` and LT-MLA gives `[11, 290, 262, 584]`. Verify the three file hashes even if the IDs match. Use the same `dataset_sha256` and target count when comparing results. Five targets test the pipeline only.

## 3. Run inference

```bash
tala-complete "$MODEL" --offline --ids 42 17 42 --max-new-tokens 4
tala-complete "$MODEL" --prompt "The capital of France is" --max-new-tokens 12
```

Token IDs work completely offline. Text mode uses GPT-2 tokenizer assets that may need network access on first use. The paper models are research language models. Use `--device cuda --inference-backend reference` for portable CUDA generation. See [optimized inference](inference.md) for other backends.

```python
import torch
from tala.release import load_pretrained, generate_reference

model = load_pretrained("r02_tala_b384_s096", offline=True)  # or a local directory
ids = torch.tensor([42, 17, 42])
print(generate_reference(model, ids, max_new_tokens=4).tolist())
```

## 4. Evaluate your own data

```bash
printf '%s\n' 'The river flows through the valley.' > sample.txt
tala-run score "$MODEL" --text sample.txt
tala-run score tala --compare lt-mla --text sample.txt --output pair.json
```

The comparison loads the two 450M-class checkpoints in sequence. Both downloads total about 3.44 GB. Positive `nll_difference` means the first model has higher loss. Check the dataset SHA-256 and target count before comparing separate runs. The example sentence exercises the interface. Use disjoint held-out documents for meaningful results.

| Input | Interpretation |
| --- | --- |
| `--text file.txt` | One UTF-8 document, GPT-2 tokenization |
| `--tokens rows.json --offline` | One integer array or an array of independent token arrays |
| `--ids 42 17 42 --offline` | A single token row without any downloads |
| `--jsonl pairs.jsonl` | Nonempty prompt and completion strings encoded separately. Only completion tokens and final EOS contribute to loss. |

Blocks have at most `--block-size` input tokens (default 128). Each next-token target is counted once. History resets across blocks and documents. For a long prompt that crosses a block boundary, increase the block size within the model context. For the paper's packed loss and mask use [step 6](#6-rerun-a-paper-comparison).

## 5. Continue training

### A small local run

```bash
printf '%s\n' '[[42,17,42,17,42],[11,47,222,20,24]]' > rows.json
tala-run train "$MODEL" --tokens rows.json --offline --steps 2 --scope norms --save-every 1 --output runs/demo
tala-complete runs/demo --ids 42 17 42 --offline --max-new-tokens 4
tala-run train runs/demo-step-1 --resume --tokens rows.json --offline --steps 1 --scope norms --output runs/resumed
tala-run score runs/resumed --tokens rows.json --offline
```

Compare the two final `weight_sha256` values in `runs/demo/run.json` and `runs/resumed/run.json`. With identical deterministic CPU settings they should agree. The example creates three output directories. Allow space for three copies of the model plus training state. Existing outputs are protected. Repeated experiments need fresh output paths.

For full-model training or instruction tuning, use your own data. These are independent examples.

```bash
tala-run train "$MODEL" --text sample.txt --scope all --steps 2 --lr 1e-5 --output runs/full
printf '%s\n' '{"prompt":"The capital of France is","completion":" Paris."}' > pairs.jsonl
tala-run train "$MODEL" --jsonl pairs.jsonl --steps 1 --scope norms --output runs/sft
```

This single-device FP32 trainer cycles through blocks in order with one update per block, gradient clipping at 1 and constant-LR AdamW with no weight decay. `--scope all` is the default. It requires roughly 16 bytes per parameter for weights, gradients and Adam state, plus activations and workspace. `--scope norms` trains only 1-D normalization weights. Use `--device cuda` on a suitable GPU. B150 supports a new next-token objective. Its original diagnostic EMA and budget optimization are absent.

**What persists.** Each output includes the same three inference files plus `run.json` and `training_state.pt`. Keep the optimizer state private. Only resume your own trusted states. `--resume` restores AdamW moments, RNG and the data cursor, checks the model, tokenized data, settings and runtime, and adds the requested number of steps. Without it, training starts a fresh optimizer on the supplied weights. The published model-only weights do not contain the original optimizer, RNG or training data.

### Packed-data training on GPU

Use the original [data preparation](data_preparation.md) and [distributed trainer](pretraining.md) for larger runs. First check the model-only source against the training configuration. Only the explicit training command below launches GPU work.

```bash
BASE=$(tala-models path tala-1.2b)
CONFIG=configs/paper/fixed_depth/resolved/tala_l26_100b.json
tala-train --config "$CONFIG" --init-from "$BASE" --backend reference --dry-run
```

For a new training run, choose a schedule and batch layout appropriate to the target data and devices. The public L26 pretraining config assumes 32 ranks. Launch on each node with your own rendezvous settings and an authorized packed corpus.

```bash
torchrun --nnodes="$NNODES" --node-rank="$NODE_RANK" --nproc-per-node=8 \
  --master-addr="$MASTER_ADDR" --master-port="$MASTER_PORT" scripts/train.py \
  --config "$CONFIG" --init-from "$BASE" --data-manifest "$TRAIN_MANIFEST" --output-dir runs/continued
```

The training schedule starts at zero with `--init-from`. Remove that flag to train from scratch. To resume your own full-state run replace it with `--resume /path/to/checkpoint-step-XXXXXXXX.pt`. The four historical non-loop continuation recipes require their actual pre-decay parent states. Their public endpoints still work as starting points for `tala-run train`.

## 6. Rerun a paper comparison

The following commands **print plans only**. Each plan names the selected pair, revisions, weight hashes and input requirements.

```bash
tala-paper dev100m
tala-paper commonsense9 --shots 5
tala-paper ruler13
tala-paper ruler6 --models tala lt-mla
tala-table24 --batches 1 16
```

For actual measurements, use the corresponding evaluation data described in [Evaluation](evaluation.md). Set `DEV` to the held-out packed manifest and `RULER` to a trusted, audited 4K task YAML directory with matching prompt populations. To use existing files, pass `--sources /path/to/first /path/to/second` in plan order. The runner checks these against the selected revisions before it evaluates either model.

```bash
python -m pip install -e '.[release,data,evaluation]'
tala-paper dev100m --data-manifest "$DEV" --execute --output results/dev
for k in 0 1 5; do
  tala-paper commonsense9 --shots "$k" --execute --output "results/cs-$k"
done
tala-paper ruler13 --include-path "$RULER" --execute --output results/ruler
```

For a small plumbing check add `--limit 1` and use another output directory. The report marks partial runs as smoke tests and leaves paper references blank. For full runs, compare the raw files and `comparison.json` or `comparison.csv`. The runner checks task counts, records the exact command arguments, and reports first minus second. A matching sample count alone cannot establish identical data.

| Table 3 measurement | TALA | LT-MLA | Conditions |
| --- | ---: | ---: | --- |
| DEV NLL ↓ | 2.218 | 2.245 | Base pair, 24,415 packed rows of length 4,096 with the same valid-target mask |
| RULER-13 ↑ | 68.93 | 63.22 | Short-SFT pair, 13 equally weighted tasks at 500 samples each |

These are paper references. Local checks establish restoration, numerical consistency and training continuity. For 70 GiB serving measurements, see the [Table 24 hardware protocol](reproduce_efficiency.md). A full scientific rerun requires matching data, task files, dependencies, seeds, preprocessing and hardware. No training corpus is redistributed here.

### Verify the software without a GPU

```bash
python -m pip install -e '.[release,dev,data]'
OMP_NUM_THREADS=2 HF_HUB_OFFLINE=1 python -m pytest -q
```

The tests include strict model loading, CPU inference, loss masks, resumed versus uninterrupted updates, experiment routing and rejection of mismatched sample counts. The GPU-specific test requires Triton.
