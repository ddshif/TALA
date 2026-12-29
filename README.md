<h1 align="center">TALA</h1>

<p align="center"><strong>Breaking the KV Cache Bottleneck in&nbsp;Looped&nbsp;Transformers with&nbsp;Shared&nbsp;Token&nbsp;Latents</strong></p>

<p align="center">
  <a href="https://ddshif.github.io/TALA/"><img src="https://ddshif.github.io/TALA/project-website.svg" alt="Project Website ↗" width="196" height="40"></a>
  <a href="https://www.youtube.com/watch?v=V1RcBUc7xEE"><img src="https://ddshif.github.io/TALA/youtube-video.svg" alt="YouTube Video ↗" width="196" height="40"></a>
  <br>
  <a href="https://arxiv.org/abs/2611.39694v2"><img src="https://img.shields.io/badge/arXiv-2611.39694-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv 2611.39694"></a>
  <a href="https://huggingface.co/papers/2611.39694"><img src="https://img.shields.io/badge/Hugging%20Face-Papers-FFD65A?logo=huggingface&amp;logoColor=FFD65A" alt="Hugging Face Papers"></a>
  <a href="https://huggingface.co/zdh2026/TALA-All-94-Checkpoints"><img src="https://img.shields.io/badge/Checkpoints-94-ffb000?logo=huggingface&amp;logoColor=FFD65A" alt="94 public checkpoints"></a>
  <a href="https://github.com/ddshif/TALA/stargazers"><img src="https://img.shields.io/github/stars/ddshif/TALA?style=social" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="https://dev.to/ddshif/what-should-transformers-share-across-layers-j21">Blog</a> ·
  💡&nbsp;<a href="#architecture">Method</a> ·
  🤗&nbsp;<a href="https://huggingface.co/collections/zdh2026/tala-research-models">Models</a> ·
  ⚡&nbsp;<a href="https://ddshif.github.io/TALA/#results">Results</a> ·
  🚀&nbsp;<a href="#quick-start">Quick&nbsp;start</a> ·
  <a href="https://colab.research.google.com/github/ddshif/TALA/blob/main/examples/tala_cpu.ipynb">Colab</a> ·
  🛠️&nbsp;<a href="#python-api">Code</a> ·
  📜&nbsp;<a href="#citation-and-license">Cite</a>
</p>

Looped Transformers share weights across passes. Standard attention still needs a separate KV cache for each pass. With 26 layers and four passes, our 1.2B model would store **104 sets of keys and values per token**.

**Token-Anchored Latent Attention (TALA)** computes a *Base* once from each token’s embedding and shares it across all layers and passes. Each layer combines that Base with a small *Stage* from its current hidden state to form its own keys and values.

The persistent BF16 KV cache shrinks from 677.6 to 55.6 KiB per token (**12.2×**).

<p align="center">
  <a href="#architecture"><img src="docs/media/tala-architecture.png" alt="A token embedding supplies the Base to every layer and loop. Each layer adds a Stage computed from its current hidden state to form keys and values." width="600"></a>
</p>

<p align="center">
  <a href="https://ddshif.github.io/TALA/#write">Compare <em>river bank</em> with <em>local bank</em></a> to see how context changes the Stage.
</p>

<a name="paper-highlights"></a><a name="arxiv-v2"></a><a name="highlights"></a>

## Results

We trained two 1.2B-scale models on **100B tokens** each, with about 55 KiB of KV cache per token. Compared with looped Multi-head Latent Attention (LT-MLA), TALA gained **1.58 points** on five-shot Commonsense9 and **5.71 points** on RULER-13.

<div align="center">

| Metric | [LT-MLA](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/a1fc3295674a04542f78eeef895fa98a6a07efaf/looped/100b/lt_mla_l26_100b/step-00190735) | [TALA](https://huggingface.co/zdh2026/TALA-1.2B-100B) |
| :--- | ---: | ---: |
| Dev NLL ↓ | 2.245 | **2.218** |
| Commonsense9 (5-shot) ↑ | 60.98 | **62.56** |
| RULER-13 (4K) ↑ | 63.22 | **68.93** |

</div>

We measured NLL and Commonsense9 before instruction tuning and RULER-13 after the same short UltraChat fine-tune for both models. Pretraining used 3.08 × 10²¹ FLOPs for TALA and 2.86 × 10²¹ for LT-MLA.

[Table 3](https://arxiv.org/html/2611.39694v2#S4.T3) · [Explore the benchmarks](https://ddshif.github.io/TALA/#results) · [Reproduce the comparison](docs/reproduce.md#6-rerun-a-paper-comparison)

<a name="a-counterintuitive-discovery"></a>

### How much can the layers share?

In a 12-layer model with four passes, we replaced 12 layer-specific Bases with a single shared Base. Validation NLL fell from **2.982 to 2.941** and KV storage dropped by **44%**, with the Base and Stage widths held fixed.

[![Validation NLL and persistent KV storage both fall as more layers share one Base.](docs/media/base-sharing-span.png)](docs/media/paper/figure-03.png)

<a name="non-loop-results"></a>

### Does TALA work without loops?

Yes. We also trained single-pass Transformers at the 450M scale on 10B tokens. At all three cache budgets, TALA improved validation NLL, commonsense accuracy and retrieval over MLA.

<details>
<summary>Single-pass results at three KV budgets</summary>

Each row compares **MLA → TALA** at equal KV capacity. Compression is relative to multi-head attention. Scores are percentages and changes are in percentage points.

| KV compression | Validation NLL ↓ | Commonsense ↑ | RULER-NIAH ↑ |
| ---: | ---: | ---: | ---: |
| 7.89× | 2.699 → 2.654 | 45.21 → 46.87 (+1.66) | 56.94 → 71.70 (+14.76) |
| 15.64× | 2.709 → 2.673 | 44.45 → 46.03 (+1.58) | 60.65 → 71.38 (+10.73) |
| 32.85× | 2.749 → 2.709 | 42.80 → 44.40 (+1.60) | 36.77 → 52.00 (+15.23) |

[Table 4](https://arxiv.org/html/2611.39694v2#S4.T4) reports the mean over six NIAH retrieval tasks. The 1.2B comparison above uses all 13 RULER tasks. Training FLOPs vary by architecture.

</details>

## Quick start

[Open the notebook in Colab](https://colab.research.google.com/github/ddshif/TALA/blob/main/examples/tala_cpu.ipynb) or run the same [Figure 6a model](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/497d4a8708f0bd603d3b213d9176c0b153b1a14c/ablations/recursion-3b/r02_tala_b384_s096/step-00005722) on your CPU. These commands use Python 3.12 from the repository root.

```bash
python -m pip install -e '.[release]'
python examples/tala_cpu.py
```

The [example](examples/tala_cpu.py) downloads a single **606 MB** TALA checkpoint, checks generation, scores a sentence and verifies that restarting from step 1 gives the same weights as two uninterrupted steps. Look for `"resume_matches": true` and `"passed": true`.

<a name="run-a-real-model-on-cpu"></a>

<details>
<summary>Use a local checkpoint or run offline</summary>

The 152M model runs 12 layers twice and was trained on about 3B tokens. No Hugging Face login is required. The example uses about 1.9 GB of temporary disk space and keeps the downloaded model in the cache.

If you already have the three release files, set `MODEL` to their directory and skip the first line.

```bash
MODEL=$(tala-models path r02_tala_b384_s096)
tala-complete "$MODEL" --offline --ids 42 17 42 --max-new-tokens 4
python examples/tala_cpu.py --source "$MODEL" --offline
```

Expect `[17, 42, 17, 42]` from `tala-complete`. To try the [577 MB LT-MLA control](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/0a914528936f5bbeb00b86fea0787b3ba16cb40e/ablations/recursion-3b/r02_lt_mla_q096/step-00005722), run `python examples/tala_cpu.py --model r02_lt_mla_q096`.

[Notebook source](examples/tala_cpu.ipynb) · [Offline loading](docs/checkpoints.md) · [GPU inference](docs/inference.md)

</details>

<a name="run-a-pretrained-model"></a>

<details>
<summary>Generate text, score a document or continue training</summary>

Set `MODEL` to a local bundle or a model ID. Text prompts use the GPT-2 tokenizer, which may download files the first time.

```bash
MODEL=r02_tala_b384_s096
tala-complete "$MODEL" --prompt "A river flows" --max-new-tokens 16
printf '%s\n' 'The river flows through the valley.' > sample.txt
tala-run score "$MODEL" --text sample.txt
tala-run train "$MODEL" --text sample.txt --steps 2 --scope norms --output runs/demo
tala-complete runs/demo --offline --ids 42 17 42 --max-new-tokens 4
```

This short example updates normalization weights with a fresh optimizer. Use a separate evaluation set for comparisons. The [training guide](docs/reproduce.md#5-continue-training) covers full-model updates, prompt–completion pairs and resuming your own saved runs.

To generate text with the [1.2B model](https://huggingface.co/zdh2026/TALA-1.2B-100B/tree/741592cb8b69c2eaf8a0b3fb8dd71d3625a2cf17), run `tala-complete tala-1.2b --prompt "A river flows" --max-new-tokens 16`.

</details>

<a name="94-public-checkpoints--from-3b-to-100b-training-tokens"></a>

## Checkpoints

Find a model by [paper table or figure](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/blob/main/INDEX.md), compare [training and architecture settings](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/blob/main/SETTINGS.md), or browse [all 94 checkpoints](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints). Each model can be downloaded separately.

<details>
<summary>Browse the 94 checkpoints by experiment</summary>

| Experiment | Training | Count |
| :--- | :--- | ---: |
| [TALA](https://huggingface.co/zdh2026/TALA-1.2B-100B) and [LT-MLA](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/main/looped/100b) | 100B tokens | 2 |
| [Instruction-tuned pair for RULER-13](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/main/sft/ultrachat-100m) | 100M additional UltraChat positions | 2 |
| [Looped models and controls](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/blob/main/INDEX.md) | 20B tokens | 10 |
| [Single-pass models](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/main/nonloop) | 10B and 20B tokens | 36 |
| [Ablations](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/main/ablations) | 3B tokens | 20 |
| [KV mixing snapshots](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/main/diagnostics/gates-10b) | Two 10B-token runs | 24 |

The [collection](https://huggingface.co/collections/zdh2026/tala-research-models) links the six standalone repositories and the archive containing the other 88 checkpoints. The [loading guide](docs/model_io.md) includes a pinned source archive.

```bash
tala-models list --ref T3
tala-models compare table24 --output results/pair
tala-run score tala --compare lt-mla --text sample.txt
tala-paper ruler13
```

The comparison commands use the 450M pair. Supply your own text file for the scoring command. The last command prints the RULER-13 evaluation plan.

</details>

<a name="tala-model-variants"></a>

<details>
<summary>Compare the 450M TALA variants</summary>

These three models use a 4,096-token context. CS9 and NIAH6 average nine zero-shot commonsense benchmarks and six 4K retrieval tasks. TALA+SWA keeps full history on the first pass and uses a local window of 64 tokens on later passes.

| Model | Recursions | Attention | Validation NLL ↓ | CS9 ↑ | NIAH6 ↑ |
|---|---:|---|---:|---:|---:|
| [Looped TALA](https://huggingface.co/zdh2026/TALA-450M-20B) | 4 | Full history | 2.511 | 51.31 | 80.74 |
| [Non-loop TALA](https://huggingface.co/zdh2026/TALA-NonLoop-450M-20B) | 1 | Full history | 2.582 | 48.19 | 75.81 |
| [Looped TALA+SWA](https://huggingface.co/zdh2026/TALA-SWA-450M-20B) | 4 | Global history and 64-token local window | 2.505 | 51.91 | 78.01 |

The [paper](https://arxiv.org/abs/2611.39694v1) reports the scores in Tables 2 and 15 and describes the evaluation protocols.

The matching 20B controls are [LT-MLA](https://huggingface.co/zdh2026/LT-MLA-450M-20B)
and [non-loop MLA](https://huggingface.co/zdh2026/MLA-NonLoop-450M-20B).

</details>

## Architecture

In the [1.2B configuration](configs/paper/fixed_depth/resolved/tala_l26_100b.json), each token has one 1,024-dimensional Base and 104 separate 256-dimensional Stages. The [attention layer](tala/models/attention/tala.py) projects both latents into key and value space and adds their contributions at the same token position.

<details>
<summary>How the Base and Stage form keys and values</summary>

For source position $j$, physical layer $\ell$, and recursion $r$, a token-derived Base is shared across the whole network, while a compact Stage depends on the current hidden state (Eq. 13).

```math
b_j=W_B^{DKV}h_j^{(0)},\qquad s_{\ell,j}^{(r)}=W_{\ell,S}^{DKV}h_{\ell,j}^{(r)}.
```

Each physical layer decodes the Base and Stage and adds their content contributions at the same source position (Eq. 14).

```math
\begin{aligned}
k_{\ell,j}^{C,(r)}&=W_{\ell,B}^{UK}b_j+W_{\ell,S}^{UK}s_{\ell,j}^{(r)},\\
v_{\ell,j}^{C,(r)}&=W_{\ell,B}^{UV}b_j+W_{\ell,S}^{UV}s_{\ell,j}^{(r)}.
\end{aligned}
```

The default model shares projection weights across passes and keeps a separate Stage history for each visit. Content and positional scores enter one causal softmax. See the [architecture notes](docs/architecture.md) for the sliding-window variant.

</details>

<a name="what-does-each-method-share"></a>

<details>
<summary>What does each method share?</summary>

| Method | What a layer reads |
| --- | --- |
| [MLA](https://arxiv.org/abs/2405.04434) | A compressed, contextual KV latent local to that layer. |
| [CLA](https://arxiv.org/abs/2405.12981) | Keys and values reused across a group of layers. |
| [CLLA](https://arxiv.org/abs/2410.15252) | A common compressed latent within a group, decoded by each layer. |
| [YOCO](https://arxiv.org/abs/2405.05254) | The cross-decoder attends to a global cache prepared by the self-decoder. |
| [TALA](https://arxiv.org/html/2611.39694v2#S3.SS2) | A token-derived latent shared across all layers and recursions, plus one contextual latent per visit. |

</details>

<a name="persistent-memory-accounting"></a>

<details>
<summary>How to calculate persistent KV storage</summary>

For full-history TALA, let $L$ be the number of physical layers, $G$ the
Base-sharing group span, and $R$ the number of recursions. The Base, Stage,
and positional widths are $B$, $S$, and $d_p$. Each BF16 scalar takes
$\eta=2$ bytes. With context length $T$, persistent KV bytes per token are

```math
\frac{M_{\mathrm{model}}}{T}
= \eta \left(\frac{L}{G} B + L R S + L d_p\right).
```

This expression measures the logical persistent BF16 KV state. TALA+SWA uses the
context-dependent fixed-window accounting implemented in
`tala/accounting/resources.py`.

</details>

### Why does sharing help?

The token *bank* has the same embedding in *river bank* and *local bank*, even though its meaning changes. We asked how much of an attention score we could predict by replacing each key with the average key for that token across many contexts.

[Figure 7](https://arxiv.org/html/2611.39694v2#S4.SS5) suggests the Base learns much of this reusable matching behavior. In single-pass models at fixed cache capacity, shifting capacity from the Stage to the Base reduces the Stage’s token-prototype matching-score variance from 0.352 to 0.162.

<details>
<summary>Learned KV reuse across passes</summary>

We let the model learn how much to read from each pass. With a soft penalty on storage, the fourth pass drew heavily on the first pass while still using intermediate states. This diagnostic kept all four banks in memory.

[![Figure 2. The fourth recursion shifts weight toward the first bank under a soft storage penalty.](docs/media/paper/figure-02.png)](docs/media/paper/figure-02.png)

</details>

## Training and evaluation

Start with the [reproduction guide](docs/reproduce.md) to match a paper result to its model, data and evaluation protocol.

| Task | Resources |
| :--- | :--- |
| Pretrain a model | [Data preparation](docs/data_preparation.md) · [100B recipes](docs/pretraining.md#l26-pretraining-recipes) · [Configurations](configs/paper/) |
| Run inference | [Python API](#python-api) · [Cached decoding](docs/inference.md) · [A100 benchmarks](docs/reproduce_efficiency.md) |
| Evaluate a checkpoint | [Evaluation protocols](docs/evaluation.md) · [Paired comparisons](docs/reproduce.md#6-rerun-a-paper-comparison) · [Reference checks](docs/reproducibility.md) |

<a name="installation"></a><a name="run-a-tiny-training-example"></a>

<details>
<summary>Set up the GPU environment and train a tiny model</summary>

We tested the GPU training path with Python 3.12, PyTorch 2.9.1, CUDA 13.0 and NVIDIA A100 80 GB GPUs. FlexAttention requires PyTorch 2.5 or newer and compiles on the first step.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e '.[release,dev,data,analysis,evaluation]'
python -m pytest -q
```

#### Try a small training run

Inspect the resource counts for a small TALA model.

```bash
tala-count-resources configs/examples/tiny_tala.json
```

Run four CUDA optimizer steps on deterministic packed documents with BF16, FlexAttention, a warmup–stable–decay schedule and checkpointing.

```bash
python scripts/make_tiny_packed_data.py \
  --output data/quickstart --context 64 --sequences 32 --vocab-size 257

torchrun --standalone --nproc-per-node=1 scripts/train.py \
  --config configs/examples/tiny_tala.json \
  --data-manifest data/quickstart/dataset.json \
  --output-dir outputs/quickstart \
  --backend flex --max-steps 4 \
  --global-batch-size 2 --micro-batch-size 2 \
  --save-every 2 --log-every 1
```

The tiny run checks packing, optimizer steps and checkpoint state on a
synthetic fixture.

</details>

<a name="python-api"></a>

<details>
<summary>Python API and source files</summary>

```python
import torch
from tala import TALAConfig, build_model

cfg = TALAConfig(
    vocab_size=257,
    num_layers=2,
    hidden_size=128,
    num_heads=2,
    head_dim=64,
    position_dim=32,
    ffn_hidden_size=512,
    recursions=4,
    context_length=64,
    group_span=2,
    base_width=64,
    stage_widths=(16, 16, 16, 16),
    tied_stage=True,
    backend="flex",              # use "reference" for the readable oracle
)
model = build_model(cfg).cuda()

input_ids = torch.randint(1, cfg.vocab_size, (1, 64), device="cuda")
segment_ids = torch.cat((torch.zeros(32), torch.ones(32))).long()[None].cuda()
position_ids = torch.arange(32).repeat(2)[None].cuda()
labels = torch.roll(input_ids, -1, dims=1)
labels[:, (31, 63)] = -100       # document boundary and last target

with torch.autocast("cuda", dtype=torch.bfloat16):
    loss = model(input_ids, segment_ids, position_ids, labels=labels)
loss.backward()
```

#### Implementation files

- `tala/models/attention/tala.py`: Base + Stage TALA.
- `tala/models/attention/tala_swa.py`: selected global-local TALA+SWA.
- `tala/models/components.py`: reference, SDPA, and compiled FlexAttention.
- `tala/models/loop_transformer.py`: tied physical stack, Update Norm, final-loop objective.
- `tala/models/variants/`: non-loop and cross-layer baselines.

</details>

<a name="formal-configurations"></a>

<details>
<summary>Run a paper configuration</summary>

A dry run parses a paper configuration and constructs the model on the meta device.

```bash
tala-train \
  --config configs/paper/fixed_depth/resolved/tala_l18_20b.json \
  --backend flex --dry-run
```

Launch training with the same configuration and your own data and output paths.

```bash
torchrun --standalone --nproc-per-node=8 scripts/train.py \
  --config configs/paper/fixed_depth/resolved/tala_l18_20b.json \
  --data-manifest /path/to/fineweb_edu_gpt2_packed/dataset.json \
  --output-dir outputs/tala_l18_20b \
  --backend flex
```

For multi-node training, launch the same command with standard `torchrun`
`--nnodes`, `--node-rank`, `--master-addr`, and `--master-port` arguments. The
trainer derives gradient accumulation from `global_batch_size /
(world_size * micro_batch_size)` and fails if it is not integral.

To change model scale or the memory organization, edit the resolved model
fields (`layers`, `loops`, `hidden_size`, `heads`, `base_width`, Stage widths,
`group_size`, and `local_window`). Configuration validation rejects inconsistent
head dimensions, group spans, tied Stage widths, or unsupported combinations.

</details>

<a name="training-semantics"></a>

<details>
<summary>Training and data preparation</summary>

#### Training features

- deterministic sequence-addressable packed documents with position reset
- same-document causal masking and next-token loss masking
- final-recursion next-token prediction and loop Update Normalization
- BF16 autocast with FP32 token cross-entropy
- DDP, `no_sync` gradient accumulation, exact global valid-token normalization
- fused AdamW with norm/bias weight-decay exclusions and gradient clipping
- warmup-stable-decay scheduling
- atomic full-state checkpoints with model, optimizer, RNG, and data cursor
- strict resume and machine-readable metrics

### Data preparation

Tokenize and pack FineWeb-Edu with the GPT-2 tokenizer.

```bash
python scripts/prepare_fineweb_edu.py \
  --input-dir /path/to/fineweb_edu_parquet \
  --output-dir data/fineweb_edu_gpt2_packed \
  --sequences 4882816 --context-length 4096 --shuffle-seed 20261027
```

Set `--sequences` to the number of packed sequences the training recipe consumes. The command uses
GPT-2 tokenization, writes explicit document-start flags, resets position IDs
at document boundaries, masks cross-document targets, and records the final
row permutation. See [`docs/data_preparation.md`](docs/data_preparation.md).
The paper’s runs used a fixed FineWeb-Edu stream. A matching run uses the
same dataset revision, preprocessing and row order.

</details>

<a name="evaluation"></a>

<details>
<summary>Evaluate a training checkpoint</summary>

`scripts/evaluate.py` performs token-weighted packed-document validation with
BF16 forward, FP32 per-token NLL, FP64 aggregation, and optional distributed
execution.

```bash
torchrun --standalone --nproc-per-node=8 scripts/evaluate.py \
  --config configs/paper/fixed_depth/resolved/tala_l18_20b.json \
  --checkpoint outputs/tala_l18_20b/checkpoint-step-00038147.pt \
  --data-manifest /path/to/dataset.json \
  --output-dir outputs/tala_l18_20b/dev
```

The public lm-evaluation-harness adapter runs the paper's zero-shot
Commonsense9 contract and the six RULER/NIAH tasks at a context length of 4,096.

```bash
tala-evaluate-tasks \
  --config configs/paper/fixed_depth/resolved/tala_l18_20b.json \
  --checkpoint outputs/tala_l18_20b/checkpoint-step-00038147.pt \
  --suite commonsense9 --output outputs/tala_l18_20b/commonsense9.json

tala-evaluate-tasks \
  --config configs/paper/fixed_depth/resolved/tala_l18_20b.json \
  --checkpoint outputs/tala_l18_20b/checkpoint-step-00038147.pt \
  --suite ruler6 --include-path /path/to/audited/ruler_task_yaml \
  --output outputs/tala_l18_20b/ruler6.json
```

The interface requires `lm_eval==0.4.13`, zero-shot evaluation, the registered
metrics and documented sample expectations. Exact paper comparisons also
require the corresponding task YAML, prompt and sample revisions. See
[`docs/evaluation.md`](docs/evaluation.md).

</details>

<a name="reproducing-paper-experiments"></a><a name="repository-scope"></a><a name="reproducibility-boundary"></a><a name="reproducibility-checks"></a>

<details>
<summary>Repository structure and reproducibility checks</summary>

`configs/paper/` contains resolved configurations for scaling,
fixed-depth training, recursion-depth and compression studies, sharing-span
experiments, architecture ablations, and non-loop comparisons. The mechanism
analysis programs `analysis/soft_bank.py`,
`analysis/functional_specialization.py`, and `analysis/context_window.py`
accept sufficient statistics from your runs. See
[`docs/paper_reproduction.md`](docs/paper_reproduction.md) for the mapping from
experiment categories to commands and expected artifacts.

#### Repository structure

```text
tala/models/              model and attention implementations
tala/training/            DDP/BF16 runtime, WSD, checkpointing
tala/data/                packed-document stream and tiny fixture support
tala/evaluation/          evaluation interfaces
tala/accounting/          parameter, FLOP, and logical-KV accounting
configs/examples/         runnable small configurations
configs/paper/            resolved paper configurations
examples/                 CPU walkthrough and Colab notebook
scripts/                  portable train/evaluate/data entry points
analysis/                 programs for fitting and analyzing results
docs/                     architecture and reproduction documentation
docs/media/               paper figures and bilingual explainers
tests/                    reference and configuration regression tests
```

The [v1 results bundle](reproducibility/v1/) includes the published scaling tables, evaluation results, fit coefficients and figure scripts.

The release code has been checked against the original TALA implementation
using identical weights and packed inputs, and the optimized backend has been
compared against the reference backend. The short tests check local
training-path equivalence. The [validation guide](docs/reproducibility.md)
describes the test cases and numerical comparisons.

</details>

## Citation and license

Cite the [arXiv preprint](https://arxiv.org/abs/2611.39694v2). See also [`CITATION.cff`](CITATION.cff), [Hugging Face Papers](https://huggingface.co/papers/2611.39694) and [alphaXiv](https://www.alphaxiv.org/abs/2611.39694).

```bibtex
@misc{zheng2026sharedtokenlatents,
  title         = {Breaking the {KV} Cache Bottleneck in Looped Transformers with Shared Token Latents},
  author        = {Dehong Zheng and Tong Zhu and Yunkai Chai and Xiaoyang Chen and
                   Zefeng He and Zhe Xu and Xuyang Hu and Xinyu Zhang and
                   Zongliang Wu and Zhongzhi Zhang and Yun Luo and Yafu Li and Yu Cheng},
  year          = {2026},
  eprint        = {2611.39694},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CL},
  url           = {https://arxiv.org/abs/2611.39694v2}
}
```

The TALA source code, configurations, and documentation in this repository
are licensed under the [Apache License 2.0](LICENSE). External dependencies,
datasets, model weights, and evaluation assets are governed by their respective
terms. See [Third-party notices](THIRD_PARTY_NOTICES.md).
