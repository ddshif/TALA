<h1 align="center">TALA</h1>

<p align="center"><strong>Breaking the KV Cache Bottleneck in Looped Transformers with Shared Token Latents</strong></p>

<p align="center">
  <a href="https://ddshif.github.io/TALA/"><img src="https://ddshif.github.io/TALA/project-website.svg" alt="Project Website ↗" width="196" height="40"></a>
  <a href="https://www.youtube.com/watch?v=V1RcBUc7xEE"><img src="https://ddshif.github.io/TALA/youtube-video.svg" alt="YouTube Video ↗" width="196" height="40"></a>
  <br>
  <a href="https://arxiv.org/abs/2611.39694"><img src="https://img.shields.io/badge/arXiv-2611.39694-B31B1B?logo=arxiv&amp;logoColor=white" alt="arXiv 2611.39694"></a>
  <a href="https://huggingface.co/papers/2611.39694"><img src="https://img.shields.io/badge/Hugging%20Face-Papers-FFD65A?logo=huggingface&amp;logoColor=FFD65A" alt="Hugging Face Papers"></a>
  <a href="https://huggingface.co/zdh2026/TALA-All-94-Checkpoints"><img src="https://img.shields.io/badge/Checkpoints-94-ffb000?logo=huggingface&amp;logoColor=FFD65A" alt="94 public checkpoints"></a>
  <a href="https://github.com/ddshif/TALA/stargazers"><img src="https://img.shields.io/github/stars/ddshif/TALA?style=social" alt="GitHub stars"></a>
</p>

<p align="center">
  <a href="https://dev.to/ddshif/what-should-transformers-share-across-layers-j21">Technical blog</a> ·
  💡 <a href="#architecture">Method</a> ·
  🤗 <a href="https://huggingface.co/zdh2026/TALA-All-94-Checkpoints">94 checkpoints</a> ·
  <a href="https://colab.research.google.com/github/ddshif/TALA/blob/main/examples/tala_cpu.ipynb">Run TALA in Colab</a> ·
  <a href="docs/reproduce.md">Reproduce</a> ·
  🚀 <a href="#quick-start">Quick start</a> ·
  🛠️ <a href="#python-api">Code</a> ·
  ⚡ <a href="https://ddshif.github.io/TALA/#results">Benchmarks</a> ·
  📜 <a href="#citation-and-license">Citation</a>
</p>

## [94 public checkpoints](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints) · from 3B to 100B training tokens

**[Find a paper result](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/blob/main/INDEX.md) · [Compare settings](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/blob/main/SETTINGS.md) · [Run inference, evaluate or continue training](docs/reproduce.md)**

Download the **1.2B TALA and LT-MLA pair trained on 100B tokens**, their UltraChat SFT checkpoints, 10 looped models at 20B, 36 single-pass models, 20 ablations and 24 gate snapshots. The [index](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints) covers six standalone repositories and 88 archive folders. The scaling sweep is excluded. Unverified B500 weights are omitted.

**Token-Anchored Latent Attention (TALA)** combines cross-layer KV sharing with cross-loop KV compression. Each token contributes one **Base** projected from its embedding. Each layer visit adds a small **Stage** from the current hidden state. Layer-specific projections combine the two, so layers can share a latent while producing distinct keys and values.

In our 1.2B looped Transformer, 26 layers run four times. TALA cuts persistent KV storage from 677.6 to 55.6 KiB per token (**12.2×** vs. vanilla looped attention). The same design works in a [conventional Transformer with a single pass](#non-loop-results).

> 🌐 [Explore the method](https://ddshif.github.io/TALA/#write) with *river bank* and *local bank*. Same token, **same Base**, **different Stages**.

### Run a real model on CPU

**[Open in Colab](https://colab.research.google.com/github/ddshif/TALA/blob/main/examples/tala_cpu.ipynb)** · [View the notebook](examples/tala_cpu.ipynb) · [Download just this model](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/497d4a8708f0bd603d3b213d9176c0b153b1a14c/ablations/recursion-3b/r02_tala_b384_s096/step-00005722)

Start with **TALA from Figure 6a**. It has 152M parameters, 12 layers, two loops and about 3B training tokens. The example downloads one **606 MB** checkpoint without a Hugging Face login. From this checkout with Python 3.12, run

```bash
python -m pip install -e '.[release]'
python examples/tala_cpu.py
```

The [script](examples/tala_cpu.py) checks both prompts, scores a held-out sentence and compares two uninterrupted training steps with a restart from step 1. Look for `"resume_matches": true` and `"passed": true`. It removes about 1.9 GB of temporary training files and keeps the original model in the cache.

**Already downloaded it?** Set `MODEL` to the folder with the three release files and skip the first line below. Otherwise that line finds the model in your cache or downloads it once.

```bash
MODEL=$(tala-models path r02_tala_b384_s096)
tala-complete "$MODEL" --offline --ids 42 17 42 --max-new-tokens 4
```

Expect `[17, 42, 17, 42]`. Run the full offline example with `python examples/tala_cpu.py --source "$MODEL" --offline`. For the [577 MB LT-MLA control](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/tree/0a914528936f5bbeb00b86fea0787b3ba16cb40e/ablations/recursion-3b/r02_lt_mla_q096/step-00005722), use `--model r02_lt_mla_q096` with its own files.

| I want to… | Run |
| --- | --- |
| Generate text | `tala-complete "$MODEL" --prompt "A river flows" --max-new-tokens 16` |
| Compare TALA and LT-MLA on my own text | `tala-run score tala --compare lt-mla --text sample.txt` |
| Continue training and save a new model | `tala-run train "$MODEL" --text sample.txt --steps 2 --scope norms --output runs/demo` |
| Plan Table 3 after SFT | `tala-paper ruler13` |
| Check Table 24 on CPU | `tala-models compare table24 --output results/pair` |

[Six steps from download to paper evaluation](docs/reproduce.md) · [Python API](docs/checkpoints.md#use-the-decoder-with-your-embeddings) · [GPU measurements](docs/reproduce_efficiency.md)

<a name="paper-highlights"></a>

## Highlights

[Key findings](https://ddshif.github.io/TALA/#findings) · [Non-loop results](#non-loop-results) · [Architecture comparison](#what-does-each-method-share)

<a name="arxiv-v2"></a>

- **1.2B model trained on 100B tokens.** [Paper v2](https://arxiv.org/abs/2611.39694v2) · [Download the checkpoint](https://huggingface.co/zdh2026/TALA-1.2B-100B/tree/741592cb8b69c2eaf8a0b3fb8dd71d3625a2cf17) · [Run inference](docs/inference.md) · [A100 benchmarks](docs/reproduce_efficiency.md)
- **Sharing across depth.** Full-stack Base sharing lowers validation NLL from 2.982 to 2.941 and reduces KV storage by about 44% compared with layer-private Bases at fixed latent widths in the 12-layer, four-recursion study.
- **Matched cache budgets.** At the 1.2B scale, TALA scores 68.93 vs. 63.22 for looped Multi-head Latent Attention (LT-MLA) on RULER-13 after identical instruction tuning. The 100B-token runs use 3.08 × 10²¹ and 2.86 × 10²¹ training FLOPs, respectively. [Table 3](https://arxiv.org/html/2611.39694v2#S4.T3)
- **Three TALA variants.** Looped TALA runs four recursions with full history. Non-loop TALA shares the Base across a single pass through the layers. Looped TALA+SWA uses the full first-recursion history and a 64-token local window in later recursions.

<details>
<summary>Training and evaluation resources</summary>

[Repository scope](#repository-scope) · [Formal configurations](#formal-configurations) · [L26 pretraining recipes](docs/pretraining.md#l26-pretraining-recipes) · [Evaluation](#evaluation) · [Reproduction](#reproducing-paper-experiments) · [alphaXiv](https://www.alphaxiv.org/abs/2611.39694)

</details>

## A counterintuitive discovery

Our learned cross-recursion KV mixing experiment finds substantial reuse of early memories under simulated storage pressure, while intermediate memories remain useful. This motivates a shared Base plus a compact Stage for each computation. All four diagnostic banks remain physically stored.

<details>
<summary>Figure 2 · Learned cross-recursion KV reuse</summary>

[![Figure 2. The fourth recursion shifts weight toward the first bank under a soft storage penalty.](docs/media/paper/figure-02.png)](docs/media/paper/figure-02.png)

</details>

Expanding the Base-sharing span from one layer to the full 12-layer stack improves NLL and reduces the cache, with the Base and Stage widths held fixed. The strongest tested configuration writes the Base before any contextual attention.

[![Figure 3 — Validation quality and cache storage versus sharing span](docs/media/paper/figure-03.png)](docs/media/paper/figure-03.png)

## Architecture

[![Figure 1 — TALA architecture](docs/media/paper/figure-01.png)](docs/media/paper/figure-01.png)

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

Layer-specific readouts let different layers retrieve distinct features from the same Base. Evolving queries and Stage latents refine retrieval and content at each execution. Projection weights are shared across recursions in the default model, but each execution retains its own Stage history. In the full-history variant, content and positional scores enter one causal softmax. A global–local TALA+SWA variant is also evaluated. See [architecture notes](docs/architecture.md).

### What does each method share?

| Method | What a layer reads |
| --- | --- |
| [MLA](https://arxiv.org/abs/2405.04434) | A compressed, contextual KV latent local to that layer. |
| [CLA](https://arxiv.org/abs/2405.12981) | Keys and values reused across a group of layers. |
| [CLLA](https://arxiv.org/abs/2410.15252) | A common compressed latent within a group, decoded by each layer. |
| [YOCO](https://arxiv.org/abs/2405.05254) | The cross-decoder attends to a global cache prepared by the self-decoder. |
| [TALA](https://arxiv.org/html/2611.39694v2#S3.SS2) | A token-derived latent shared across all layers and recursions, plus one contextual latent per visit. |

<a name="non-loop-results"></a>

### Does TALA work without loops?

Yes. We trained conventional Transformers (about 450M parameters, 10B tokens) with one Base shared across the stack. Each row compares **MLA → TALA** at equal KV capacity. Compression is relative to MHA. Scores are percentages, with changes in percentage points.

| KV compression | Validation NLL ↓ | Commonsense ↑ | RULER-NIAH ↑ |
| ---: | ---: | ---: | ---: |
| 7.89× | 2.699 → 2.654 | 45.21 → 46.87 (+1.66) | 56.94 → 71.70 (+14.76) |
| 15.64× | 2.709 → 2.673 | 44.45 → 46.03 (+1.58) | 60.65 → 71.38 (+10.73) |
| 32.85× | 2.749 → 2.709 | 42.80 → 44.40 (+1.60) | 36.77 → 52.00 (+15.23) |

[Table 4](https://arxiv.org/html/2611.39694v2#S4.T4) reports the mean over six NIAH retrieval tasks. The looped 1.2B evaluation above uses all 13 RULER tasks. Training FLOPs vary by architecture. The [serving benchmarks](https://arxiv.org/html/2611.39694v2#A5.T24) cover looped models.

## TALA model variants

The [TALA 1.2B base checkpoint](https://huggingface.co/zdh2026/TALA-1.2B-100B) was pretrained on 100B tokens and uses a 4,096-token context. Its model card provides the weights and loading instructions.

The three 450M TALA checkpoints listed below also use a 4,096-token context. CS9 and NIAH6 are mean percentages over nine zero-shot language benchmarks and six 4K RULER retrieval tasks, respectively.

| Model | Recursions | Attention | Validation NLL ↓ | CS9 ↑ | NIAH6 ↑ |
|---|---:|---|---:|---:|---:|
| [Looped TALA](https://huggingface.co/zdh2026/TALA-450M-20B) | 4 | Full history | 2.511 | 51.31 | 80.74 |
| [Non-loop TALA](https://huggingface.co/zdh2026/TALA-NonLoop-450M-20B) | 1 | Full history | 2.582 | 48.19 | 75.81 |
| [Looped TALA+SWA](https://huggingface.co/zdh2026/TALA-SWA-450M-20B) | 4 | Global history and 64-token local window | 2.505 | 51.91 | 78.01 |

The [paper](https://arxiv.org/abs/2611.39694v1) reports the scores in Tables 2 and 15 and describes the evaluation protocols.

The matching 20B controls are [LT-MLA](https://huggingface.co/zdh2026/LT-MLA-450M-20B)
and [non-loop MLA](https://huggingface.co/zdh2026/MLA-NonLoop-450M-20B).

## Why does sharing help?

A source token’s identity stays fixed as context changes. [Figure 7](https://arxiv.org/html/2611.39694v2#S4.SS5) measures how well the average key for each token predicts attention scores on held-out documents. Our analysis suggests the Base takes on reusable token-specific matching functions, leaving the Stage less reliant on repeating them. At fixed KV capacity in the non-loop experiments, token-prototype matching-score variance in the Stage falls from 0.352 to 0.162 as capacity moves from the Stage to the Base.

Engram, Per-Layer Embeddings, and Memory Attention also make token-dependent information explicitly accessible. In TALA, the existing token embeddings provide the source for the shared memory.

## Repository scope

The repository contains model, training, and evaluation code, resolved
paper configurations, and the figures and main tables from arXiv v1. The
[v1 results bundle](reproducibility/v1/) includes the published scaling
tables, evaluation results, fit coefficients, and figure scripts.

The [TALA Research Models collection](https://huggingface.co/collections/zdh2026/tala-research-models) hosts the released Apache-2.0 checkpoints. Each model card includes reference CPU generation instructions. The [checkpoint loading guide](docs/model_io.md) also gives a pinned source archive for direct installation.

Paper sweeps share a common training stack and use resolved JSON configurations.

## Installation

The validated environment is Python 3.12, PyTorch 2.9.1, CUDA 13.0, and
NVIDIA A100 80 GB. PyTorch 2.5 or newer is required for FlexAttention.

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e .
python -m pip install -e '.[dev,data,analysis,evaluation]'
python -m pytest -q
```

The reference backend uses standard PyTorch operations. The optimized path
compiles `torch.nn.attention.flex_attention` on the first step.

## Quick start

### Run a pretrained model

```bash
python -m pip install '.[release]'
tala-models list
tala-complete tala --ids 42 17 42 --max-new-tokens 4
```

For the [1.2B base checkpoint](https://huggingface.co/zdh2026/TALA-1.2B-100B/tree/741592cb8b69c2eaf8a0b3fb8dd71d3625a2cf17),
use `tala-complete tala-1.2b --prompt 'A river flows through' --max-new-tokens 4`.
The [checkpoint guide](docs/checkpoints.md) covers fixed revisions, aliases,
offline restoration and evaluation. See [incremental inference](docs/inference.md)
for the sliding-window model, Python API and CUDA backends.

### Run a tiny training example

Inspect a small TALA model:

```bash
tala-count-resources configs/examples/tiny_tala.json
```

Create a deterministic packed-document fixture and run four real CUDA optimizer
steps, including BF16, FlexAttention, WSD, checkpointing, and resume state:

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

## Python API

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

Core implementation locations:

- `tala/models/attention/tala.py`: Base + Stage TALA.
- `tala/models/attention/tala_swa.py`: selected global-local TALA+SWA.
- `tala/models/components.py`: reference, SDPA, and compiled FlexAttention.
- `tala/models/loop_transformer.py`: tied physical stack, Update Norm, final-loop objective.
- `tala/models/variants/`: non-loop and cross-layer baselines.

## Formal configurations

Resolved paper configurations are directly accepted by the trainer. A dry run
parses the full configuration and constructs the model on the meta device:

```bash
tala-train \
  --config configs/paper/fixed_depth/resolved/tala_l18_20b.json \
  --backend flex --dry-run
```

The same file can launch training. Data and output paths are explicit CLI
arguments; the public configuration never hard-codes an internal filesystem:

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

## Training semantics

The production runtime provides:

- deterministic sequence-addressable packed documents with position reset;
- same-document causal masking and next-token loss masking;
- final-recursion next-token prediction and loop Update Normalization;
- BF16 autocast with FP32 token cross-entropy;
- DDP, `no_sync` gradient accumulation, exact global valid-token normalization;
- fused AdamW with norm/bias weight-decay exclusions and gradient clipping;
- warmup-stable-decay scheduling;
- atomic full-state checkpoints with model, optimizer, RNG, and data cursor;
- strict resume and machine-readable metrics.

### Data preparation

The GPT-2/FineWeb-Edu streaming tokenizer and document-aware packer is
available as a public entry point:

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

## Evaluation

`scripts/evaluate.py` performs token-weighted packed-document validation with
BF16 forward, FP32 per-token NLL, FP64 aggregation, and optional distributed
execution:

```bash
torchrun --standalone --nproc-per-node=8 scripts/evaluate.py \
  --config configs/paper/fixed_depth/resolved/tala_l18_20b.json \
  --checkpoint outputs/tala_l18_20b/checkpoint-step-00038147.pt \
  --data-manifest /path/to/dataset.json \
  --output-dir outputs/tala_l18_20b/dev
```

The public lm-evaluation-harness adapter runs the paper's zero-shot
Commonsense9 contract and the six RULER/NIAH tasks at 4096 context:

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

## Persistent-memory accounting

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

## Reproducing paper experiments

`configs/paper/` contains resolved configurations for scaling,
fixed-depth training, recursion-depth and compression studies, sharing-span
experiments, architecture ablations, and non-loop comparisons. The mechanism
analysis programs `analysis/soft_bank.py`,
`analysis/functional_specialization.py`, and `analysis/context_window.py`
accept sufficient statistics from your runs. See
[`docs/paper_reproduction.md`](docs/paper_reproduction.md) for the mapping from
experiment categories to commands and expected artifacts.

## Repository structure

```text
tala/models/              model and attention implementations
tala/training/            DDP/BF16 runtime, WSD, checkpointing
tala/data/                packed-document stream and tiny fixture support
tala/evaluation/          evaluation interfaces
tala/accounting/          parameter, FLOP, and logical-KV accounting
configs/examples/         runnable small configurations
configs/paper/            resolved paper configurations
scripts/                  portable train/evaluate/data entry points
analysis/                 programs for fitting and analyzing results
docs/                     architecture and reproduction documentation
docs/media/               paper figures and bilingual explainers
tests/                    reference and configuration regression tests
```

<a name="reproducibility-boundary"></a>

## Reproducibility checks

The release code has been checked against the original TALA implementation
using identical weights and packed inputs, and the optimized backend has been
compared against the reference backend. The short tests check local
training-path equivalence. The [validation guide](docs/reproducibility.md)
describes the test cases and numerical comparisons.

## Citation and license

Cite the [arXiv preprint](https://arxiv.org/abs/2611.39694v2). GitHub also exposes the citation from [`CITATION.cff`](CITATION.cff).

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
