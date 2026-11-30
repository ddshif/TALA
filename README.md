# TALA · Token-Anchored Latent Attention

Official implementation of **Breaking the KV Cache Bottleneck in Looped
Transformers with Shared Token Latents**.

Looped Transformers reuse layer weights across recursions, while standard
attention keeps a separate KV history for each layer execution. TALA stores
one token-derived **Base** shared across the full stack and a compact **Stage**
for each execution. Each layer decodes and adds their contributions to keys
and values at the same token positions before attention.

[English video](#explainer-video) · [中文视频](#中文视频) · [Architecture](#architecture) ·
[Results](#paper-highlights) · [Quick start](#quick-start) ·
[Reproduction](#reproducing-paper-experiments) · [Citation](#citation-and-license)

## Explainer video

[![Watch the TALA explainer. One token-derived Base feeds every loop. Each execution adds its own Stage contribution to form content K/V.](docs/media/tala-explainer-cover.png)](#play-the-video)

### Play the video

https://github.com/user-attachments/assets/b94c817d-034e-4b8f-a067-f845047613c7

[Download full explainer · 2:55 · 1080p MP4](docs/media/tala-explainer.mp4?raw=true) ·
[English subtitles](docs/media/tala-explainer.en.srt?raw=true) ·
[Animated preview](docs/media/tala-explainer-preview.gif)

## 中文视频

**一份 Base，每轮都复用。** 用动画拆解 TALA 如何为循环 Transformer 共享 KV 缓存，并解释各轮的 Stage 如何补充上下文信息。

[![TALA 中文讲解封面。每个 token 共享一份 Base，各轮用自己的 Stage 生成内容 K/V。](docs/media/tala-explainer-cover-zh-cn.png)](#播放中文版)

### 播放中文版

https://github.com/user-attachments/assets/a9dc867c-35c8-46d7-858e-d4c07cd89807

[下载 1080p 完整视频 · 3:22](docs/media/tala-explainer-zh-cn.mp4?raw=true) ·
[简体中文字幕](docs/media/tala-explainer.zh-cn.srt?raw=true)

## Architecture

![Paper Figure 1. A token-derived Base feeds every layer and recursion. A layer execution adds decoded Base and Stage contributions to the keys and values before attention.](docs/media/tala-architecture.png)

*Figure 1. Full-stack Base sharing and the content pathway inside one layer execution.*
[Open full-size diagram](docs/media/tala-architecture.png).

For source position $j$, physical layer $\ell$, and recursion $r$, the Base
comes from the initial token representation. The Stage comes from the hidden
state of that layer execution (Eq. 13).

```math
\begin{aligned}
b_j &= W_B^D h_j^{(0)}, \\
s_{\ell,j}^{(r)} &= W_{\ell,S}^D h_{\ell,j}^{(r)}.
\end{aligned}
```

Each physical layer has its own Base and Stage readouts. Their decoded
contributions are added at each source position to form the content keys and
values (Eq. 14).

```math
\begin{aligned}
k_{\ell,j}^{C,(r)} &= W_{\ell,B}^{K} b_j + W_{\ell,S}^{K} s_{\ell,j}^{(r)}, \\
v_{\ell,j}^{C,(r)} &= W_{\ell,B}^{V} b_j + W_{\ell,S}^{V} s_{\ell,j}^{(r)}.
\end{aligned}
```

The default design ties projection weights across recursions and keeps a
distinct Stage history for each execution. Each reader uses its full causal
history. Content and positional scores enter one document-causal softmax.

The repository includes a readable FP32-score reference backend and a PyTorch
FlexAttention training backend. In the TALA+SWA variant, later recursions jointly
attend to the full first-recursion history and a 64-token current-recursion
window under one softmax. See the [architecture notes](docs/architecture.md).

## Paper highlights

![Paper Figure 2. Causal bank access and mean key-mixture weights before and after adding the soft storage penalty.](docs/media/causal-kv-sharing.png)

*Figure 2. Under a soft storage penalty, the fourth recursion increased its
mean key-mixture weight on the first bank from 0.17 to 0.41. The middle banks
still contributed, and all four banks remained stored.*

![Paper Figure 3. Increasing Base-sharing span from one physical layer to twelve lowers validation NLL and persistent KV storage.](docs/media/base-sharing-span.png)

*Figure 3. Across the sharing-span sweep, full-stack sharing reduced persistent
KV by about 44% and validation NLL from 2.982 to 2.941.*

- **Fixed-depth pretraining.** With about 450M parameters, four recursions,
  and 20B training tokens, TALA used about one twelfth of vanilla-LT's persistent
  KV cache at 4K and 28.4% fewer training FLOPs. Validation NLL improved from
  2.538 to 2.511, and mean RULER-NIAH at 4K rose from 73.81% to 80.74% (Table 2).
- **Compute-optimal scaling.** Across 92 model–data allocations, TALA had the
  lowest observed validation NLL at all four compute budgets. At NLL 2.65,
  the fitted compute savings were 23.7% vs LT-MLA, 32.2% vs LPT-MLA, and an
  extrapolated 57.2% vs vanilla-LT (Figure 4).

## Repository scope

The repository contains model, training, and evaluation code, result-free
paper configurations, and selected paper figures. Checkpoints, original
training logs and curve data, downstream outputs, mechanism-analysis data,
internal reports, unpublished experiments, cluster metadata, and the paper
source remain outside the release. Analysis entry points accept results you
generate locally.

Implemented model families include TALA, TALA+SWA, vanilla looped attention,
LT-MLA, LPT-MLA, LPT-MLA+SWA, the paper's non-loop TALA configurations, and
the registered non-loop attention baselines. Paper sweeps share one model and
training stack; they are controlled by resolved JSON configurations rather than
forked trainers.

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

The reference backend runs without custom CUDA extensions. The optimized path
uses `torch.nn.attention.flex_attention` and `torch.compile`; its first step
includes compilation. There is no private wheel or internal package dependency.

## Quick start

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

The tiny run validates the software path; it is not a reproduction of a paper
result.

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

The mature GPT-2/FineWeb-Edu streaming tokenizer and document-aware packer is
available as a public entry point:

```bash
python scripts/prepare_fineweb_edu.py \
  --input-dir /path/to/fineweb_edu_parquet \
  --output-dir data/fineweb_edu_gpt2_packed \
  --sequences 4882816 --context-length 4096 --shuffle-seed 20261027
```

`--sequences` counts packed sequences, not optimizer updates; size it for the
actual number of sequences consumed by the training recipe. The command uses
GPT-2 tokenization, writes explicit document-start flags, resets position IDs
at document boundaries, masks cross-document targets, and records the final
row permutation. See [`docs/data_preparation.md`](docs/data_preparation.md).
The original paper used a frozen FineWeb-Edu stream; the corpus and its exact
order are not distributed in this candidate.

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
metrics and full task populations. RULER task YAML and original samples are not
bundled; obtain and freeze them from the upstream project. See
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

This is logical persistent state, not peak HBM. Training activations, allocator
reservation, and temporary decoded K/V are excluded. TALA+SWA uses the
context-dependent fixed-window accounting implemented in
`tala/accounting/resources.py`.

## Reproducing paper experiments

`configs/paper/` contains result-free resolved configurations for scaling,
fixed-depth training, recursion-depth and compression studies, sharing-span
experiments, architecture ablations, and non-loop comparisons. The mechanism
analysis programs `analysis/soft_bank.py`,
`analysis/functional_specialization.py`, and `analysis/context_window.py`
accept user-generated sufficient statistics; the original statistics are
intentionally absent. See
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
configs/paper/            result-free resolved paper configurations
scripts/                  portable train/evaluate/data entry points
analysis/                 result-input analysis programs (no original data)
docs/                     architecture and reproduction documentation
docs/media/               paper figures and English explainer
tests/                    reference and configuration regression tests
```

## Reproducibility boundary

The release code has been checked against the original TALA implementation
using identical weights and packed inputs, and the optimized backend has been
compared against the reference backend. Such short tests establish local
training-path equivalence; they do not prove bitwise identity after a complete
20B-position run. Hardware, corpus ordering, and library versions can also
introduce expected numerical variation.

## Citation and license

Use the following citation for the 2026 manuscript.

```bibtex
@misc{zheng2026sharedtokenlatents,
  title  = {Breaking the {KV} Cache Bottleneck in Looped Transformers with Shared Token Latents},
  author = {Dehong Zheng and Tong Zhu and Yunkai Chai and Xiaoyang Chen and
            Zefeng He and Zhe Xu and Xuyang Hu and Xinyu Zhang and
            Zongliang Wu and Zhongzhi Zhang and Yafu Li and Yu Cheng},
  year   = {2026},
  note   = {Manuscript}
}
```

The TALA source code, configurations, and documentation in this repository
are licensed under the [Apache License 2.0](LICENSE). External dependencies,
datasets, model weights, and evaluation assets are governed by their respective
terms. See [Third-party notices](THIRD_PARTY_NOTICES.md).
