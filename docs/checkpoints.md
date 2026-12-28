# Find, restore and compare a checkpoint

[Start here for local inference, training, resume and paired evaluations](reproduce.md)

Use Python 3.12 from a clean directory containing this checkout. These commands
use the [original registry](../tala/registry.json) and [archive entries](../tala/archive.json)
bundled in the wheel. You can also open the [paper index](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/blob/main/INDEX.md)
or [download the CSV](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints/resolve/main/catalog.csv)
to find a folder by model ID or table number without installing this package.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install '.[release]'
export OMP_NUM_THREADS=2
tala-models tiny
tala-models compare table24 --output outputs/loop-pair
```

The small test runs the actual decoder with initialized weights and two
requests, without any network or tokenizer. The comparison downloads 3.44 GB
on an empty cache. Allow extra disk for temporary files and several GB of
free memory. It loads each model in turn. On an arm64 Mac with two CPU
threads, Python 3.12.14 and PyTorch 2.10.0, a cached comparison including
integrity checks took about 10 s. The non-loop pair took about 8 s.
Download and installation times depend on the machine.

## Choose a pair

| Question | Command or alias | TALA | Control |
| --- | --- | --- | --- |
| What happens under four recursions? | `tala-models compare table24` | [tala](https://huggingface.co/zdh2026/TALA-450M-20B) | [lt-mla](https://huggingface.co/zdh2026/LT-MLA-450M-20B) |
| What happens in a single pass? | `tala-models compare nonloop` | [nonloop](https://huggingface.co/zdh2026/TALA-NonLoop-450M-20B) | [mla-nonloop](https://huggingface.co/zdh2026/MLA-NonLoop-450M-20B) |
| Does the cache work with a 64-token window? | `tala-models check swa` | [swa](https://huggingface.co/zdh2026/TALA-SWA-450M-20B) | Full-history TALA is a separate run |
| Which 100B run is the pretrained model? | `tala-models check tala-1.2b` | [tala-1.2b](https://huggingface.co/zdh2026/TALA-1.2B-100B) | Check the index for the 100B control |

Each model is compared with its own full-prefix FP32 logits on two prompts
`[[42,17,42],[11,47,222]]`. Four greedy steps must agree exactly, the maximum
absolute logit error must be at most 0.0001, and reset must clear the sequence.
The output directory must be new. Read `comparison.json` for sampled reference
logits and both continuations or `comparison.csv` for a compact summary.

| First prompt | First continuation | Logical BF16 B/token | FP32 cache bytes for B=2, capacity 7 |
| --- | --- | ---: | ---: |
| Looped TALA | 17 318 257 649 | 27,904 | 781,312 |
| LT-MLA | 318 257 8435 326 | 27,648 | 774,144 |
| Non-loop TALA | 318 257 649 835 | 10,656 | 298,368 |
| Non-loop MLA | 17 318 257 649 | 10,656 | 298,368 |

These checks catch wrong checkpoints and cache bugs. Use the
[paired GPU protocol](reproduce_efficiency.md#paired-table-24-protocol)
to measure latency. Paper reference fields always refer to arXiv v2.

## On a new machine

The full catalog covers six standalone models and 88 subfolders in the
[experiment archive](https://huggingface.co/zdh2026/TALA-All-94-Checkpoints).
The model files occupy about 149 GB in decimal units. Choose a single model
or family unless you intend to mirror the release. This example needs
about 577 MB of model storage on a new machine.

```bash
export TALA_HOME="$HOME/.cache/tala"
tala-models fetch r02_lt_mla_q096
tala-models fetch r02_lt_mla_q096 --download
tala-models check r02_lt_mla_q096 --offline
tala-complete r02_lt_mla_q096 --ids 42 17 42 --max-new-tokens 4 --offline
```

The first prompt should produce `[17, 42, 17, 42]`. The downloaded model stays
in its own folder under `TALA_HOME`. You can copy that folder to an offline
machine, keeping its model ID and revision directories. To use a different
layout, pass the directory containing the three files to `load_pretrained`.

| Paper v2 | What to select | How to find it |
| --- | --- | --- |
| Tables 2 and 24 | Five full-history looped models | `tala-models list --ref T24` |
| Table 3 | 100B pretrained models | `tala-models list --family loop100b` |
| Tables 3 and 15 | Short UltraChat descendants | `tala-models list --stage sft` |
| Tables 16–18 | 32 single-pass models | `tala-models list --family nonloop10b` |
| Tables 19–21 | Four continuations | `tala-models list --family nonloop20b` |
| Table 6 | Sharing span, including the shared G12/R04 model | `tala-models list --all --ref T6` |
| Figure 6 | Depth or KV compression | `tala-models list --ref F6a` or `--ref F6b` |
| Figure 2 | Two B150 endpoints and 22 intermediate steps | `tala-models list --ref F2` |

G12 resolves to the R04 bundle. Both recipes have their own config paths.
The 12× compression controls also reuse the two four-recursion checkpoints.
The trajectory rows identify optimizer steps. Their evaluation metrics must
be computed independently.

For the full installation from this checkout, code for B150 and the two
single-pass controls 23 and 25 is bundled locally. No downloaded Python
file is imported by the model loader. The older pinned source needs the
adapters named in the public catalog for these models. Check their hashes
and review them before use. B150 exposes full-prefix inference and its
causal gate mask. Training-only EMA values are absent. For rows without
a verified incremental path, `check` compares both greedy continuations with
the exported reference and leaves cache measurements empty. A pass checks
the file and implementation on those prompts. It does not reproduce the
paper's full evaluation.

### Browse more models

```bash
export TALA_HOME="$HOME/.cache/tala"
tala-models list
tala-models list --all --ref T24
tala-models list --all --kv 10656
tala-models list --all --stage sft --json
tala-models fetch tala --download
tala-models fetch loop20b
tala-models fetch loop20b --download
tala-models fetch all
```

`list` selects public bundles. `--all` includes recipes and research leads
without download links. T24 denotes Table 24, F2 denotes Figure 2. Use a
row's `config_path` and `config_digest` to check the original recipe.
A reference may describe a related setup or a derived measurement. The
[paper reproduction guide](paper_reproduction.md) records the data protocols.
Scaling recipes remain in [the manifest](../configs/paper/MANIFEST.csv).
They are excluded from bulk weight downloads.

The two B150 gate studies in Figure 2 use the same physical storage for four
dense KV banks. Their differentiable budget measures estimated bank use.
Keep gate trajectories separate from the cache comparisons above. The B500
diagnostic remains unassigned. Its recipe reports 10,000,269,312 positions,
but 14,776 updates of 96 sequences at 4,096 positions imply 5,810,159,616
positions. The index leaves this field empty pending verification.

`fetch` prints a disk plan unless you pass `--download`. To restore every
**released** entry, run `tala-models fetch all --download` after reviewing
the plan, then `tala-models verify all`. Each cache directory is keyed by
model ID and immutable model revision. Rerun a download after interruption.
The Hub client reuses partial files when available. A damaged file triggers
a fresh download. Use the same cache root on the offline machine.

```bash
tala-models verify table24
tala-models compare table24 --offline
tala-complete tala --ids 42 17 42 --max-new-tokens 4 --offline
```

Raw token IDs avoid first-use tokenizer downloads. For text, the first call
to `tala-complete tala --prompt "The river" --max-new-tokens 4` needs the
GPT-2 tokenizer files. On the tested environment this generated “ is a major source”.
The models are research language models, with no guarantee of factuality or safety.

A native bundle contains `model.safetensors`, `resolved_config.json` and
`release_manifest.json`. Keep all three from the same directory and commit.
Existing flagship repositories retain their IDs. In a grouped repository,
select the exact experiment and update with the `subfolder` from the index.
The Python loader accepts a local bundle directory or an explicit Hub ID,
40-character revision and subfolder. The older [pinned source](model_io.md)
supports local directories. Always verify the public file digests first.

The 20B non-loop continuations branch at step 17,166. Their 10B endpoints
are distinct from that branch point. The two short SFT children start new
step counts. Use the pretrained 100B models for DEV CE and Commonsense9,
and the corresponding SFT children for Table 3 RULER-13.

## Use the decoder with your embeddings

This adapter reuses the same weights, rotary positions, residual updates and
causal document mask as training. Try `recursions=1` for one pass through
the stack or `4` for a recurrent stack.

```python
import torch
from tala.validation import tiny_model
from tala.inference import Inference

model = tiny_model(recursions=4)
ids = torch.tensor([[42, 17, 42], [11, 47, 222]])
segments = torch.zeros_like(ids)
positions = torch.arange(3).expand_as(ids)
x = model.embedding(ids).detach().requires_grad_()     # [2, 3, 128]
h = model.forward_embeddings(x, segments, positions)
logits = torch.nn.functional.linear(model.output_norm(h), model.embedding.weight)
logits[:, -1, :3].sum().backward()
assert x.grad is not None

decoder = Inference(model.eval(), backend="absorbed")
with torch.inference_mode():
    last, cache = decoder.prefill(ids, capacity=7)
    torch.testing.assert_close(last, logits[:, -1], atol=1e-4, rtol=1e-5)
    token = last.argmax(-1, keepdim=True)
    next_logits = decoder.decode(token, cache)
    assert cache.length == 4
    print(cache.inventory(), cache.allocated_bytes)
    cache.reset()
```

Use raw pre-context embeddings for full-stack sharing. At the first visit,
the group's first layer normalizes its input and writes one Base per position.
Layer-private readouts combine that Base with the Stage from the current
visit before one causal softmax. Each physical layer keeps the positional key
from its first visit. Tying projections still leaves distinct Stage histories.
A smaller sharing span lets later groups write from contextual states.
For packed training, change the segment ID and restart positions at each
document boundary. Each cached request represents a single document.
Allocate a fresh cache for another request and never mix decoder owners.
The adapter accepts external embeddings for full forward. Cached generation
uses this model's token IDs and embedding table.

For BF16 TALA with L physical layers, g Base groups and R recursions, the
logical cost in bytes/token is `2 * (g*dB + L*(sum(stage_widths) + dPos))`.
LT-MLA uses `2 * L * R * (dMLA + dPos)`. With L=18, R=4 and dPos=32,
TALA 704/176 is within 256 B/token of LT-MLA 160. For single-pass TALA
864/216 and MLA 264 the budgets match exactly. CLLA assigns one latent
to each adjacent pair and one positional key to each physical layer.
Compare the exact configs before training a new model.

```bash
tala-count-resources configs/paper/fixed_depth/resolved/tala_l18_20b.json
tala-count-resources configs/paper/fixed_depth/resolved/lt_mla_l18_20b.json
tala-count-resources configs/paper/nonloop/10b/resolved/07_clla_2.json
```

For native single-pass controls, the `reference_kv` backend covers GQA,
CLA, CLLA, YOCO and specialized ablations. Some ablations store expanded
K/V for correctness. Inspect physical allocations before benchmarking.
Use `absorbed` for standard and per-layer MLA, and `swa_absorbed` for
sliding-window looped TALA. The [tests](../tests/test_nonloop_cache.py)
include a window wrap and causal local writers.

## Evaluate a release or train a new model

The following CPU smoke test needs the 450M TALA release fetched above.
It creates synthetic documents and scores 126 valid targets. Use separate
new directories for later runs.

```bash
bundle="$TALA_HOME/tala_l18_20b/f974dc4e0d629809b512cd53d8767f08c1dcf75a"
python scripts/make_tiny_packed_data.py --output outputs/fixture --context 64 --sequences 8 --vocab-size 257
tala-evaluate --release "$bundle" --device cpu --backend reference \
  --data-manifest outputs/fixture/dataset.json --split train --aggregate-only \
  --sequence-start 0 --sequence-end 2 --output-dir outputs/score
tala-train --config configs/examples/tiny_tala.json --backend reference --cpu-reference \
  --data-manifest outputs/fixture/dataset.json --max-steps 2 --global-batch-size 2 \
  --micro-batch-size 2 --save-every 1 --log-every 1 --output-dir outputs/tiny
```

To test resume, rerun the last command with a different output directory
and `--resume outputs/tiny/checkpoint-step-00000001.pt`. Only load trusted
training state. Model-only releases omit optimizer, RNG and data cursor.

For an external-task smoke test, install `.[evaluation,release]` and run
the following with access to the authorized evaluation datasets.

```bash
tala-evaluate-tasks --release "$bundle" --device cpu --backend reference \
  --suite commonsense9 --batch-size 1 --shots 0 --limit 2 --aggregate-only \
  --output outputs/tasks.json
```

Use [data preparation](data_preparation.md), [training](pretraining.md)
and [evaluation](evaluation.md) for paper settings. Exact replication
requires identical document selection, packing, valid-target masks and
task versions. The original short SFT preparation uses tiktoken 0.12.0.
Independent text, new task versions and the synthetic test establish
protocol or implementation checks only.
