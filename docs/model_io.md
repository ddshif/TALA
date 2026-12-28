# Model-only checkpoint I/O

Install from the GitHub checkout containing this document. The optional
`release` extra enables native loading of model-only bundles and GPT-2
tokenization. The release tests ran on macOS arm64 with Python 3.12.14,
PyTorch 2.10.0, safetensors 0.8.0, huggingface_hub 1.8.0 and tiktoken 0.14.0.

```bash
python -m pip install -e '.[release,dev]'
OMP_NUM_THREADS=2 python -m pytest -q tests/test_release.py
```

For the original loader and inference benchmark, use this pinned source archive.
Install the current checkout for [the registry and offline tools](checkpoints.md).

```bash
python -m pip install 'tala[release] @ https://codeload.github.com/ddshif/TALA/tar.gz/c21d902430ae15808b721544eadce13285ce4851'
```

A native bundle contains `resolved_config.json`, `model.safetensors` and
`release_manifest.json`. The manifest gives file sizes and SHA-256 digests,
model dimensions, unique parameter count and saved floating-point dtype. The
loader rebuilds the model from the resolved config and checks the original
parameter names and shapes through a strict load. The tensor file contains
one copy of the shared embedding, which the model also uses as its output
head. Shared Stage projections remain shared across recursions.

```python
import torch
from tala.release import generate_reference, load_pretrained

model = load_pretrained("/path/to/model-bundle")
new_tokens = generate_reference(model, torch.tensor([42, 17]), max_new_tokens=8)
print(new_tokens.tolist())
```

`tala-complete /path/to/model-bundle --prompt "The river" --max-new-tokens 8`
uses the paper's GPT-2 vocabulary for a short base-language-model completion.
Pass a verified Hub model ID and its 40-character commit SHA as `--revision`
to download a public bundle anonymously. The reference backend recomputes
the prefix for each token. Select `--inference-backend absorbed` for
[cached full-history inference](inference.md) or `swa_absorbed` for the
looped sliding-window bundle. The paper reports persistent cache sizes using
logical BF16 KV accounting at the stated context length.

The [evaluation guide](evaluation.md) explains the dataset and sample
requirements. The release CPU round-trip tests exercise tiny synthetic
versions of the four architectures. See each released model's card for the
validation recorded for its specific weights.
