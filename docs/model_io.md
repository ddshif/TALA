# Model-only checkpoint I/O

Install from the GitHub checkout containing this document. The optional
`release` extra enables native loading of model-only bundles and GPT-2
tokenization. The release tests ran on macOS arm64 with Python 3.12.14,
PyTorch 2.10.0, safetensors 0.8.0, huggingface_hub 1.8.0 and tiktoken 0.14.0.

```bash
python -m pip install -e '.[release,dev]'
OMP_NUM_THREADS=2 python -m pytest -q tests/test_release.py
```

If the installation command on a model card cannot connect to GitHub through
Git, install the same pinned v1 source from the HTTPS archive:

```bash
python -m pip install 'tala[release] @ https://codeload.github.com/ddshif/TALA/tar.gz/8ccec13f0fc5fc9d7ef46418dd0a58c7c170d83a'
```

A v1 bundle contains `resolved_config.json`, `model.safetensors` and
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
to download a public bundle anonymously. Each generated token recomputes the
whole prefix. The CPU reference path validates model behavior under short
inputs. The reported persistent cache sizes describe the paper's memory
accounting, and optimized cache decoding and serving benchmarks are outside
this interface's scope.

The [evaluation guide](evaluation.md) explains the dataset and sample
requirements. The release CPU round-trip tests exercise tiny synthetic
versions of the four architectures. See each released model's card for the
validation recorded for its specific weights.
