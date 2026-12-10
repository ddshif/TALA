# Incremental inference

`prefill` writes the prompt history once. `decode` appends one token per
request to that cache and returns logits for the following token. The
`absorbed` backend keeps the Base, Stage, and position history in their
native representations. The full-prefix `generate_reference` API remains
available for checking logits and greedy output.

Install `python -m pip install -e '.[release]'` and pass an extracted TALA
model bundle to the completion command. Full-history TALA uses `absorbed`.
Use `swa_absorbed` for the looped sliding-window checkpoint.

```bash
tala-complete /path/to/bundle --inference-backend absorbed \
  --prompt 'A river flows through' --max-new-tokens 4
```

```python
import torch
from tala.inference import Inference
from tala.release import load_pretrained

model = load_pretrained('/path/to/bundle')
decoder = Inference(model, backend='absorbed')
prompt = torch.tensor([[42, 17, 42]], dtype=torch.long)
logits, cache = decoder.prefill(prompt, capacity=8)
logits = decoder.decode(logits.argmax(dim=-1, keepdim=True), cache)
cache.reset()
```

Rows in a batch are separate requests of the same prompt length. Start a new
prefill for a new request. A cache belongs to the decoder that created it.
The completion command stops on GPT-2 end-of-text or at the requested token
limit. Reserve space for the prompt and continuation within the model's
context length.

## CUDA paths

CUDA supports additional direct and token-factored backends. `bmm_tensor_core`
uses the direct latent path. `grouped_base_singleton_dense_prefill_tc` uses
the token-factored Base path with chunked prefill and a singleton group per
request. CUDA Graph decode uses a fixed batch, capacity and device. Copy
returned logits before the next replay if you need to retain them. For a
timed run, the [benchmark](reproduce_efficiency.md) enforces the requested
cache path and reports the effective backend and physical cache allocation.

Full-model FlexAttention inference separates compiled mask and attention
frames by shape and layout. Compilation errors propagate. The existing
training path keeps its own compiler entry point. From a checkout with an
A100-compatible CUDA/Torch environment, run the two checks below using the
same environment as your inference run.

```bash
python scripts/check_flex_attention.py --buckets --output outputs/flex-shapes.json
python scripts/check_packed_flex.py --output outputs/flex-packed.json
```
