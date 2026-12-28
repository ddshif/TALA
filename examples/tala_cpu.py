"""Verify one public TALA bundle, score text and replay a CPU training step.

Run from a checkout with the release extra installed, or save this file next
to an environment with the pinned Hugging Face reproduction kit installed.
"""

import argparse
import json
from pathlib import Path
import shutil
import sys
import tempfile

import torch

from tala import hub
from tala.adaptation import score, train
from tala.release import generate_reference, load_pretrained
from tala.validation import check_model

DEFAULT = "r02_tala_b384_s096"
# GPT-2 IDs keep the default run independent of tokenizer downloads.
# Each tuple pairs a document with the index of its first prediction target.
TRAIN = [
    ([464, 7850, 15623, 832, 262, 19272, 13], 1),  # The river flows through the valley.
    ([28974, 3214, 287, 262, 12269, 13], 1),        # Snow fell in the mountains.
]
HELD_OUT = [([32, 8848, 12606, 262, 13546, 13], 1)]  # A boat crossed the lake.


def continue_text(root, prompt):
    import tiktoken

    encoding = tiktoken.get_encoding("gpt2")
    ids = torch.tensor(encoding.encode_ordinary(prompt), dtype=torch.long)
    new_ids = generate_reference(load_pretrained(root, offline=True), ids,
                                 max_new_tokens=12, eos_token_id=encoding.eot_token)
    return encoding.decode(new_ids.tolist())


def run(model_id=DEFAULT, *, source=None, offline=False, prompt=None):
    row = hub.resolve(model_id)
    root = Path(source).expanduser().resolve() if source else hub.fetch(row, offline=offline)
    # Both Figure 6a models can give the same greedy IDs. Verify all three
    # file hashes, architecture and parameter count before any training.
    check = check_model(row, root)
    cpu = check["cpu_fp32"]
    result = dict(model_id=row["id"], revision=row["revision"], torch=check["torch"],
                  parameters=check["parameters"], weight_sha256=check["weight_sha256"],
                  backend=cpu["backend"], greedy_ids=cpu["greedy_ids"],
                  max_abs_error=cpu["max_abs_error"])
    if prompt is not None:
        if offline:
            raise ValueError("Omit --prompt in offline mode to avoid fetching tokenizer assets.")
        result.update(prompt=prompt, continuation=continue_text(root, prompt))
    before = score(root, HELD_OUT, length=32, offline=True)
    options = dict(length=32, offline=True, scope="norms", seed=42, lr=1e-5)
    with tempfile.TemporaryDirectory(prefix="tala-demo-") as tmp:
        work = Path(tmp)
        space = 3 * (root / "model.safetensors").stat().st_size + (32 << 20)
        if shutil.disk_usage(work).free < space:
            raise OSError(f"Need about {space:,} temporary bytes. Set TMPDIR to a larger volume.")
        full = train(root, TRAIN, work / "full", steps=2, save_every=1, **options)
        replay = train(work / "full-step-1", TRAIN, work / "replay",
                       steps=1, resume=True, **options)
        if (full["step"] != 2 or replay["step"] != 2
                or full["weight_sha256"] == check["weight_sha256"]
                or full["weight_sha256"] != replay["weight_sha256"]
                or full["updates"][-1] != replay["updates"][-1]):
            raise RuntimeError("The two CPU training paths did not produce the same updated model.")
        after = score(work / "replay", HELD_OUT, length=32, offline=True)
        if (after["weight_sha256"] != full["weight_sha256"]
                or before["weight_sha256"] != check["weight_sha256"]
                or before["dataset_sha256"] != after["dataset_sha256"]
                or before["targets"] != after["targets"]):
            raise RuntimeError("Model or evaluation data changed unexpectedly during reload.")
    hub.verify(row, root, core_only=True)
    result.update(targets=before["targets"], dataset_sha256=before["dataset_sha256"],
                  nll_before=before["nll"], nll_after=after["nll"],
                  ppl_before=before["ppl"], ppl_after=after["ppl"],
                  scope=options["scope"], step=full["step"],
                  uninterrupted_sha256=full["weight_sha256"],
                  resumed_sha256=replay["weight_sha256"], resume_matches=True, passed=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default=DEFAULT, help=f"catalog ID (default {DEFAULT})")
    parser.add_argument("--source", type=Path, help="use an existing three-file model directory")
    parser.add_argument("--offline", action="store_true", help="allow only local files and token IDs")
    parser.add_argument("--prompt", help="also generate text (may download GPT-2 tokenizer files)")
    args = parser.parse_args()
    if args.prompt is not None and (args.offline or not args.prompt.strip()):
        parser.error("Use a nonempty --prompt without --offline, or omit --prompt.")
    torch.set_num_threads(2)
    print(f"{args.model} | CPU FP32 | verifying, scoring and replaying step 2", file=sys.stderr)
    print(json.dumps(run(args.model, source=args.source, offline=args.offline,
                         prompt=args.prompt), indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
