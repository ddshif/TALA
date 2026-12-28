"""Generate a short completion from a TALA base model."""

import argparse

import torch

from ..inference import enable_fp32_residual
from ..release import generate_cached, generate_reference, load_pretrained


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="local bundle directory or public HF model ID")
    parser.add_argument("--revision", help="required full commit SHA for a Hub model ID")
    parser.add_argument("--subfolder", default="")
    parser.add_argument("--offline", action="store_true", help="use cached model and --ids only")
    inputs = parser.add_mutually_exclusive_group(required=True)
    inputs.add_argument("--prompt")
    inputs.add_argument("--ids", type=int, nargs="+", help="token IDs, bypassing all tokenizer downloads")
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--inference-backend", default="auto",
                        help="auto, reference, flash_expanded, flash_latent, triton_fused, absorbed, "
                             "absorbed_prepacked, token_indexed, token_hybrid, bmm_tensor_core, "
                             "batch_factored_fused_reuse, or swa_absorbed")
    parser.add_argument("--cuda-graph",action="store_true",help="capture a supported cached decode step")
    args = parser.parse_args()

    tokenizer = None
    ids = args.ids
    if args.prompt is not None:
        if args.offline:
            parser.error("use --ids 42 17 42 for a fully offline completion")
        try:
            import tiktoken
            tokenizer = tiktoken.get_encoding("gpt2")
        except (ImportError, OSError, ValueError):
            parser.error("GPT-2 tokenizer unavailable. Install .[release] with network access or use --ids 42 17 42")
        ids = tokenizer.encode_ordinary(args.prompt) or [tokenizer.eot_token]
    try:
        model = load_pretrained(args.source, revision=args.revision, subfolder=args.subfolder,
                                offline=args.offline, device=args.device)
    except (OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    if tokenizer and tokenizer.n_vocab != model.config.vocab_size:
        parser.error("text completion requires the paper's GPT-2 vocabulary")
    if min(ids) < 0 or max(ids) >= model.config.vocab_size:
        parser.error("token ID outside model vocabulary")
    eos = tokenizer.eot_token if tokenizer else None
    backend = args.inference_backend
    if backend == "auto":
        if args.cuda_graph:
            parser.error("--cuda-graph requires an explicit cached backend")
        architecture = getattr(model.config, "architecture", "")
        mode = getattr(model.config, "mode", "")
        backend = "reference"
        if model.embedding.weight.device.type == "cpu":
            if architecture == "tala_swa":
                backend = "swa_absorbed"
            elif architecture == "tala" or (mode == "gall_mla" and model.config.stage_start_layer == 1):
                backend = "absorbed"
    if getattr(model.config, "architecture", "") == "R4_SOFT_BANK_150M" and backend != "reference":
        parser.error("B150 supports full-prefix reference inference only")
    if backend == "reference":
        if args.cuda_graph:
            parser.error("CUDA graphs require an incremental backend")
        output = generate_reference(model,torch.tensor(ids),max_new_tokens=args.max_new_tokens,
                                    eos_token_id=eos)
    else:
        if model.embedding.weight.is_cuda:
            frequencies = model.rotary.inv_freq.float().clone()
            model.to(dtype=torch.bfloat16)
            model.rotary.inv_freq = frequencies
            architecture=getattr(model.config,"architecture","")
            enable_fp32_residual(model,fp32_logits=architecture in {
                "tala","lt_mla","lpt_mla","vanilla_lt"
            })
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
            torch.backends.cuda.matmul.allow_tf32 = False
        output = generate_cached(model,torch.tensor(ids),max_new_tokens=args.max_new_tokens,
                                 eos_token_id=eos,backend=backend,
                                 capture=args.cuda_graph)
    new_ids = output.tolist()
    if tokenizer is None:
        print(new_ids)
        return
    if new_ids and new_ids[-1] == tokenizer.eot_token:
        new_ids.pop()
    print(tokenizer.decode(new_ids))


if __name__ == "__main__":
    main()
