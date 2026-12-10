"""Generate a short completion from a TALA base model."""

import argparse

import torch

from ..inference import enable_fp32_residual
from ..release import generate_cached, generate_reference, load_pretrained


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="local bundle directory or public HF model ID")
    parser.add_argument("--revision", help="required full commit SHA for a Hub model ID")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    parser.add_argument("--device",default="cpu")
    parser.add_argument("--inference-backend", default="auto",
                        help="auto, reference, flash_expanded, flash_latent, triton_fused, absorbed, "
                             "absorbed_prepacked, token_indexed, token_hybrid, bmm_tensor_core, "
                             "batch_factored_fused_reuse, or swa_absorbed")
    parser.add_argument("--cuda-graph",action="store_true",help="capture a supported cached decode step")
    args = parser.parse_args()

    import tiktoken

    tokenizer = tiktoken.get_encoding("gpt2")
    model = load_pretrained(args.source,revision=args.revision,device=args.device)
    if tokenizer.n_vocab != model.config.vocab_size:
        parser.error("the completion CLI requires the paper's GPT-2 vocabulary")
    ids = tokenizer.encode_ordinary(args.prompt) or [tokenizer.eot_token]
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
    if backend == "reference":
        if args.cuda_graph:
            parser.error("CUDA graphs require an incremental backend")
        output = generate_reference(model,torch.tensor(ids),max_new_tokens=args.max_new_tokens,
                                    eos_token_id=tokenizer.eot_token)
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
                                 eos_token_id=tokenizer.eot_token,backend=backend,
                                 capture=args.cuda_graph)
    new_ids = output.tolist()
    if new_ids and new_ids[-1] == tokenizer.eot_token:
        new_ids.pop()
    print(tokenizer.decode(new_ids))


if __name__ == "__main__":
    main()
