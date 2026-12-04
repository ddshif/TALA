"""Generate a short base-model completion from a TALA v1 release."""

import argparse

import torch

from ..release import generate_reference, load_pretrained


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", help="local bundle directory or public HF model ID")
    parser.add_argument("--revision", help="required full commit SHA for a Hub model ID")
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--max-new-tokens", type=int, default=16)
    args = parser.parse_args()

    import tiktoken

    tokenizer = tiktoken.get_encoding("gpt2")
    model = load_pretrained(args.source, revision=args.revision)
    if tokenizer.n_vocab != model.config.vocab_size:
        parser.error("the completion CLI requires the paper's GPT-2 vocabulary")
    ids = tokenizer.encode_ordinary(args.prompt) or [tokenizer.eot_token]
    new_ids = generate_reference(
        model, torch.tensor(ids), max_new_tokens=args.max_new_tokens,
        eos_token_id=tokenizer.eot_token,
    ).tolist()
    if new_ids and new_ids[-1] == tokenizer.eot_token:
        new_ids.pop()
    print(tokenizer.decode(new_ids))


if __name__ == "__main__":
    main()
