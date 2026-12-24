"""Generate text from a trained tiny GPT checkpoint.

    python generate.py --prompt "ROMEO:" --max-new-tokens 500
"""

import argparse

import torch

from tiny_gpt import GPT, GPTConfig, CharTokenizer


def main():
    p = argparse.ArgumentParser(description="Generate text from tiny GPT")
    p.add_argument("--checkpoint", default="checkpoints/tiny_gpt.pt")
    p.add_argument("--prompt", default="ROMEO:")
    p.add_argument("--max-new-tokens", type=int, default=500)
    p.add_argument("--temperature", type=float, default=0.8)
    p.add_argument("--top-k", type=int, default=40)
    p.add_argument("--seed", type=int, default=1337)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    # Only ever load checkpoints you created yourself.
    ckpt = torch.load(args.checkpoint, map_location=device, weights_only=False)
    tokenizer = CharTokenizer.from_dict(ckpt["tokenizer"])
    model = GPT(GPTConfig(**ckpt["config"])).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded checkpoint from iteration {ckpt['iter']} "
          f"(val loss {ckpt['val_loss']:.4f})\n")

    prompt = args.prompt or "\n"
    ids = torch.tensor(
        [tokenizer.encode(prompt)], dtype=torch.long, device=device
    )
    out = model.generate(
        ids,
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_k=args.top_k if args.top_k > 0 else None,
    )
    print(tokenizer.decode(out[0].tolist()))


if __name__ == "__main__":
    main()
