"""Train the tiny GPT from scratch.

Default run (sized for a free Colab/Kaggle T4 GPU):
    python train.py

That downloads the Tiny Shakespeare corpus (~1.1M characters),
trains a ~10.7M parameter character-level GPT for 5000 steps, and
saves the best checkpoint to checkpoints/tiny_gpt.pt.

Train on your own text instead:
    python train.py --data path/to/your.txt

Resume an interrupted run (free GPUs disconnect!):
    python train.py --resume checkpoints/tiny_gpt.pt --max-iters 10000
"""

import argparse
import math
import os
import time
import urllib.request
from dataclasses import asdict

import torch

from tiny_gpt import GPT, GPTConfig, CharTokenizer

TINY_SHAKESPEARE_URL = (
    "https://raw.githubusercontent.com/karpathy/char-rnn/"
    "master/data/tinyshakespeare/input.txt"
)


def parse_args():
    p = argparse.ArgumentParser(description="Train a tiny GPT from scratch")
    p.add_argument("--data", default="data/input.txt",
                   help="Training text file (downloaded if missing)")
    p.add_argument("--out", default="checkpoints/tiny_gpt.pt",
                   help="Where to save the best checkpoint")
    p.add_argument("--resume", default=None,
                   help="Checkpoint to resume training from")
    p.add_argument("--max-iters", type=int, default=5000)
    p.add_argument("--eval-interval", type=int, default=250)
    p.add_argument("--eval-iters", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--block-size", type=int, default=256)
    p.add_argument("--n-layer", type=int, default=6)
    p.add_argument("--n-head", type=int, default=6)
    p.add_argument("--n-embd", type=int, default=384)
    p.add_argument("--dropout", type=float, default=0.2)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--warmup-iters", type=int, default=100)
    p.add_argument("--weight-decay", type=float, default=0.1)
    p.add_argument("--grad-clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=1337)
    return p.parse_args()


def get_lr(it, args):
    """Linear warmup, then cosine decay to min_lr."""
    if it < args.warmup_iters:
        return args.lr * (it + 1) / (args.warmup_iters + 1)
    if it > args.max_iters:
        return args.min_lr
    ratio = (it - args.warmup_iters) / max(1, args.max_iters - args.warmup_iters)
    coeff = 0.5 * (1.0 + math.cos(math.pi * ratio))
    return args.min_lr + coeff * (args.lr - args.min_lr)


def ensure_data(path):
    if os.path.exists(path):
        return
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    print(f"Downloading Tiny Shakespeare to {path} ...")
    urllib.request.urlretrieve(TINY_SHAKESPEARE_URL, path)


def pick_device():
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    device = pick_device()
    print(f"Device: {device}")

    ensure_data(args.data)
    with open(args.data, encoding="utf-8") as f:
        text = f.read()
    tokenizer = CharTokenizer.from_text(text)
    data = torch.tensor(tokenizer.encode(text), dtype=torch.long)
    print(f"Corpus: {len(text):,} characters, vocab size {tokenizer.vocab_size}")

    # 90% train / 10% validation. Validation loss is our honest score:
    # text the model never trained on.
    split = int(0.9 * len(data))
    train_data, val_data = data[:split], data[split:]
    if len(train_data) <= args.block_size + 1:
        raise ValueError("Training text is too small for this block_size")

    def get_batch(split_name):
        source = train_data if split_name == "train" else val_data
        ix = torch.randint(len(source) - args.block_size, (args.batch_size,))
        x = torch.stack([source[i:i + args.block_size] for i in ix])
        y = torch.stack([source[i + 1:i + 1 + args.block_size] for i in ix])
        return x.to(device), y.to(device)

    start_iter = 0
    best_val_loss = float("inf")
    if args.resume:
        # Only ever load checkpoints you created yourself.
        ckpt = torch.load(args.resume, map_location=device, weights_only=False)
        if ckpt["tokenizer"]["chars"] != tokenizer.chars:
            raise ValueError(
                "Checkpoint vocabulary does not match this training text. "
                "Resume with the same --data file used originally."
            )
        config = GPTConfig(**ckpt["config"])
        model = GPT(config).to(device)
        model.load_state_dict(ckpt["model"])
        optimizer = model.configure_optimizers(args.weight_decay, args.lr)
        optimizer.load_state_dict(ckpt["optimizer"])
        start_iter = ckpt["iter"] + 1
        best_val_loss = ckpt.get("val_loss", float("inf"))
        print(f"Resumed from {args.resume} at iteration {start_iter}")
    else:
        config = GPTConfig(
            vocab_size=tokenizer.vocab_size,
            block_size=args.block_size,
            n_layer=args.n_layer,
            n_head=args.n_head,
            n_embd=args.n_embd,
            dropout=args.dropout,
        )
        model = GPT(config).to(device)
        optimizer = model.configure_optimizers(args.weight_decay, args.lr)

    print(f"Model parameters: {model.num_params() / 1e6:.2f}M")

    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    @torch.no_grad()
    def estimate_loss():
        model.eval()
        losses = {}
        for split_name in ("train", "val"):
            total = 0.0
            for _ in range(args.eval_iters):
                x, y = get_batch(split_name)
                with torch.autocast(device_type=device, enabled=use_amp):
                    _, loss = model(x, y)
                total += loss.item()
            losses[split_name] = total / args.eval_iters
        model.train()
        return losses

    def save_checkpoint(it, val_loss):
        os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
        torch.save({
            "model": model.state_dict(),
            "optimizer": optimizer.state_dict(),
            "config": asdict(config),
            "tokenizer": tokenizer.to_dict(),
            "iter": it,
            "val_loss": val_loss,
        }, args.out)

    model.train()
    start_time = time.time()
    for it in range(start_iter, args.max_iters + 1):
        lr = get_lr(it, args)
        for group in optimizer.param_groups:
            group["lr"] = lr

        if it % args.eval_interval == 0 or it == args.max_iters:
            losses = estimate_loss()
            elapsed = time.time() - start_time
            print(
                f"iter {it:5d} | train loss {losses['train']:.4f} | "
                f"val loss {losses['val']:.4f} | lr {lr:.2e} | {elapsed:.0f}s"
            )
            if losses["val"] < best_val_loss:
                best_val_loss = losses["val"]
                save_checkpoint(it, best_val_loss)
                print(f"  saved best checkpoint to {args.out}")

        if it == args.max_iters:
            break

        x, y = get_batch("train")
        with torch.autocast(device_type=device, enabled=use_amp):
            _, loss = model(x, y)
        optimizer.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        if args.grad_clip > 0:
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
        scaler.step(optimizer)
        scaler.update()

    print(f"Done. Best val loss {best_val_loss:.4f}. "
          f"Checkpoint: {args.out}")
    print("Generate text with: python generate.py --prompt \"ROMEO:\"")


if __name__ == "__main__":
    main()
