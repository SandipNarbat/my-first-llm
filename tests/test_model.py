"""Smoke tests for the tiny GPT. Run with either:
    python tests/test_model.py
    pytest tests/
"""

import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import torch

from tiny_gpt import GPT, GPTConfig, CharTokenizer


def tiny_model():
    config = GPTConfig(
        vocab_size=20, block_size=16, n_layer=2,
        n_head=2, n_embd=32, dropout=0.0,
    )
    return GPT(config)


def test_forward_and_loss():
    model = tiny_model()
    idx = torch.randint(0, 20, (2, 16))
    logits, loss = model(idx, idx)
    assert logits.shape == (2, 16, 20)
    assert loss.item() > 0
    loss.backward()
    grads = [p.grad for p in model.parameters() if p.requires_grad]
    assert all(g is not None for g in grads)


def test_generate_length():
    model = tiny_model()
    model.eval()
    idx = torch.zeros((1, 1), dtype=torch.long)
    out = model.generate(idx, max_new_tokens=10, temperature=0.8, top_k=5)
    assert out.shape == (1, 11)
    greedy = model.generate(idx, max_new_tokens=5, temperature=0)
    assert greedy.shape == (1, 6)


def test_tokenizer_roundtrip():
    text = "hello, tiny gpt!\nhello again."
    tokenizer = CharTokenizer.from_text(text)
    assert tokenizer.decode(tokenizer.encode(text)) == text
    restored = CharTokenizer.from_dict(tokenizer.to_dict())
    assert restored.chars == tokenizer.chars


if __name__ == "__main__":
    test_forward_and_loss()
    test_generate_length()
    test_tokenizer_roundtrip()
    print("All smoke tests passed.")
