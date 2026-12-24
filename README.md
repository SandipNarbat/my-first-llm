# my-first-llm

Building and training our own custom LLM **from scratch** — tokenizer,
transformer, training loop, and generation, all written by hand.
No pretrained weights, no model APIs for the core project.

## Roadmap

- [x] **Phase 1: Tiny GPT** — character-level GPT (~10.7M parameters)
      trained end to end on a small corpus. Proves the full loop:
      tokenizer -> transformer -> training -> checkpoint -> sampling.
- [ ] **Phase 2: BPE tokenizer + bigger data** — train our own
      byte-pair tokenizer, scale the model and dataset up.
- [ ] **Phase 3: Longer pretraining + chat fine-tuning** — resumable
      checkpoints, evaluation, then teach it to chat.

Honest expectations: training runs on a free cloud GPU (Colab/Kaggle),
so this is a small model, not a ChatGPT-class one. The win is owning
and understanding every part of the pipeline.

## Phase 1: train the tiny GPT

### Option A: Google Colab (free GPU, recommended)

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/SandipNarbat/my-first-llm/blob/main/notebooks/train_tiny_gpt_colab.ipynb)

Open the notebook, set **Runtime -> Change runtime type -> GPU**,
then run all cells. It clones this repo, trains for 5000 steps on
Tiny Shakespeare, generates sample text, and lets you download the
checkpoint before the runtime disconnects.

### Option B: locally

```bash
pip install -r requirements.txt
python train.py
python generate.py --prompt "ROMEO:" --max-new-tokens 500
```

`train.py` downloads the Tiny Shakespeare corpus (~1.1M characters)
to `data/input.txt` on first run and saves the best checkpoint to
`checkpoints/tiny_gpt.pt`. On CPU it works but is slow; shrink it
for a quick smoke run:

```bash
python train.py --max-iters 100 --n-layer 2 --n-head 2 --n-embd 64 --batch-size 16
```

### Train on your own text

```bash
python train.py --data path/to/your.txt
```

Any plain-text file works. The tokenizer vocabulary is built from
whatever characters appear in it.

### Resume after a disconnect

Free GPUs disconnect. Resume from the saved checkpoint:

```bash
python train.py --resume checkpoints/tiny_gpt.pt --max-iters 10000
```

## How it works

- `tiny_gpt/tokenizer.py` — character-level tokenizer from scratch:
  every distinct character is one token.
- `tiny_gpt/model.py` — the GPT itself: token + position embeddings,
  pre-norm transformer blocks with causal multi-head self-attention
  and MLPs, weight-tied output head, temperature/top-k sampling.
  Default config: 6 layers, 6 heads, 384 embedding width, 256-token
  context, about 10.7M parameters.
- `train.py` — 90/10 train/val split, AdamW, warmup + cosine LR
  decay, gradient clipping, mixed precision on GPU, best-checkpoint
  saving by validation loss.
- `generate.py` — load a checkpoint and sample text from a prompt.
- `tests/test_model.py` — smoke tests: `python tests/test_model.py`.

The model learns one task: predict the next character. Early samples
are gibberish; as validation loss falls, the output starts to look
like the training text — real words, then speaker names, line breaks,
and Shakespeare-flavoured dialogue.

## Phase 1 results (24 December 2026)

First training run completed on a free Colab GPU. Best checkpoint:
**iteration 1750, validation loss 1.4723** (random guessing is ~4.17).
The best checkpoint came before the full 5000 steps, a sign the model
starts overfitting this small corpus after that point.

Sample generated from the prompt `ROMEO:`:

```text
ROMEO:
All that I would follow you then you bury to take
On the cause of the business of her back.

Nurse:
Away! what fast? what must be so to that?

JULIET:
I long then weep, I hear, is this vain, and the next gods
between in your presence convey'd up in so her years?
```

Real words, speaker names, dialogue structure, and punctuation are all
learned from scratch, character by character. Meaning is still
nonsense at this scale, which is exactly what Phase 2 (BPE tokenizer,
more data, bigger model) is for.

## Also in this repo

`src/chatbot.js` is a small Node.js chatbot that calls an
OpenAI-compatible API. It was a warm-up exercise; the from-scratch
model above is the actual project.
