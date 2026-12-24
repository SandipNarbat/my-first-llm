"""A character-level tokenizer, built from scratch.

Every distinct character in the training text becomes one token.
This is the simplest possible tokenizer: no merges, no vocabulary
file, just a sorted list of characters. Phase 2 replaces this with
a byte-pair encoding (BPE) tokenizer.
"""


class CharTokenizer:
    def __init__(self, chars):
        self.chars = list(chars)
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    @classmethod
    def from_text(cls, text):
        """Build a tokenizer whose vocabulary is every character in text."""
        return cls(sorted(set(text)))

    @property
    def vocab_size(self):
        return len(self.chars)

    def encode(self, text):
        """Turn a string into a list of token ids."""
        unknown = sorted(set(text) - set(self.stoi))
        if unknown:
            raise ValueError(
                f"Characters not in the tokenizer vocabulary: {unknown!r}. "
                "They never appeared in the training text."
            )
        return [self.stoi[ch] for ch in text]

    def decode(self, ids):
        """Turn token ids back into a string."""
        return "".join(self.itos[int(i)] for i in ids)

    def to_dict(self):
        return {"chars": self.chars}

    @classmethod
    def from_dict(cls, data):
        return cls(data["chars"])
