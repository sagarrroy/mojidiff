"""Training data: cached latents + random captions. Mostly plain Python (lists, dicts, sets, loops, if/else)."""
import json
import random
from pathlib import Path

import torch

PROCESSED = Path("data/processed")

# Mirroring these would teach the model wrong things (backwards text, arrows pointing the wrong way, flags).
NO_FLIP_WORDS = {"left", "right", "arrow", "flag", "keycap", "letter", "button", "sign", "symbol", "clock",
                 "o’clock", "number", "input", "japanese", "squared", "circled", "zodiac", "musical"}


def can_flip(record: dict) -> bool:
    """True if a mirror image of this emoji is still a correct example of its caption."""
    words = set(record["name"].lower().replace(":", " ").split())
    for kw in record["keywords"]:
        words.update(kw.lower().split())
    return words.isdisjoint(NO_FLIP_WORDS)


def make_caption(record: dict, rng: random.Random) -> str:
    """Build a fresh random caption for one emoji, so the model learns to handle many ways of asking.

    Examples for 😂 (twemoji):  "face with tears of joy, twemoji style"  |  "lol"  |  "laugh, tear, joy emoji"
    """
    name = record["name"]
    keywords = [k for k in record["keywords"] if k.lower() != name.lower()]
    choice = rng.random()
    if choice < 0.4 or not keywords:
        text = name                                                   # official name
    elif choice < 0.7:
        text = ", ".join(rng.sample(keywords, min(len(keywords), rng.randint(1, 3))))  # a few keywords
    else:
        text = name + ", " + rng.choice(keywords)                     # name + one keyword

    if rng.random() < 0.3:
        text += " emoji"
    if rng.random() < 0.75:                                           # usually say the style, sometimes not,
        text += f", {record['style']} style"                          # so "no style" prompts also work
    return text


class LatentDataset:
    """All latents live in one tensor in RAM (about 1 GB), so a 'batch' is just random indexing. No DataLoader needed."""

    def __init__(self, seed: int = 0):
        self.records = json.loads((PROCESSED / "meta.json").read_text(encoding="utf-8"))
        data = torch.load(PROCESSED / "latents.pt")
        self.latents, self.flipped = data["latents"], data["flipped"]
        self.mean, self.std = data["mean"], data["std"]
        self.flip_ok = torch.tensor([can_flip(r) for r in self.records])
        self.rng = random.Random(seed)

    def __len__(self) -> int:
        return len(self.records)

    def batch(self, size: int, p_uncond: float) -> tuple[torch.Tensor, list[str]]:
        """Random batch: normalised latents (randomly mirrored where allowed) and captions."""
        idx = torch.randint(len(self), (size,))
        flip = (torch.rand(size) < 0.5) & self.flip_ok[idx]
        x = torch.where(flip.view(-1, 1, 1, 1), self.flipped[idx], self.latents[idx]).float()
        x = (x - self.mean) / self.std
        captions = []
        for i in idx.tolist():
            if self.rng.random() < p_uncond:
                captions.append("")                       # empty caption -> teaches the unconditional model
            else:
                captions.append(make_caption(self.records[i], self.rng))
        return x, captions
