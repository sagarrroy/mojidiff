"""Run the report's test cases and write the results table (figures/test_results.md and .csv).

Each test case is a small dict: what we give the program, what we expect, and a function that
returns what actually happens. Run:  uv run run_test_cases.py
"""
import csv
import random
from pathlib import Path

import torch

from config import Config
from dataset import can_flip, make_caption
from flow import add_noise, sample
from prepare_data import has_skin_tone, key_of_emoji, make_key
from sample import build_prompt, validate
from train import lr_at

JOY = {"name": "face with tears of joy", "keywords": ["laugh", "lol", "tear"], "style": "twemoji"}


class PerfectModel(torch.nn.Module):
    """A fake model that always knows the clean image is all zeros, to test the sampler on its own."""
    def forward(self, x, t, text):
        return x / t.view(-1, 1, 1, 1).clamp(min=1e-3)


def caption_check() -> str:
    rng = random.Random(0)
    captions = {make_caption(JOY, rng) for _ in range(200)}
    allowed = set("face with tears of joy laugh lol tear emoji twemoji style".split())
    invented = [c for c in captions if not set(c.replace(",", " ").split()) <= allowed]
    return f"{len(captions)} different captions, {len(invented)} with invented words"


def noise_check() -> str:
    x0, noise = torch.randn(2, 4, 8, 8), torch.randn(2, 4, 8, 8)
    clean = torch.allclose(add_noise(x0, noise, torch.zeros(2)), x0)
    static = torch.allclose(add_noise(x0, noise, torch.ones(2)), noise)
    return f"t=0 gives clean: {clean}, t=1 gives noise: {static}"


def sampler_check() -> str:
    model, text = PerfectModel(), torch.zeros(1, 3, 8)
    runs = [sample(model, text, text, (1, 4, 8, 8), steps=20, guidance=1.0,
                   generator=torch.Generator().manual_seed(7)) for _ in range(2)]
    return f"identical: {torch.equal(runs[0], runs[1])}, distance to target: {runs[0].abs().max().item():.0e}"


def lr_check() -> str:
    cfg = Config()
    return f"{lr_at(0, cfg):.1e} -> {lr_at(cfg.warmup_steps, cfg):.1e} -> {lr_at(cfg.total_steps, cfg):.1e}"


CASES = [
    {"id": "TC01", "what": "Unicode key cleaning", "input": "['1F602', 'FE0F']",
     "expected": "1f602", "run": lambda: make_key(["1F602", "FE0F"])},
    {"id": "TC02", "what": "Emoji character to key", "input": "'😂'",
     "expected": "1f602", "run": lambda: key_of_emoji("😂")},
    {"id": "TC03", "what": "Skin-tone variant detected", "input": "'1f44d-1f3fd' (👍🏽)",
     "expected": "True", "run": lambda: str(has_skin_tone("1f44d-1f3fd"))},
    {"id": "TC04", "what": "Arrow must not be mirrored", "input": "'left arrow'",
     "expected": "False", "run": lambda: str(can_flip({"name": "left arrow", "keywords": []}))},
    {"id": "TC05", "what": "Cat may be mirrored", "input": "'cat face'",
     "expected": "True", "run": lambda: str(can_flip({"name": "cat face", "keywords": ["cat", "pet"]}))},
    {"id": "TC06", "what": "Prompt tidy-up + style tag", "input": "'  ghost  ', 'noto 3d'",
     "expected": "ghost, noto 3d style", "run": lambda: build_prompt("  ghost  ", "noto 3d")},
    {"id": "TC07", "what": "No style chosen", "input": "'cat', 'any'",
     "expected": "cat", "run": lambda: build_prompt("cat", "any")},
    {"id": "TC08", "what": "Valid settings accepted", "input": "steps 40, guidance 5, seed 0, n 4",
     "expected": "0 problem(s)", "run": lambda: f"{len(validate(40, 5.0, 0, 4))} problem(s)"},
    {"id": "TC09", "what": "Too few steps rejected", "input": "steps 0",
     "expected": "1 problem(s)", "run": lambda: f"{len(validate(0, 5.0, 0, 4))} problem(s)"},
    {"id": "TC10", "what": "Several bad values rejected", "input": "guidance 25, seed -1",
     "expected": "2 problem(s)", "run": lambda: f"{len(validate(40, 25, -1, 4))} problem(s)"},
    {"id": "TC11", "what": "Text typed instead of number", "input": "steps 'forty'",
     "expected": "1 problem(s)", "run": lambda: f"{len(validate('forty', 5.0, 0, 4))} problem(s)"},
    {"id": "TC12", "what": "Captions vary but stay on topic", "input": "😂, 200 captions",
     "expected": "no invented words", "run": caption_check, "ok": lambda a: a.endswith(" 0 with invented words")},
    {"id": "TC13", "what": "Noise formula end points", "input": "t = 0 and t = 1",
     "expected": "both True", "run": noise_check, "ok": lambda a: a.count("True") == 2},
    {"id": "TC14", "what": "Sampler: same seed, reaches target", "input": "perfect model, seed 7",
     "expected": "identical, distance ≈ 0", "run": sampler_check,
     "ok": lambda a: "True" in a and float(a.split()[-1]) < 1e-4},
    {"id": "TC15", "what": "Learning-rate schedule", "input": "step 0, 1000, 100000",
     "expected": "rise to 2e-4, end at 2e-5", "run": lr_check, "ok": lambda a: a.endswith("2.0e-04 -> 2.0e-05")},
]


def main() -> None:
    rows = []
    for case in CASES:
        try:
            actual = case["run"]()
            passed = case["ok"](actual) if "ok" in case else actual == case["expected"]
        except Exception as error:                     # a crash is a failed test, not a crashed program
            actual, passed = f"error: {error}", False
        rows.append([case["id"], case["what"], case["input"], case["expected"], actual, "PASS" if passed else "FAIL"])
        print(f"{rows[-1][0]}  {rows[-1][5]}  {case['what']}: {actual}")

    out = Path("figures")
    out.mkdir(exist_ok=True)
    header = ["ID", "Test", "Input", "Expected", "Actual", "Result"]
    with open(out / "test_results.csv", "w", newline="", encoding="utf-8") as f:
        csv.writer(f).writerows([header] + rows)
    lines = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    (out / "test_results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    passed = sum(r[5] == "PASS" for r in rows)
    print(f"\n{passed}/{len(rows)} passed -> figures/test_results.md")


if __name__ == "__main__":
    main()
