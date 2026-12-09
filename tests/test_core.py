"""Unit tests for the plain-Python and maths pieces. Run: uv run pytest -q"""
import random
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).parent.parent))
from config import Config
from dataset import can_flip, make_caption
from flow import add_noise, sample
from prepare_data import has_skin_tone, key_of_emoji, make_key
from train import lr_at

JOY = {"name": "face with tears of joy", "keywords": ["laugh", "lol", "tear"], "style": "twemoji"}


def test_keys_match_across_sets():
    assert make_key(["1F602"]) == "1f602"                       # OpenMoji (upper case)
    assert make_key("1f602".split("_")) == "1f602"              # Noto
    assert make_key(["2764", "FE0F"]) == make_key(["2764"])     # invisible FE0F ignored
    assert key_of_emoji("😂") == "1f602"


def test_skin_tones_detected():
    assert has_skin_tone("1f44d-1f3fd")
    assert not has_skin_tone("1f44d")


def test_flip_rules():
    assert can_flip(JOY)
    assert not can_flip({"name": "left arrow", "keywords": [], "style": "x"})
    assert not can_flip({"name": "flag: India", "keywords": [], "style": "x"})


def test_captions_vary_and_stay_on_topic():
    rng = random.Random(0)
    caps = {make_caption(JOY, rng) for _ in range(200)}
    assert len(caps) > 10                                        # lots of variety
    allowed = {"face", "with", "tears", "of", "joy", "laugh", "lol", "tear", "emoji", "twemoji", "style"}
    for c in caps:
        assert set(c.replace(",", " ").split()) <= allowed       # never invents words


def test_noise_endpoints():
    x0, noise = torch.randn(4, 4, 8, 8), torch.randn(4, 4, 8, 8)
    assert torch.allclose(add_noise(x0, noise, torch.zeros(4)), x0)      # t=0 -> clean
    assert torch.allclose(add_noise(x0, noise, torch.ones(4)), noise)    # t=1 -> pure noise


def test_pure_noise_statistics():
    x = add_noise(torch.zeros(64, 4, 32, 32), torch.randn(64, 4, 32, 32), torch.ones(64))
    assert abs(x.mean().item()) < 0.02 and abs(x.std().item() - 1) < 0.02


class PerfectModel(torch.nn.Module):
    """Knows the answer is always all-zeros, so its velocity is (x_t - 0) / t = x_t / t."""
    def forward(self, x, t, text):
        return x / t.view(-1, 1, 1, 1).clamp(min=1e-3)


def test_sampler_reaches_target_and_is_deterministic():
    m, c = PerfectModel(), torch.zeros(2, 3, 8)
    g = lambda: torch.Generator().manual_seed(7)
    a = sample(m, c, c, (2, 4, 8, 8), steps=20, guidance=1.0, generator=g())
    b = sample(m, c, c, (2, 4, 8, 8), steps=20, guidance=1.0, generator=g())
    assert torch.equal(a, b)                    # same seed -> identical output
    assert a.abs().max() < 1e-4                 # walked all the way to the target


def test_guidance_one_equals_conditional():
    m, c = PerfectModel(), torch.zeros(1, 3, 8)
    noise = torch.randn(1, 4, 8, 8)
    a = sample(m, c, c, noise.shape, steps=5, guidance=1.0, noise=noise)
    b = sample(m, c, c, noise.shape, steps=5, guidance=3.0, noise=noise)   # cond == uncond -> guidance has no effect
    assert torch.allclose(a, b, atol=1e-6)


def test_learning_rate_schedule():
    cfg = Config()
    assert lr_at(0, cfg) < lr_at(cfg.warmup_steps, cfg)                     # warm-up rises
    assert abs(lr_at(cfg.warmup_steps, cfg) - cfg.lr) < 1e-9                 # peak
    assert abs(lr_at(cfg.total_steps, cfg) - 0.1 * cfg.lr) < 1e-9            # ends at 10%
