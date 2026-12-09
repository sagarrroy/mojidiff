"""Which pretrained VAE reproduces emojis most faithfully? Our image quality can never beat this ceiling.

Encodes 16 emojis (mixed styles) to latents and decodes them back, for each candidate VAE.
Prints PSNR (higher = more faithful) and saves figures/vae_check.png:
row 1 = originals, then one row per VAE, plus a 3x zoom on the first emoji to judge outlines.

Run:  uv run analysis/vae_check.py
"""
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from diffusers import AutoencoderKL
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).parent.parent))
from prepare_data import collect_files, to_white_square, has_skin_tone

CANDIDATES = {
    "SDXL VAE (4ch)": ("madebyollin/sdxl-vae-fp16-fix", None),
    "FLUX VAE (16ch)": ("black-forest-labs/FLUX.1-schnell", "vae"),
}


def to_tensor(img: Image.Image) -> torch.Tensor:
    """PIL [0,255] -> tensor [-1,1], shape [3,H,W]. The VAE expects the [-1,1] range."""
    return torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float() / 127.5 - 1


def to_image(t: torch.Tensor) -> Image.Image:
    return Image.fromarray(((t.clamp(-1, 1) + 1) * 127.5).round().byte().permute(1, 2, 0).cpu().numpy())


def psnr(a: torch.Tensor, b: torch.Tensor) -> float:
    """Peak signal-to-noise ratio in dB, for images in [-1,1] (peak-to-peak range 2)."""
    mse = ((a - b) ** 2).mean().item()
    return 10 * math.log10(4 / mse)


def main() -> None:
    items = [it for it in collect_files() if not has_skin_tone(it[1])]
    by_style: dict[str, list] = {}
    for it in items:
        by_style.setdefault(it[0], []).append(it)
    rng = random.Random(1)
    picks = []
    for style in sorted(by_style):  # roughly equal picks per style
        picks += rng.sample(by_style[style], 16 // len(by_style) + 1)
    picks = picks[:16]
    originals = [to_white_square(loader()) for _, _, loader in picks]
    x = torch.stack([to_tensor(im) for im in originals]).cuda()

    rows = [("original", originals)]
    for label, (repo, sub) in CANDIDATES.items():
        try:
            vae = AutoencoderKL.from_pretrained(repo, subfolder=sub, torch_dtype=torch.float32).cuda().eval()
        except OSError as err:   # gated repo without access, or offline
            print(f"{label:18s} SKIPPED: {str(err).splitlines()[0][:120]}")
            continue
        with torch.no_grad():
            recon = vae.decode(vae.encode(x).latent_dist.mode()).sample
        scores = [psnr(recon[i], x[i]) for i in range(len(x))]
        print(f"{label:18s} mean PSNR {sum(scores) / len(scores):.2f} dB   worst {min(scores):.2f} dB")
        rows.append((f"{label}  {sum(scores) / len(scores):.1f} dB", [to_image(r) for r in recon]))
        del vae
        torch.cuda.empty_cache()

    # Figure: each row = 16 thumbnails + a 3x zoom of the top-left quarter of the first emoji.
    t, zoom, pad = 96, 192, 24  # 8x2 thumbnails (192px tall) beside a 192px zoom
    fig = Image.new("RGB", (8 * t + 16 + zoom, len(rows) * (zoom + pad)), "white")
    draw = ImageDraw.Draw(fig)
    for r, (label, ims) in enumerate(rows):
        y = r * (zoom + pad)
        draw.text((4, y + 4), label, fill="black")
        for i, im in enumerate(ims):
            fig.paste(im.resize((t, t), Image.LANCZOS), ((i % 8) * t, y + pad + (i // 8) * t))
        fig.paste(ims[0].crop((0, 0, 128, 128)).resize((zoom, zoom), Image.NEAREST), (8 * t + 16, y + pad))
    out = Path("figures/vae_check.png")
    out.parent.mkdir(exist_ok=True)
    fig.save(out)
    print("saved", out)


if __name__ == "__main__":
    main()
