"""Prompt -> emoji images. Shared by train.py (progress grids), sample.py (CLI) and server.py (web app)."""
from pathlib import Path

import torch
from PIL import Image, ImageDraw

from config import Config
from flow import sample
from model import Denoiser, TextEncoder, load_preview_vae, load_vae


def latents_to_images(vae, z: torch.Tensor, mean: torch.Tensor, std: torch.Tensor,
                      preview_vae=None, latent_scale: float = 1.0) -> list[Image.Image]:
    """Undo our normalisation, decode with the VAE (or the tiny preview VAE), convert to PIL images."""
    z = z.float() * std.to(z.device) + mean.to(z.device)
    with torch.no_grad():
        if preview_vae is not None:              # the tiny decoder works on SDXL's *scaled* latents
            pixels = preview_vae.decode((z * latent_scale).to(preview_vae.dtype)).sample
        else:
            pixels = vae.decode(z.to(vae.dtype)).sample
    pixels = pixels.float().clamp(-1, 1)
    arr = ((pixels + 1) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    return [Image.fromarray(a) for a in arr]


def generate(model, text_encoder, vae, mean, std, prompts: list[str], seed: int = 0, steps: int = 40,
             guidance: float = 5.0, callback=None) -> list[Image.Image]:
    """One image per prompt. Same seed + same settings = identical images."""
    device = next(model.parameters()).device
    cond = text_encoder(prompts)
    uncond = text_encoder([""] * len(prompts))
    channels = mean.shape[1]
    size = model.unet.config.sample_size
    gen = torch.Generator(device).manual_seed(seed)
    with torch.autocast("cuda", torch.bfloat16, enabled=device.type == "cuda"):
        z = sample(model, cond, uncond, (len(prompts), channels, size, size), steps, guidance, gen, callback=callback)
    return latents_to_images(vae, z, mean, std)


def labelled_grid(images: list[Image.Image], labels: list[str], cols: int = 6, tile: int = 160) -> Image.Image:
    rows = (len(images) + cols - 1) // cols
    grid = Image.new("RGB", (cols * tile, rows * (tile + 20)), "white")
    draw = ImageDraw.Draw(grid)
    for i, (im, label) in enumerate(zip(images, labels)):
        x, y = (i % cols) * tile, (i // cols) * (tile + 20)
        grid.paste(im.resize((tile, tile), Image.LANCZOS), (x, y))
        draw.text((x + 4, y + tile + 3), label[:26], fill="black")
    return grid


class MojiDiff:
    """Everything needed to generate, loaded once from a checkpoint."""

    def __init__(self, checkpoint: str | Path = "checkpoints/mojidiff.pt", device: str | None = None):
        checkpoint = Path(checkpoint)
        if not checkpoint.exists():
            raise FileNotFoundError(f"No trained model at {checkpoint}. Train one with: uv run train.py")
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = torch.load(checkpoint, map_location="cpu")
        self.cfg = Config(**ckpt["config"])
        self.mean, self.std = ckpt["mean"], ckpt["std"]
        self.model = Denoiser(self.cfg, self.mean.shape[1])
        self.model.load_state_dict(ckpt["ema"])
        self.model.to(self.device).eval()
        self.text_encoder = TextEncoder(self.cfg).to(self.device)
        self.vae = load_vae(self.cfg).to(self.device)
        self.preview_vae = load_preview_vae(self.cfg).to(self.device)
        if self.device.type == "cpu":                 # fp16 maths is slow or unsupported on CPU
            self.text_encoder.float()

    def preview(self, z: torch.Tensor) -> list[Image.Image]:
        """Fast, slightly soft decode for live denoising frames."""
        return latents_to_images(self.vae, z, self.mean, self.std, self.preview_vae, self.vae.config.scaling_factor)

    def __call__(self, prompts: list[str], **kwargs) -> list[Image.Image]:
        return generate(self.model, self.text_encoder, self.vae, self.mean, self.std, prompts, **kwargs)
