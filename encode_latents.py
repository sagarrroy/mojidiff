"""Step 2: squeeze every 256x256 emoji into a latent with the frozen VAE, once, and cache the result.

Training then never touches pixels or the VAE, which makes every training step much faster.
We also cache each emoji's mirror image (for flip augmentation) and the per-channel mean/std
so latents can be normalised to roughly mean 0, std 1, the scale the noise has.

Run:  uv run encode_latents.py
"""
import json

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

from config import Config
from dataset import PROCESSED
from model import load_vae


@torch.no_grad()
def main(batch: int = 32) -> None:
    cfg = Config()
    vae = load_vae(cfg).cuda()
    records = json.loads((PROCESSED / "meta.json").read_text(encoding="utf-8"))
    latents, flipped = [], []
    for start in tqdm(range(0, len(records), batch), desc="encoding"):
        imgs = [np.asarray(Image.open(PROCESSED / "images" / r["file"])) for r in records[start:start + batch]]
        x = torch.from_numpy(np.stack(imgs)).cuda().permute(0, 3, 1, 2).float() / 127.5 - 1
        for target, pixels in [(latents, x), (flipped, x.flip(3))]:
            target.append(vae.encode(pixels).latent_dist.mean.half().cpu())
    latents, flipped = torch.cat(latents), torch.cat(flipped)
    mean = latents.float().mean(dim=(0, 2, 3), keepdim=True)
    std = latents.float().std(dim=(0, 2, 3), keepdim=True)
    torch.save({"latents": latents, "flipped": flipped, "mean": mean, "std": std}, PROCESSED / "latents.pt")
    print("latents", tuple(latents.shape), "channel std", std.flatten().tolist())


if __name__ == "__main__":
    main()
