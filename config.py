"""Every setting in one place. A copy is saved inside each checkpoint so a model always knows how it was built."""
from dataclasses import dataclass, asdict, field


@dataclass
class Config:
    # --- data
    image_size: int = 256                 # pixels; the VAE shrinks this 8x to a 32x32 latent
    styles: tuple = ("openmoji", "twemoji", "noto", "noto 3d", "fluent flat", "fluent 3d")

    # --- pretrained parts (frozen, never trained by us)
    vae_repo: str = "madebyollin/sdxl-vae-fp16-fix"
    vae_subfolder: str | None = None
    preview_vae_repo: str = "madebyollin/taesdxl"   # tiny 10 MB decoder: ~15x faster, for live previews only
    # CLIP ViT-L/14 text encoder. Taken from SD 1.5's repo because there it ships alone in fp16 (246 MB)
    # instead of bundled with the unused image half (1.7 GB).
    clip_repo: str = "stable-diffusion-v1-5/stable-diffusion-v1-5"
    max_tokens: int = 32                  # our captions are short; CLIP allows 77

    # --- U-Net (trained from scratch)
    channels: tuple = (192, 384, 576)     # width at 32x32, 16x16, 8x8 latent resolution
    layers_per_block: int = 2
    attention_heads: int = 8

    # --- training
    batch_size: int = 128                 # effective batch = micro-batch x accum_steps
    accum_steps: int = 2                  # 8 GB GPU: run 2 micro-batches of 64, add their gradients
    grad_checkpointing: bool = False      # recompute activations in backward: less memory, ~30% slower
    lr: float = 2e-4
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    ema_decay: float = 0.9999
    total_steps: int = 100_000
    p_uncond: float = 0.1                 # chance of an empty caption, so classifier-free guidance works
    sample_every: int = 2500
    save_every: int = 1000

    # --- sampling
    steps: int = 40
    guidance: float = 5.0

    fixed_prompts: list = field(default_factory=lambda: [
        "cat", "fire", "skull", "red heart", "face with tears of joy", "crying face",
        "ghost", "pizza", "cat on fire", "skull cowboy", "rocket", "pirate flag",
    ])

    def to_dict(self) -> dict:
        return asdict(self)
