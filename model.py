"""The three networks of MojiDiff.

  TextEncoder  frozen, pretrained CLIP: prompt -> 32 vectors of 768 numbers (one per token)
  VAE          frozen, pretrained:     256x256 image <-> small latent grid
  Denoiser     OURS, trained from scratch: a U-Net that predicts the flow velocity, reading the text
               through cross-attention in every attention layer.
"""
import torch
import torch.nn as nn
from diffusers import AutoencoderKL, AutoencoderTiny, UNet2DConditionModel
from transformers import CLIPTextModel, CLIPTokenizer

from config import Config


class TextEncoder(nn.Module):
    """Frozen CLIP text model. We never train it; it already understands English."""

    def __init__(self, cfg: Config):
        super().__init__()
        self.max_tokens = cfg.max_tokens
        self.tokenizer = CLIPTokenizer.from_pretrained(cfg.clip_repo, subfolder="tokenizer")
        self.clip = CLIPTextModel.from_pretrained(cfg.clip_repo, subfolder="text_encoder",
                                                  variant="fp16", torch_dtype=torch.float16)
        self.clip.requires_grad_(False).eval()

    @torch.no_grad()
    def forward(self, prompts: list[str]) -> torch.Tensor:
        tokens = self.tokenizer(prompts, padding="max_length", max_length=self.max_tokens,
                                truncation=True, return_tensors="pt").input_ids.to(self.clip.device)
        return self.clip(tokens).last_hidden_state.float()     # [B, max_tokens, 768]


class Denoiser(nn.Module):
    """U-Net over latents. Input: noisy latent, noise level t in [0,1], text vectors. Output: velocity."""

    def __init__(self, cfg: Config, latent_channels: int):
        super().__init__()
        n = len(cfg.channels)
        self.unet = UNet2DConditionModel(
            sample_size=cfg.image_size // 8,
            in_channels=latent_channels,
            out_channels=latent_channels,
            block_out_channels=cfg.channels,
            layers_per_block=cfg.layers_per_block,
            # Full resolution: convolutions only (attention on 1024 positions is costly and adds little).
            # Lower resolutions: self-attention + cross-attention to the prompt.
            down_block_types=("DownBlock2D",) + ("CrossAttnDownBlock2D",) * (n - 1),
            up_block_types=("CrossAttnUpBlock2D",) * (n - 1) + ("UpBlock2D",),
            cross_attention_dim=768,
            attention_head_dim=cfg.attention_heads,  # diffusers quirk: this is the number of heads
        )

    def forward(self, x: torch.Tensor, t: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
        # The U-Net's timestep embedding was designed for integer steps 0..1000, so scale t up.
        return self.unet(x, t * 1000, encoder_hidden_states=text).sample


def load_vae(cfg: Config) -> AutoencoderKL:
    vae = AutoencoderKL.from_pretrained(cfg.vae_repo, subfolder=cfg.vae_subfolder)
    return vae.requires_grad_(False).eval()


def load_preview_vae(cfg: Config) -> AutoencoderTiny:
    return AutoencoderTiny.from_pretrained(cfg.preview_vae_repo).requires_grad_(False).eval()


def count_params(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())
