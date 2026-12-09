"""Train the MojiDiff denoiser.

  uv run train.py                 full training (resumes automatically from checkpoints/last.pt)
  uv run train.py --benchmark     time 50 steps and print the ETA for a full run
  uv run train.py --overfit 16    sanity check: memorise 16 emojis; if this fails, there is a bug
"""
import argparse
import copy
import csv
import math
import time
from pathlib import Path

import torch

from config import Config
from dataset import LatentDataset
from flow import training_loss
from model import Denoiser, TextEncoder, count_params, load_vae
from pipeline import generate, labelled_grid

CKPT = Path("checkpoints")


def lr_at(step: int, cfg: Config) -> float:
    """Linear warm-up (big early updates on random weights are unstable), then cosine decay to 10%."""
    if step < cfg.warmup_steps:
        return cfg.lr * (step + 1) / cfg.warmup_steps
    progress = (step - cfg.warmup_steps) / max(1, cfg.total_steps - cfg.warmup_steps)
    return cfg.lr * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(progress, 1.0))))


@torch.no_grad()
def update_ema(ema: torch.nn.Module, model: torch.nn.Module, step: int, decay: float) -> None:
    """ema = decay * ema + (1 - decay) * model. Decay ramps up so early EMA isn't stuck on random weights."""
    d = min(decay, (1 + step) / (10 + step))
    for e, p in zip(ema.parameters(), model.parameters()):
        e.lerp_(p, 1 - d)


def save(path: Path, model, ema, opt, step: int, cfg: Config, data: LatentDataset) -> None:
    CKPT.mkdir(exist_ok=True)
    torch.save({"model": model.state_dict(), "ema": ema.state_dict(), "opt": opt.state_dict(), "step": step,
                "config": cfg.to_dict(), "mean": data.mean, "std": data.std}, path)


def export(ema, cfg: Config, data: LatentDataset, run: str) -> None:
    """Small inference-only file: EMA weights in fp16, plus config and latent stats."""
    weights = {k: v.half() for k, v in ema.state_dict().items()}
    name = "mojidiff.pt" if run == "main" else f"mojidiff_{run}.pt"
    torch.save({"ema": weights, "config": cfg.to_dict(), "mean": data.mean, "std": data.std}, CKPT / name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark", action="store_true")
    ap.add_argument("--overfit", type=int, default=0)
    ap.add_argument("--steps", type=int)
    ap.add_argument("--batch", type=int)
    ap.add_argument("--accum", type=int)
    ap.add_argument("--checkpointing", action="store_true")
    ap.add_argument("--compile", action="store_true", help="torch.compile the U-Net (Linux; ~1-2 min warm-up)")
    ap.add_argument("--channels", help="U-Net widths, e.g. 128,256,384 for a smaller, faster model")
    ap.add_argument("--run", default="main", help="name for this run's checkpoint, log and progress folder")
    args = ap.parse_args()

    cfg = Config()
    if args.steps:
        cfg.total_steps = args.steps
    if args.batch:
        cfg.batch_size = args.batch
    if args.accum:
        cfg.accum_steps = args.accum
    if args.checkpointing:
        cfg.grad_checkpointing = True
    if args.channels:
        cfg.channels = tuple(int(c) for c in args.channels.split(","))
    torch.manual_seed(0)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    torch.backends.cudnn.benchmark = True       # let cuDNN pick the fastest conv algorithm for our shapes
    device = torch.device("cuda")

    data = LatentDataset()
    prompts = cfg.fixed_prompts
    if args.overfit:                       # keep only N emojis; caption them with their exact names
        keep = sorted(torch.randperm(len(data), generator=torch.Generator().manual_seed(0))[:args.overfit].tolist())
        data.records = [data.records[i] for i in keep]
        data.latents, data.flipped, data.flip_ok = data.latents[keep], data.flipped[keep], data.flip_ok[keep]
        prompts = [f"{r['name']}, {r['style']} style" for r in data.records]
        cfg.p_uncond, cfg.warmup_steps = 0.1, 100
        cfg.total_steps = args.steps or 1500
        cfg.sample_every = cfg.save_every = cfg.total_steps
    print(f"dataset: {len(data)} emojis, latent shape {tuple(data.latents.shape[1:])}")

    text_encoder = TextEncoder(cfg).to(device)
    model = Denoiser(cfg, data.latents.shape[1]).to(device, memory_format=torch.channels_last)
    ema = copy.deepcopy(model).requires_grad_(False)
    if cfg.grad_checkpointing:
        model.unet.enable_gradient_checkpointing()
    if args.compile:
        model.unet.compile()                # in place, so checkpoint keys stay the same
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, betas=(0.9, 0.99), weight_decay=cfg.weight_decay, fused=True)
    print(f"denoiser: {count_params(model) / 1e6:.1f}M trainable parameters")

    step = 0
    run = "overfit" if args.overfit else args.run
    last = CKPT / f"{run}_last.pt"
    if last.exists() and not args.benchmark:
        ck = torch.load(last, map_location="cpu")
        model.load_state_dict(ck["model"]); ema.load_state_dict(ck["ema"]); opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from step {step}")

    vae = None
    Path("logs").mkdir(exist_ok=True)
    log = open(f"logs/loss_{run}.csv", "a", newline="")
    writer = csv.writer(log)
    t0, running = time.time(), 0.0
    end = step + 50 if args.benchmark else cfg.total_steps

    while step < end:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, cfg)
        opt.zero_grad(set_to_none=True)
        for _ in range(cfg.accum_steps):                  # gradients add up across micro-batches
            x0, captions = data.batch(cfg.batch_size // cfg.accum_steps, cfg.p_uncond)
            x0 = x0.to(device, non_blocking=True, memory_format=torch.channels_last)
            text = text_encoder(captions)
            with torch.autocast("cuda", torch.bfloat16):
                loss = training_loss(model, x0, text) / cfg.accum_steps
            loss.backward()
            running += loss.item()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        update_ema(ema, model, step, cfg.ema_decay if not args.overfit else 0.99)
        step += 1

        if step % 50 == 0:
            rate = 50 / (time.time() - t0)
            print(f"step {step:6d}  loss {running / 50:.4f}  lr {lr_at(step, cfg):.2e}  {rate:.2f} it/s  "
                  f"ETA {(end - step) / rate / 3600:.1f} h", flush=True)
            writer.writerow([step, running / 50]); log.flush()
            t0, running = time.time(), 0.0
            if args.benchmark:
                mem = torch.cuda.max_memory_allocated() / 2**30
                for n in (50_000, 100_000, 150_000):
                    print(f"  {n:,} steps would take {n / rate / 3600:.1f} h   (peak GPU memory {mem:.1f} GB)")
                return

        if step % cfg.sample_every == 0 or step == end:
            vae = vae or load_vae(cfg).to(device)
            images = generate(ema, text_encoder, vae, data.mean, data.std, prompts, seed=0,
                              steps=cfg.steps, guidance=cfg.guidance)
            out = Path(f"figures/progress_{run}/step_{step:06d}.png")
            out.parent.mkdir(parents=True, exist_ok=True)
            labelled_grid(images, prompts, cols=8 if args.overfit else 6).save(out)
            print("saved", out)
        if step % cfg.save_every == 0 or step == end:
            save(last, model, ema, opt, step, cfg, data)
            if not args.overfit:
                export(ema, cfg, data, run)


if __name__ == "__main__":
    main()
