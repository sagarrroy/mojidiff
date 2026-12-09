"""The diffusion maths: rectified flow (the method behind Stable Diffusion 3 and FLUX).

Forward process (adding noise) is a straight line between a clean latent x0 and pure noise e:
    x_t = (1 - t) * x0 + t * e          t = 0 is clean, t = 1 is pure static
The network learns the velocity along that line:
    v = e - x0
Generation walks the line backwards from t = 1 to t = 0 with small Euler steps:
    x_{t - dt} = x_t - dt * v
"""
import torch
import torch.nn.functional as F


def add_noise(x0: torch.Tensor, noise: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
    """Mix clean latents with noise at level t (one t per image)."""
    t = t.view(-1, 1, 1, 1)
    return (1 - t) * x0 + t * noise


def sample_t(batch: int, device) -> torch.Tensor:
    """Pick noise levels for training. Logit-normal (as in SD3): mostly middle values, where learning is hardest
    and most useful; t near 0 (almost clean) or 1 (almost pure noise) is easy and teaches little."""
    return torch.sigmoid(torch.randn(batch, device=device))


def training_loss(model, x0: torch.Tensor, text: torch.Tensor) -> torch.Tensor:
    """One training step's loss: noise the latents, ask for the velocity, compare with the true velocity."""
    noise = torch.randn_like(x0)
    t = sample_t(x0.shape[0], x0.device)
    x_t = add_noise(x0, noise, t)
    v_pred = model(x_t, t, text)
    return F.mse_loss(v_pred.float(), (noise - x0).float())


@torch.inference_mode()
def sample(model, cond: torch.Tensor, uncond: torch.Tensor, shape: tuple, steps: int = 40,
           guidance: float = 5.0, generator: torch.Generator | None = None, noise: torch.Tensor | None = None,
           callback=None) -> torch.Tensor:
    """Generate latents from pure noise.

    cond / uncond: CLIP embeddings of the prompt and of the empty prompt, one row per image.
    guidance: classifier-free guidance strength. 1 = plain conditional; higher = follow the prompt harder.
    callback(step, steps, x0_guess, x): called every step so the app can show live denoising
                                         (x0_guess = model's guess of the final latent, x = current noisy latent).
    """
    device = cond.device
    if noise is None:
        noise = torch.randn(shape, generator=generator, device=device)
    x = noise.to(device)
    ts = torch.linspace(1.0, 0.0, steps + 1, device=device)   # evenly spaced noise levels, 1 -> 0

    for i in range(steps):
        t, t_next = ts[i], ts[i + 1]
        t_batch = t.expand(x.shape[0])
        if guidance == 1.0:
            v = model(x, t_batch, cond)
        else:
            # Ask twice in one batch: with the prompt and without it, then push away from "without".
            v_both = model(torch.cat([x, x]), torch.cat([t_batch, t_batch]),
                           torch.cat([cond, uncond]))
            v_cond, v_uncond = v_both.chunk(2)
            v = v_uncond + guidance * (v_cond - v_uncond)
        x = x - (t - t_next) * v                                  # one Euler step towards t = 0
        if callback is not None:
            callback(i + 1, steps, x - t_next * v, x)              # model's guess of the final image + noisy state
    return x
