# MojiDiff: type words, get an emoji, starting from pure noise

> **Note for the evaluator:** this project is a **work in progress**. If anything here looks incomplete
> (for example the final trained model, results or figures), it is still being built: the
> complete, fully trained project will be presented on the next presentation day.

MojiDiff is a **text-to-image diffusion model** that we trained ourselves to draw emojis. You type a
prompt such as `crying cat`, `skull cowboy` or `pizza on fire`. The program starts from a square of
random static (noise) and removes the noise step by step, steered by your words, until a clean
emoji appears.

It works the same way as Stable Diffusion 3 and FLUX, at a much smaller scale: latent diffusion,
rectified flow, a CLIP text encoder and classifier-free guidance. It runs **fully offline on a laptop**.

Course: CSD103B, Introduction to Computer Science and Engineering. Ramaiah University of Applied Sciences.

---

## Contents
1. [What it does](#1-what-it-does)
2. [How diffusion works, in simple words](#2-how-diffusion-works-in-simple-words)
3. [System architecture](#3-system-architecture)
4. [The maths (rectified flow)](#4-the-maths-rectified-flow)
5. [Dataset](#5-dataset)
6. [Model](#6-model)
7. [Training](#7-training)
8. [Generating images](#8-generating-images)
9. [The web app](#9-the-web-app)
10. [Testing and validation](#10-testing-and-validation)
11. [Python fundamentals used](#11-python-fundamentals-used)
12. [Project structure](#12-project-structure)
13. [How to run it](#13-how-to-run-it)
14. [Status and roadmap](#14-status-and-roadmap)
15. [Credits, licences and references](#15-credits-licences-and-references)

---

## 1. What it does

- **Text to emoji:** any English prompt, for example `cat`, `lol`, `ghost in love`.
- **Six art styles:** OpenMoji, Twemoji, Noto, Noto 3D, Fluent Flat, Fluent 3D, for example `cat, fluent 3d style`.
- **Live denoising:** the app shows every step of the image coming out of the noise. A toggle shows the
  *model's current guess* of the final image at each step.
- **Morph mode:** smoothly blends one prompt into another (`happy` → `crying`) by sliding between
  their text embeddings while keeping the same starting noise.
- **Controls:** guidance strength, number of steps, random seed (the same seed always gives the same image).
- **Offline:** after the first setup no internet is needed. Everything runs on the local GPU.

## 2. How diffusion works, in simple words

1. **Destroying is easy.** Take a real emoji and mix it with random noise. With a little noise it is
   still visible; with a lot it becomes pure static.
2. **Learning to undo it.** We show a neural network millions of these noisy images, each with its
   caption, and train it to answer one question: *"which direction leads from this noisy image back
   to the clean one?"*
3. **Creating from nothing.** To make a new emoji we start from pure static and repeatedly ask the
   network for that direction, taking a small step each time. After about 40 steps the static has
   turned into an emoji that matches the prompt.
4. **Following the words.** At every step the network looks at the prompt through *cross-attention*.
   *Classifier-free guidance* then exaggerates the difference between "with the prompt" and
   "without the prompt", which makes the result follow the words more strongly.

## 3. System architecture

```mermaid
flowchart LR
    P["Prompt<br/>'crying cat'"] --> T["CLIP text encoder<br/>(pretrained, frozen)"]
    T -->|"32 token vectors × 768"| U
    N["Random noise<br/>4×32×32"] --> U["U-Net denoiser<br/>(trained from scratch)"]
    U -->|"velocity: which way to the clean image"| S["Euler sampler<br/>40 steps + guidance"]
    S -->|"loop"| U
    S -->|"clean latent 4×32×32"| D["SDXL VAE decoder<br/>(pretrained, frozen)"]
    D --> I["Emoji 256×256"]
```

| Part | What it does | Trained by us? |
|---|---|---|
| **CLIP ViT-L/14 text encoder** | Turns the prompt into 32 vectors that capture its meaning | No (pretrained, frozen) |
| **SDXL VAE** | Compresses a 256×256 image into a 4×32×32 "latent" (48× smaller) and back | No (pretrained, frozen) |
| **U-Net denoiser** | The diffusion model itself: predicts how to remove noise, guided by the text | **Yes, from scratch** |
| **TAESDXL** | Tiny decoder used only for the fast live previews in the app | No |

**Why work in latent space?** Denoising a 4×32×32 latent costs far less than a 3×256×256 image,
so we can afford a bigger model and more training steps. We measured the VAE on our own emojis: the
image comes back at **40 dB PSNR on average** (34 dB worst case), which looks identical to the original
(`analysis/vae_check.py`, figure `figures/vae_check.png`).

## 4. The maths (rectified flow)

We use **rectified flow / flow matching**, the formulation used by Stable Diffusion 3 and FLUX.
It is simpler than the original DDPM.

**Noising:** a straight line from the clean latent `x₀` to noise `ε`, with `t` between 0 (clean) and 1 (pure noise):

```
x_t = (1 − t) · x₀ + t · ε
```

**Training target:** the network `v_θ(x_t, t, text)` learns the *velocity*, which is the direction along that line:

```
v = ε − x₀            loss = mean( (v_θ(x_t, t, text) − v)² )
```

`t` is drawn from a logit-normal distribution (`sigmoid(randn)`), which spends more training on
the middle noise levels, where the decisions are hardest.

**Sampling:** start at `x = ε` (t = 1) and walk back to t = 0 with Euler steps:

```
x ← x − (t − t_next) · v_θ(x, t, text)
```

**Classifier-free guidance:** during training the caption is replaced by `""` 10% of the time,
so the same network also learns an unconditional model. At sampling time:

```
v = v_uncond + w · (v_cond − v_uncond)        (w = guidance, default 5)
```

The core of the sampler (`flow.py`):

```python
ts = torch.linspace(1.0, 0.0, steps + 1)              # noise levels from 1 (static) to 0 (clean)
for i in range(steps):
    t, t_next = ts[i], ts[i + 1]
    if guidance == 1.0:
        v = model(x, t_batch, cond)
    else:                                              # one batched call for both predictions
        v_cond, v_uncond = model(torch.cat([x, x]), ..., torch.cat([cond, uncond])).chunk(2)
        v = v_uncond + guidance * (v_cond - v_uncond)
    x = x - (t - t_next) * v                           # one Euler step towards the clean image
```

## 5. Dataset

Built by `prepare_data.py` from four open emoji sets, all with licences that allow this use.

| Style | Source | Images |
|---|---|---|
| OpenMoji | OpenMoji 15 (CC BY-SA 4.0) | 2,407 |
| Twemoji | jdecked/twemoji (CC BY 4.0) | 1,944 |
| Noto | Google Noto Emoji 2D (Apache 2.0) | 1,694 |
| Noto 3D | Google Noto Emoji 3D (Apache 2.0) | 1,956 |
| Fluent Flat | Microsoft Fluent Emoji (MIT) | 1,595 |
| Fluent 3D | Microsoft Fluent Emoji (MIT) | 1,595 |
| **Total** | | **11,191** |

Processing steps:
- **Matching names:** each emoji file is matched to its Unicode code points (`make_key`) and given its
  official name and keywords from the **Unicode CLDR** annotations (`load_names`).
- **Cleaning:** 8,190 skin-tone duplicates and OpenMoji's brand logos are removed. SVGs are rendered
  with `resvg`, everything is placed on a white square and resized to 256×256.
- **Captions** are made fresh at every training step (`dataset.make_caption`). Sometimes the name,
  sometimes keywords, sometimes both, sometimes with "emoji" or the style added, so the model learns
  many ways of asking for the same thing.
- **Augmentation:** horizontal flips, except for emojis where direction matters: arrows, text,
  flags, clocks and so on (`dataset.can_flip`).
- **Pre-encoding:** `encode_latents.py` passes every image (and its flipped copy) through the VAE once
  and stores the latents. Training then never touches the VAE, which makes it much faster.

## 6. Model

A **U-Net** (`diffusers.UNet2DConditionModel`), **randomly initialised and trained from scratch**
(`model.py`).

| Setting | Value |
|---|---|
| Input / output | 4×32×32 latent → 4×32×32 velocity |
| Channel widths | 192 → 384 → 576 (at 32×32, 16×16, 8×8) |
| Blocks | 2 ResNet layers per level. Self-attention and cross-attention to the text at 16×16 and 8×8. |
| Text conditioning | cross-attention to CLIP's 32×768 token vectors |
| Parameters | **148.3 M** |

## 7. Training

`train.py`. All numbers are in `config.py`, and a copy is stored inside every checkpoint.

| Setting | Value | Why |
|---|---|---|
| Objective | rectified flow (velocity prediction) | straight paths, simple and stable |
| Optimiser | AdamW (β = 0.9, 0.99; weight decay 0.01) | standard for diffusion |
| Learning rate | 2e-4, 1,000-step warm-up, cosine decay to 10% | fast start, gentle finish |
| Batch | 128 (gradient accumulation on small GPUs) | stable gradients |
| Precision | bfloat16 autocast, TF32 | about 2× faster, same quality |
| EMA | decay 0.9999 | a smoothed copy of the weights gives cleaner images |
| Gradient clipping | 1.0 | prevents rare loss spikes |
| Caption dropout | 10% | enables classifier-free guidance |
| Steps | 100,000 | |

Every 2,500 steps a fixed set of prompts is generated into `figures/progress_<run>/`, so you can watch
the model learn. Training saves a resumable checkpoint every 1,000 steps.

**Sanity check, already passed:** before the real run we trained on only 16 emojis (`train.py --overfit 16`).
The loss fell from 1.24 to 0.016 and the model regenerated all 16 from pure noise. This proves the
data, model, maths, sampler and decoder are wired correctly.

| Targets (real emojis) | Generated from pure noise after 1,500 steps |
|---|---|
| ![targets](figures/progress_overfit/targets.png) | ![generated](figures/progress_overfit/step_001500.png) |

## 8. Generating images

- `pipeline.py`: the `MojiDiff` class loads a checkpoint and generates images from a list of prompts.
- `sample.py`: a command-line tool (`"prompt"`, `--style`, `--steps`, `--guidance`, `--seed`, `--n`), plus
  an interactive text menu (`--menu`) with input validation.

## 9. The web app

- **Backend:** `server.py` (FastAPI). A WebSocket streams every denoising step to the browser.
  Live frames use the tiny TAESDXL decoder (about 14 ms instead of 212 ms per frame), and the final images use
  the full VAE. Four emojis in 30 steps take **about 3–4 seconds** on a laptop RTX 4060.
- **Frontend:** `web/` uses React 19, TypeScript, Vite, Tailwind CSS v4 and shadcn/ui components.
  Fonts are bundled, so it works with no internet. The layout is sized for a classroom projector (720p and up).

## 10. Testing and validation

`tests/test_core.py` (pytest) checks the logic that everything else depends on:

| Test | What it checks |
|---|---|
| emoji key matching | file names and Unicode code points map to the same key |
| skin-tone detection | skin-tone variants are recognised and removed |
| flip rules | arrows, flags and text are never mirrored |
| caption variety | captions vary, and only use the emoji's own words |
| noise endpoints | t = 0 gives the clean image; t = 1 gives pure noise |
| noise statistics | pure noise has mean ≈ 0 and std ≈ 1 |
| sampler | deterministic for a fixed seed; a perfect model reaches the exact target |
| guidance | guidance = 1 equals the plain conditional prediction |
| learning-rate schedule | warm-up, peak and cosine floor are correct |

All 9 tests pass (`uv run pytest`).

`run_test_cases.py` runs the 15 test cases from the report (input → expected → actual → pass/fail) and writes
the table to `figures/test_results.md`. All 15 pass.

## 11. Python fundamentals used

| Concept | Where it appears |
|---|---|
| Variables and data types | `config.py`: int, float, str, bool, tuple, list fields in a dataclass |
| Conditionals | `dataset.can_flip`, `dataset.make_caption`, `sample.validate`, guidance branch in `flow.sample` |
| Loops | sampling loop in `flow.sample`, training loop in `train.py`, `while True` menu in `sample.menu` |
| Functions | every stage is a function: `make_key`, `load_names`, `add_noise`, `training_loss`, `sample`, `generate` |
| Data structures | dicts (names, keywords, metadata), sets (skin tones, no-flip words), lists (captions, prompts), tensors (images) |
| Input validation and errors | `sample.ask_number` (try/except), `sample.validate`, request checks in `server.py` |
| Classes (OOP) | `Config`, `TextEncoder`, `Denoiser`, `LatentDataset`, `MojiDiff` |

## 12. Project structure

```
prepare_data.py     download the emoji sets + CLDR names → data/processed/ (images + meta.json)
encode_latents.py   images → VAE latents (data/processed/latents.pt)
recaption.py        (in progress) detailed visual captions with a vision-language model
config.py           every setting in one place
dataset.py          captions, flip rules, random training batches
flow.py             rectified flow: noising, loss, Euler sampler with guidance
model.py            CLIP text encoder, U-Net denoiser, VAE loaders
train.py            training loop (EMA, warm-up + cosine LR, bf16, checkpoints, progress grids)
pipeline.py         MojiDiff class: load a checkpoint, generate images
sample.py           command-line generator + interactive menu
server.py           FastAPI + WebSocket backend for the web app
web/                React + Tailwind + shadcn frontend
tests/              pytest unit tests
analysis/           VAE quality check and other analysis scripts
cloud_train.sh      one-command training on a cloud Linux GPU
figures/            figures for the report
```

## 13. How to run it

Requirements: Python 3.12, [uv](https://docs.astral.sh/uv/), an NVIDIA GPU (8 GB is enough), and Node.js with pnpm for the web app.

```bash
uv sync                                  # install everything (PyTorch with CUDA 12.8)
uv run prepare_data.py                   # download and build the dataset (~11k emojis)
uv run encode_latents.py                 # pre-encode images with the VAE
uv run pytest                            # run the unit tests
uv run train.py --benchmark              # measure speed and print the training ETA
uv run train.py                          # train (resumes automatically if stopped)

uv run sample.py "crying cat" --style "fluent 3d"              # generate from the command line
uv run sample.py --menu                                         # interactive menu

cd web && pnpm install && pnpm build && cd ..
uv run server.py                         # open http://localhost:8000
```

Trained weights (`checkpoints/mojidiff.pt`) are too large for git. They will be published as a
GitHub Release once training finishes.

## 14. Status and roadmap

- [x] Dataset pipeline: 11,191 emojis, 6 styles, CLDR captions
- [x] VAE quality check (40 dB)
- [x] Rectified-flow model, sampler and training loop; overfit sanity check passed
- [x] Unit tests (9/9 passing)
- [x] Web app with live denoising, model's-guess view, morph mode and style control
- [ ] Full training run (148M parameters, 100k steps, on a cloud GPU)
- [ ] Detailed captions from a vision-language model, so the model learns the parts of each emoji
- [ ] Whole-prompt (pooled) CLIP conditioning
- [ ] Mix mode: combine two prompts (composable diffusion)
- [ ] Best-of-N selection with a CLIP judge
- [ ] Evaluation: FID, CLIP score, nearest-neighbour memorisation check, guidance and step sweeps
- [ ] Trained weights published as a GitHub Release

## 15. Credits, licences and references

**Emoji artwork** (training data; generated images are derived from it):
[OpenMoji](https://openmoji.org) (CC BY-SA 4.0) ·
[Twemoji](https://github.com/jdecked/twemoji) (CC BY 4.0) ·
[Noto Emoji](https://github.com/googlefonts/noto-emoji) (Apache 2.0) ·
[Fluent Emoji](https://github.com/microsoft/fluentui-emoji) (MIT) ·
names and keywords from [Unicode CLDR](https://cldr.unicode.org).

**Pretrained parts:** CLIP ViT-L/14 (OpenAI) · SDXL VAE (fp16-fix by madebyollin) · TAESDXL (madebyollin).
**Libraries:** PyTorch, Hugging Face diffusers and transformers, FastAPI, React, Tailwind CSS, shadcn/ui.

**Papers**
- Ho, Jain, Abbeel (2020). *Denoising Diffusion Probabilistic Models.*
- Rombach et al. (2022). *High-Resolution Image Synthesis with Latent Diffusion Models.*
- Liu, Gong, Liu (2022). *Flow Straight and Fast: Learning to Generate and Transfer Data with Rectified Flow.*
- Lipman et al. (2022). *Flow Matching for Generative Modeling.*
- Esser et al. (2024). *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis* (Stable Diffusion 3).
- Ho, Salimans (2022). *Classifier-Free Diffusion Guidance.*
- Radford et al. (2021). *Learning Transferable Visual Models From Natural Language Supervision* (CLIP).
- Ronneberger, Fischer, Brox (2015). *U-Net: Convolutional Networks for Biomedical Image Segmentation.*
