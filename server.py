"""MojiDiff web app backend. Streams every denoising step to the browser over a WebSocket.

  uv run server.py                      then open http://localhost:8000
  uv run server.py --checkpoint checkpoints/mojidiff_local68m.pt
"""
import argparse
import asyncio
import base64
import io
import os
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")      # everything is cached locally; never touch the network
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

import torch
import uvicorn
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.staticfiles import StaticFiles

from flow import sample
from pipeline import MojiDiff, latents_to_images
from model import count_params
from sample import STYLES, build_prompt, validate

app = FastAPI()
mj: MojiDiff | None = None
gpu_lock = threading.Lock()                       # one generation at a time on the GPU


def png_b64(img) -> str:
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()


@app.get("/api/info")
def info() -> dict:
    return {"styles": STYLES, "device": torch.cuda.get_device_name(0) if mj.device.type == "cuda" else "CPU",
            "params_m": round(count_params(mj.model) / 1e6, 1), "defaults": {"steps": 40, "guidance": 5.0}}


def run_generation(req: dict, send) -> None:
    """Runs in a worker thread. Calls send(message) for every step and once at the end."""
    n = int(req.get("n", 4))
    prompt = build_prompt(str(req.get("prompt", ""))[:200], req.get("style", "any"))
    steps, guidance, seed = int(req.get("steps", 40)), float(req.get("guidance", 5.0)), int(req.get("seed", 0))
    morph_to = req.get("morph_to")
    start = time.time()

    with gpu_lock, torch.autocast("cuda", torch.bfloat16, enabled=mj.device.type == "cuda"):
        dev = mj.device
        size, ch = mj.model.unet.config.sample_size, mj.mean.shape[1]
        if morph_to is not None:
            # Morph: same noise for every frame, text embedding slides from prompt A to prompt B.
            a = mj.text_encoder([prompt])
            b = mj.text_encoder([build_prompt(str(morph_to)[:200], req.get("style", "any"))])
            w = torch.linspace(0, 1, n, device=dev).view(-1, 1, 1)
            cond = (1 - w) * a + w * b
            noise = torch.randn((1, ch, size, size), generator=torch.Generator(dev).manual_seed(seed), device=dev)
            noise = noise.expand(n, -1, -1, -1).contiguous()
        else:
            cond = mj.text_encoder([prompt] * n)
            # One generator per image, so image i here == the same seed generated alone.
            noise = torch.cat([torch.randn((1, ch, size, size), generator=torch.Generator(dev).manual_seed(seed + i),
                                           device=dev) for i in range(n)])
        uncond = mj.text_encoder([""] * n)

        def on_step(i, total, x0_guess, x):
            send({"type": "step", "step": i, "steps": total,
                  "noisy": [png_b64(im) for im in mj.preview(x)],
                  "guess": [png_b64(im) for im in mj.preview(x0_guess)]})

        z = sample(mj.model, cond, uncond, noise.shape, steps, guidance, noise=noise, callback=on_step)
        images = latents_to_images(mj.vae, z, mj.mean, mj.std)
    send({"type": "done", "prompt": prompt, "seconds": round(time.time() - start, 2),
          "images": [png_b64(im) for im in images]})


def safe_generation(req: dict, send) -> None:
    """A crash inside generation must reach the browser as a message, not leave it waiting forever."""
    try:
        run_generation(req, send)
    except Exception as err:
        send({"type": "error", "message": f"generation failed: {err}"})


@app.websocket("/api/generate")
async def generate_ws(ws: WebSocket) -> None:
    await ws.accept()
    loop = asyncio.get_running_loop()
    try:
        while True:
            req = await ws.receive_json()
            try:
                problems = validate(int(req.get("steps", 40)), float(req.get("guidance", 5.0)),
                                    int(req.get("seed", 0)), int(req.get("n", 4)))
            except (TypeError, ValueError):
                problems = ["steps, guidance, seed and n must be numbers"]
            if req.get("style", "any") not in STYLES:
                problems.append("unknown style")
            if problems:
                await ws.send_json({"type": "error", "message": "; ".join(problems)})
                continue
            queue: asyncio.Queue = asyncio.Queue()
            send = lambda msg: loop.call_soon_threadsafe(queue.put_nowait, msg)
            worker = loop.run_in_executor(None, safe_generation, req, send)
            while True:
                msg = await queue.get()
                await ws.send_json(msg)
                if msg["type"] in ("done", "error"):
                    break
            await worker
    except WebSocketDisconnect:
        pass


def main() -> None:
    global mj
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default="checkpoints/mojidiff.pt")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()
    print("loading model ...")
    mj = MojiDiff(args.checkpoint)
    mj([""], steps=2)                                          # warm-up so the first real click is fast
    dist = Path(__file__).parent / "web" / "dist"
    if dist.exists():
        app.mount("/", StaticFiles(directory=dist, html=True), name="web")
    else:
        print("web/dist not found: build the UI with  cd web && pnpm build")
    print(f"MojiDiff ready on http://localhost:{args.port}  ({mj.device})")
    uvicorn.run(app, host="127.0.0.1", port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
