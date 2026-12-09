"""Write a detailed visual description of every emoji with a small vision-language model (Qwen3-VL).

The official names ("cat face") tell the diffusion model WHAT an emoji is; these descriptions
("orange cartoon cat face with whiskers and wide eyes") teach it the PARTS, so it can combine them.

    uv run recaption.py --test 20      # print 20 random examples, save nothing
    uv run recaption.py                # caption everything -> data/processed/captions.json (resumable)
"""
import argparse
import json
import os
import random
from pathlib import Path

import torch
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

MODEL = "Qwen/Qwen3-VL-2B-Instruct"
PROCESSED = Path("data/processed")
OUT = PROCESSED / "captions.json"
PROMPT = ('This emoji is "{name}". Describe what it looks like in one sentence of at most 25 words: '
          "the objects, their colours and shapes, and any facial expression. "
          "Do not mention emoji, art style, or the background.")


def save(captions: dict) -> None:
    tmp = OUT.with_suffix(".tmp")
    tmp.write_text(json.dumps(captions, ensure_ascii=False, indent=0), encoding="utf-8")
    os.replace(tmp, OUT)                     # atomic: a crash mid-write never corrupts the file


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--test", type=int, help="caption N random emojis and print them, without saving")
    ap.add_argument("--batch", type=int, default=16)
    args = ap.parse_args()

    records = json.loads((PROCESSED / "meta.json").read_text(encoding="utf-8"))
    done = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() and not args.test else {}
    if args.test:
        todo = random.Random(0).sample(range(len(records)), args.test)
    else:
        todo = [i for i, r in enumerate(records) if r["file"] not in done]
    print(f"{len(done)} already captioned, {len(todo)} to go")

    processor = AutoProcessor.from_pretrained(MODEL)
    processor.tokenizer.padding_side = "left"    # batched generation needs prompts aligned on the right
    model = AutoModelForImageTextToText.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda")

    for s in tqdm(range(0, len(todo), args.batch)):
        idx = todo[s:s + args.batch]
        messages = [[{"role": "user", "content": [
            {"type": "image", "image": Image.open(PROCESSED / "images" / records[i]["file"]).convert("RGB")},
            {"type": "text", "text": PROMPT.format(name=records[i]["name"])},
        ]}] for i in idx]
        inputs = processor.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                               return_dict=True, return_tensors="pt", padding=True).to(model.device)
        out = model.generate(**inputs, max_new_tokens=60, do_sample=False)
        texts = processor.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for i, text in zip(idx, texts):
            text = " ".join(text.split())
            if args.test:
                print(f"[{records[i]['style']}] {records[i]['name']}\n    -> {text}")
            else:
                done[records[i]["file"]] = text
        if not args.test:
            save(done)


if __name__ == "__main__":
    main()
