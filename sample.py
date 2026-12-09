"""Generate emojis from the command line.

  uv run sample.py "cat on fire" --n 4 --seed 7 --guidance 5 --steps 40 --style "fluent 3d"
  uv run sample.py --menu          interactive menu (no web browser needed)
"""
import argparse
import time
from pathlib import Path

from pipeline import MojiDiff, labelled_grid

STYLES = ["any", "openmoji", "twemoji", "noto", "noto 3d", "fluent flat", "fluent 3d"]


def build_prompt(text: str, style: str) -> str:
    """Add the style tag the model was trained with, e.g. 'ghost' + 'noto 3d' -> 'ghost, noto 3d style'."""
    text = " ".join(text.strip().split())            # tidy spaces
    return text if style == "any" else f"{text}, {style} style"


def validate(steps, guidance, seed, n) -> list[str]:
    """Return a list of problems with the settings (empty list = all good)."""
    problems = []
    if not isinstance(steps, int) or not 1 <= steps <= 200:
        problems.append("steps must be a whole number from 1 to 200")
    if not isinstance(guidance, (int, float)) or not 0 <= guidance <= 20:
        problems.append("guidance must be a number from 0 to 20")
    if not isinstance(seed, int) or seed < 0:
        problems.append("seed must be a whole number, 0 or more")
    if not isinstance(n, int) or not 1 <= n <= 16:
        problems.append("n must be from 1 to 16")
    return problems


def run(mj: MojiDiff, text: str, style: str, n: int, seed: int, steps: int, guidance: float) -> Path:
    prompt = build_prompt(text, style)
    start = time.time()
    images = []
    for i in range(n):                                  # one seed per image, so each one is reproducible alone
        images += mj([prompt], seed=seed + i, steps=steps, guidance=guidance)
    out = Path("outputs") / f"{text.replace(' ', '_')[:40]}_s{seed}_g{guidance}.png"
    out.parent.mkdir(exist_ok=True)
    labelled_grid(images, [f"seed {seed + i}" for i in range(n)], cols=min(n, 4), tile=256).save(out)
    print(f"'{prompt}' -> {out}  ({time.time() - start:.1f} s)")
    return out


def ask_number(question: str, kind, default):
    """Keep asking until the user types a valid number (or presses Enter for the default)."""
    while True:
        answer = input(f"{question} [{default}]: ").strip()
        if answer == "":
            return default
        try:
            return kind(answer)
        except ValueError:
            print(f"  '{answer}' is not a valid {kind.__name__}, try again")


def menu(mj: MojiDiff) -> None:
    settings = {"style": "any", "n": 4, "seed": 0, "steps": 40, "guidance": 5.0}
    while True:
        print(f"\n1) Generate   2) Change settings   3) Exit      current: {settings}")
        choice = input("> ").strip()
        if choice == "1":
            text = input("prompt: ")
            if not text.strip():
                print("  empty prompt: generating a random emoji")
            run(mj, text, **settings)
        elif choice == "2":
            settings["style"] = input(f"style {STYLES} [{settings['style']}]: ").strip() or settings["style"]
            if settings["style"] not in STYLES:
                print("  unknown style, using 'any'")
                settings["style"] = "any"
            settings["n"] = ask_number("how many images", int, settings["n"])
            settings["seed"] = ask_number("seed", int, settings["seed"])
            settings["steps"] = ask_number("steps", int, settings["steps"])
            settings["guidance"] = ask_number("guidance", float, settings["guidance"])
            for problem in validate(settings["steps"], settings["guidance"], settings["seed"], settings["n"]):
                print("  !", problem)
        elif choice == "3":
            break
        else:
            print("  please type 1, 2 or 3")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("prompt", nargs="?", default="")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--guidance", type=float, default=5.0)
    ap.add_argument("--style", default="any", choices=STYLES)
    ap.add_argument("--checkpoint", default="checkpoints/mojidiff.pt")
    ap.add_argument("--menu", action="store_true")
    args = ap.parse_args()
    problems = validate(args.steps, args.guidance, args.seed, args.n)
    if problems:
        ap.error("; ".join(problems))
    try:
        mj = MojiDiff(args.checkpoint)
    except FileNotFoundError as err:
        raise SystemExit(str(err))
    if args.menu:
        menu(mj)
    else:
        run(mj, args.prompt, args.style, args.n, args.seed, args.steps, args.guidance)


if __name__ == "__main__":
    main()
