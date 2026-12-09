"""Step 1 of MojiDiff: download five open emoji sets and turn them into one clean dataset.

Output (in data/processed/):
  images/00000.png ...  every emoji, 256x256, on a white background
  meta.json             one record per image: {"file", "key", "name", "keywords", "style"}
  preview.png           a random 8x8 grid to eyeball

Run:  uv run prepare_data.py
"""
import io
import json
import os
import random
import subprocess
import urllib.request
import zipfile
from pathlib import Path

from PIL import Image

RAW = Path("data/raw")
OUT = Path("data/processed")
SIZE = 256
SKIN_TONES = {"1f3fb", "1f3fc", "1f3fd", "1f3fe", "1f3ff"}

# Each git source: (folder, repo url, folders to fetch). Sparse checkout = only those folders.
GIT_SOURCES = [
    ("twemoji", "https://github.com/jdecked/twemoji.git", ["/assets/svg/"]),
    ("noto", "https://github.com/googlefonts/noto-emoji.git", ["/2D/png/512/", "/3D/png/512/"]),
    ("fluent", "https://github.com/microsoft/fluentui-emoji.git",
     ["/assets/*/metadata.json", "/assets/*/3D/", "/assets/*/Flat/",
      "/assets/*/Default/3D/", "/assets/*/Default/Flat/"]),
]
URL_SOURCES = {
    "openmoji/openmoji.json": "https://raw.githubusercontent.com/hfg-gmuend/openmoji/master/data/openmoji.json",
    "openmoji/color618.zip": "https://github.com/hfg-gmuend/openmoji/releases/latest/download/openmoji-618x618-color.zip",
    "cldr/annotations.json": "https://raw.githubusercontent.com/unicode-org/cldr-json/main/cldr-json/"
                             "cldr-annotations-full/annotations/en/annotations.json",
    "cldr/annotationsDerived.json": "https://raw.githubusercontent.com/unicode-org/cldr-json/main/cldr-json/"
                                    "cldr-annotations-derived-full/annotationsDerived/en/annotations.json",
}


# ---------------------------------------------------------------- download
def download() -> None:
    """Fetch every source that is not already on disk."""
    for name, url, folders in GIT_SOURCES:
        dest = RAW / name
        if not dest.exists():
            print(f"cloning {name} (only {folders}) ...")
            subprocess.run(["git", "clone", "-q", "--depth", "1", "--filter=blob:none", "--sparse", url, str(dest)], check=True)
            subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "--no-cone", *folders], check=True)
    for rel, url in URL_SOURCES.items():
        dest = RAW / rel
        if not dest.exists():
            print(f"downloading {rel} ...")
            dest.parent.mkdir(parents=True, exist_ok=True)
            urllib.request.urlretrieve(url, dest)
    if not (RAW / "openmoji/png").exists():
        zipfile.ZipFile(RAW / "openmoji/color618.zip").extractall(RAW / "openmoji/png")


# ---------------------------------------------------------------- keys
def make_key(codepoints: list[str]) -> str:
    """Turn a list of hex codepoints into one canonical key, e.g. ['1F602', 'FE0F'] -> '1f602'.

    FE0F is an invisible 'show as emoji' marker that some sets keep and others drop, so we drop it.
    """
    cleaned = []
    for cp in codepoints:
        cp = cp.lower().lstrip("0") or "0"
        if cp != "fe0f":
            cleaned.append(cp)
    return "-".join(cleaned)


def key_of_emoji(text: str) -> str:
    """Key of an emoji string, e.g. '😂' -> '1f602'."""
    return make_key([f"{ord(ch):x}" for ch in text])


def has_skin_tone(key: str) -> bool:
    """Skin-tone variants are near-duplicates of the base emoji, so we skip them."""
    return any(part in SKIN_TONES for part in key.split("-"))


# ---------------------------------------------------------------- captions
def load_names() -> dict[str, dict]:
    """Build key -> {"name": str, "keywords": list[str]} from Unicode CLDR (+ OpenMoji for its extras)."""
    names: dict[str, dict] = {}
    for file in ["annotations.json", "annotationsDerived.json"]:
        data = json.loads((RAW / "cldr" / file).read_text(encoding="utf-8"))
        table = data["annotations"]["annotations"] if "annotations" in data else data["annotationsDerived"]["annotations"]
        for emoji, info in table.items():
            name = info.get("tts", [""])[0]
            if name:
                names[key_of_emoji(emoji)] = {"name": name, "keywords": info.get("default", [])}

    # OpenMoji's own extras (e.g. brand-free icons) are not in Unicode, so take their names from openmoji.json.
    for entry in json.loads((RAW / "openmoji" / "openmoji.json").read_text(encoding="utf-8")):
        key = make_key(entry["hexcode"].split("-"))
        if entry.get("subgroups") == "brand":        # company logos: not ours to generate
            continue
        if key not in names and entry.get("annotation"):
            tags = [t.strip() for t in (entry.get("tags", "") + "," + entry.get("openmoji_tags", "")).split(",")]
            names[key] = {"name": entry["annotation"], "keywords": [t for t in tags if t]}
    return names


# ---------------------------------------------------------------- image loading
def to_white_square(img: Image.Image) -> Image.Image:
    """Composite onto white (transparent pixels would otherwise turn black), pad to square, resize to SIZE."""
    img = img.convert("RGBA")
    side = max(img.size)
    canvas = Image.new("RGBA", (side, side), (255, 255, 255, 255))
    canvas.alpha_composite(img, ((side - img.width) // 2, (side - img.height) // 2))
    return canvas.convert("RGB").resize((SIZE, SIZE), Image.LANCZOS)


def render_svg(path: Path) -> Image.Image:
    """Rasterise an SVG straight at SIZE x SIZE (sharper than rendering small and upscaling)."""
    import resvg_py
    png = resvg_py.svg_to_bytes(svg_path=str(path), width=SIZE, height=SIZE)
    return Image.open(io.BytesIO(bytes(png)))


def collect_files() -> list[tuple[str, str, object]]:
    """List every (style, key, loader) across all sets. loader() returns a PIL image."""
    items = []

    for p in (RAW / "twemoji/assets/svg").glob("*.svg"):
        items.append(("twemoji", make_key(p.stem.split("-")), lambda p=p: render_svg(p)))

    for style, folder in [("noto", "2D"), ("noto 3d", "3D")]:
        for p in (RAW / "noto" / folder / "png/512").glob("emoji_u*.png"):
            items.append((style, make_key(p.stem[len("emoji_u"):].split("_")), lambda p=p: Image.open(p)))

    for p in (RAW / "openmoji/png").rglob("*.png"):
        items.append(("openmoji", make_key(p.stem.split("-")), lambda p=p: Image.open(p)))

    for meta_path in (RAW / "fluent/assets").glob("*/metadata.json"):
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        unicode = meta.get("unicode", "")
        if not unicode:
            continue
        key = make_key(unicode.replace("-", " ").split())
        folder = meta_path.parent
        base = folder / "Default" if (folder / "Default").exists() else folder
        for style, sub, pattern in [("fluent 3d", "3D", "*.png"), ("fluent flat", "Flat", "*.svg")]:
            for p in (base / sub).glob(pattern):
                loader = (lambda p=p: Image.open(p)) if p.suffix == ".png" else (lambda p=p: render_svg(p))
                items.append((style, key, loader))
    return items


# ---------------------------------------------------------------- main
def build() -> None:
    names = load_names()
    items = collect_files()
    (OUT / "images").mkdir(parents=True, exist_ok=True)

    counts: dict[str, int] = {}
    skipped = {"skin tone": 0, "no name": 0, "broken file": 0}
    records = []
    for style, key, loader in items:
        if has_skin_tone(key):
            skipped["skin tone"] += 1
            continue
        if key not in names:
            skipped["no name"] += 1
            continue
        try:
            img = to_white_square(loader())
        except Exception as err:  # a handful of files in any big set are malformed; skip, don't crash
            print(f"  skip {style}/{key}: {err}")
            skipped["broken file"] += 1
            continue
        file = f"{len(records):05d}.png"
        img.save(OUT / "images" / file)
        records.append({"file": file, "key": key, "style": style, **names[key]})
        counts[style] = counts.get(style, 0) + 1
        if len(records) % 1000 == 0:
            print(f"  {len(records)} images ...")

    (OUT / "meta.json").write_text(json.dumps(records, ensure_ascii=False, indent=0), encoding="utf-8")
    print("images per style:", counts)
    print("skipped:", skipped)
    print("total:", len(records))
    save_preview(records)


def save_preview(records: list[dict], n: int = 8) -> None:
    """Random n x n grid so a human can check the data looks right."""
    picks = random.Random(0).sample(records, n * n)
    tile = 96
    grid = Image.new("RGB", (n * tile, n * tile), "white")
    for i, r in enumerate(picks):
        im = Image.open(OUT / "images" / r["file"]).resize((tile, tile), Image.LANCZOS)
        grid.paste(im, ((i % n) * tile, (i // n) * tile))
    grid.save(OUT / "preview.png")


if __name__ == "__main__":
    os.chdir(Path(__file__).parent)
    download()
    build()
