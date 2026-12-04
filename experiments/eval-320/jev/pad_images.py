"""Prepare Jev's native 280×280 lossless inputs from the frozen 224×224 galaxy photos."""
import hashlib
import io
import json
import os
from pathlib import Path

from PIL import Image, ImageOps

HERE = Path(__file__).resolve().parent
PANEL = HERE.parent
MANIFEST_SHA256 = "d1e89eb03f764664431675779995a8784ba8c47f12ee79d71f9608cb3b57818a"
HARNESS_SHA256 = "40fe707c330645bd41098fffd101777abbf61ff2e2ce53b302b4afdb1627f432"
CHOICE_SHA256 = "d0c3c677c375cc59aa838396f0150f94bdaa1ab411bb33756ace794a1bc418c8"

def digest(raw):
    return hashlib.sha256(raw).hexdigest()

def store(path, raw):
    if path.exists():
        if path.read_bytes() != raw:
            raise ValueError(f"Existing file differs from frozen value: {path.name}")
        return
    temp = path.with_suffix(path.suffix + f".{os.getpid()}.tmp")
    try:
        temp.write_bytes(raw)
        os.replace(temp, path)
    finally:
        temp.unlink(missing_ok=True)

def freeze(row):
    key = row["id"]
    if set(row) != {"id", "image", "sha256", "pixels_sha256"} or row["image"] != f"images/{key}.jpg":
        raise ValueError(f"Unexpected blind record fields: {key}")
    raw = (PANEL / row["image"]).read_bytes()
    if digest(raw) != row["sha256"]:
        raise ValueError(f"Source JPEG differs: {key}")
    with Image.open(io.BytesIO(raw)) as opened:
        original = opened.convert("RGB")
    pixels = original.tobytes()
    if original.size != (224, 224) or digest(pixels) != row["pixels_sha256"]:
        raise ValueError(f"Source pixels differ: {key}")
    padded = ImageOps.expand(original, border=28, fill=(0, 0, 0))
    out = io.BytesIO()
    padded.save(out, format="PNG", compress_level=6)
    png = out.getvalue()
    with Image.open(io.BytesIO(png)) as check:
        if (check.size != (280, 280) or check.mode != "RGB" or check.crop((28, 28, 252, 252)).tobytes() != pixels
                or check.tobytes() != padded.tobytes()):
            raise ValueError(f"Lossless crop round trip failed: {key}")
        for box in ((0,0,280,28),(0,252,280,280),(0,28,28,252),(252,28,280,252)):
            if check.crop(box).getbbox():
                raise ValueError(f"Border not black: {key}")
    rel = f"padded/{key}.png"
    store(HERE / rel, png)
    return {"id": key, "image": rel, "sha256": digest(png), "pixels_sha256": digest(padded.tobytes()),
            "source_sha256": row["sha256"], "source_pixels_sha256": row["pixels_sha256"]}

def main():
    manifest = (PANEL / "inputs.jsonl").read_bytes()
    if (digest(manifest) != MANIFEST_SHA256 or digest((PANEL.parent/"runner/harness.py").read_bytes()) != HARNESS_SHA256
            or digest((PANEL.parent/"official-check/blind.py").read_bytes()) != CHOICE_SHA256):
        raise ValueError("Frozen input manifest or prompt changed")
    rows = [json.loads(line) for line in manifest.splitlines()]
    if len(rows) != 320 or len({row["id"] for row in rows}) != 320:
        raise ValueError("Expected 320 unique frozen galaxies")
    (HERE / "padded").mkdir(exist_ok=True)
    prepared = [freeze(row) for row in rows]
    if len({row["pixels_sha256"] for row in prepared}) != 320:
        raise ValueError("Duplicate padded pixels")
    raw = b"".join((json.dumps(row, sort_keys=True) + "\n").encode() for row in prepared)
    store(HERE / "padded-manifest.jsonl", raw)
    print(f"{len(prepared)}/320 images verified. Padded manifest SHA-256 {digest(raw)}.")

if __name__ == "__main__":
    main()
