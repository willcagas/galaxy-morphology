"""Build the galaxy quiz page (galaxy-morphology.vercel.app).

    python build.py                  # site/index.html from template.html + data.json
    python build.py --images DIR     # also rebuild site/img from the 224px originals

DIR needs <id>.jpg for every galaxy in data.json. The 320 test images live in
../experiments/eval-320/images, which is not committed (see the README).

data.json has one row per galaxy:
    id    hashed id from the frozen 320-galaxy test manifest
    src   Galaxy Zoo 2 asset id
    t     true class, A-H
    q, b  trained / untrained Qwen3.5-4B answer
    g, o, a   Gemini 4 Carbon, Claude Opus 5.5, GPT-6 Astra answer
    qp, bp    trained / untrained Qwen probabilities over A-H
"""
import argparse
import json
import pathlib
import shutil

HERE = pathlib.Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=pathlib.Path)
    ap.add_argument("--quality", type=int, default=90, help="webp quality for the upscaled images")
    args = ap.parse_args()

    rows = json.loads((HERE / "data.json").read_text())
    site = HERE / "site"
    site.mkdir(exist_ok=True)
    data = json.dumps(rows, separators=(",", ":"))
    (site / "index.html").write_text((HERE / "template.html").read_text().replace("__DATA__", data))
    print(f"site/index.html: {len(rows)} galaxies")

    if args.images:
        import cv2
        from enhance import enhance

        hd, raw = site / "img" / "hd", site / "img" / "raw"
        hd.mkdir(parents=True, exist_ok=True)
        raw.mkdir(parents=True, exist_ok=True)
        for r in rows:
            src = args.images / f"{r['id']}.jpg"
            shutil.copyfile(src, raw / src.name)
            out = enhance(cv2.imread(str(src)))
            cv2.imwrite(str(hd / f"{r['id']}.webp"), out, [cv2.IMWRITE_WEBP_QUALITY, args.quality])
        print(f"site/img: {len(rows)} raw + {len(rows)} upscaled")


if __name__ == "__main__":
    main()
