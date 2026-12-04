"""Render the X thread figures: src/<name>.html -> out/<name>.png|jpg

    pip install playwright && playwright install chromium
    python render.py              # every figure
    python render.py post5_how    # one figure

Needs the Inter and Jost fonts installed locally (Google Fonts). The galaxy
thumbnails are read from ../fieldtest/site/img, so build that first.
out/post9_try_it.png is a cropped screenshot of the field test page, not a
rendered figure.
"""
import asyncio
import pathlib
import sys

from playwright.async_api import async_playwright

HERE = pathlib.Path(__file__).resolve().parent

# name: (width, height, device scale, format)
FIGURES = {
    "post1_main": (1600, 900, 2, "jpeg"),
    "post2_why_hard": (1600, 900, 1, "png"),
    "post3_benchmark": (1600, 900, 1, "png"),
    "post4_by_shape": (1600, 1000, 1, "png"),
    "post5_how": (1600, 900, 1, "png"),
    "post6_training": (1600, 900, 2, "png"),
    "post7_confidence": (1600, 900, 2, "png"),
}


async def main(names):
    async with async_playwright() as p:
        browser = await p.chromium.launch()
        for name in names:
            w, h, scale, fmt = FIGURES[name]
            page = await browser.new_page(viewport={"width": w, "height": h}, device_scale_factor=scale)
            await page.goto((HERE / "src" / f"{name}.html").as_uri())
            await page.wait_for_timeout(600)
            out = HERE / "out" / f"{name}.{'jpg' if fmt == 'jpeg' else 'png'}"
            opts = {"quality": 92} if fmt == "jpeg" else {}
            await page.screenshot(path=str(out), type=fmt, **opts)
            await page.close()
            print(out.relative_to(HERE))
        await browser.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:] or list(FIGURES)))
