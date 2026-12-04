"""Display upscale for the 224px SDSS cutouts used in the field test.

The models saw the raw 224x224 JPEGs. This is only for showing them to people:
the JPEG colour speckle is smoothed out of the chroma channels, luma gets a light
edge-preserving deblock, then a Lanczos 4x upscale, a soft black point on the sky
and a mild unsharp mask. Galaxy structure is left alone on purpose; learned
super-resolution (EDSR) and NL-means both smeared real arms and bars.
"""
import cv2
import numpy as np


def enhance(img, scale=4):
    ycc = cv2.cvtColor(img, cv2.COLOR_BGR2YCrCb).astype(np.float32)
    Y, Cr, Cb = cv2.split(ycc)
    Yd = cv2.bilateralFilter(Y, 5, 6, 2.0)
    Cr = cv2.GaussianBlur(Cr, (0, 0), 1.6)
    Cb = cv2.GaussianBlur(Cb, (0, 0), 1.6)

    n = img.shape[0] * scale
    Yu = cv2.resize(Yd, (n, n), interpolation=cv2.INTER_LANCZOS4)
    Cru = cv2.resize(Cr, (n, n), interpolation=cv2.INTER_CUBIC)
    Cbu = cv2.resize(Cb, (n, n), interpolation=cv2.INTER_CUBIC)

    # softplus knee instead of a hard black point, so faint outskirts survive
    bp, knee = 14.0, 10.0
    Ys = knee * np.log1p(np.exp((Yu - bp) / knee))

    blur = cv2.GaussianBlur(Ys, (0, 0), 3.0)
    Ys = Ys + 0.45 * (Ys - blur)

    # fade chroma to grey in dark sky, where it is all noise
    w = np.clip((Ys - 6) / 30.0, 0, 1)
    Cru = 128 + (Cru - 128) * w * 1.08
    Cbu = 128 + (Cbu - 128) * w * 1.08

    out = cv2.merge([np.clip(Ys, 0, 255), np.clip(Cru, 0, 255), np.clip(Cbu, 0, 255)]).astype(np.uint8)
    return cv2.cvtColor(out, cv2.COLOR_YCrCb2BGR)
