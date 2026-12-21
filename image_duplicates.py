"""Detect whether two image files show the same picture.

TMDB often stores one picture several times under different file names: once
plain, once with the title printed on it, or cropped and zoomed differently.
Comparing file names misses these copies, and CLIP similarity cannot tell them
apart either: two different scenes with the same characters and colour grading
score as high as two copies of one picture.

This check works on the pixels instead. Both images are shrunk to 128 px wide
in greyscale. The central 60% of one image is then slid over the other at
several zoom levels, and at each position the two patches are compared with
normalised cross-correlation (1.0 = identical up to brightness and contrast).
Both directions are tried, so it does not matter which image is the crop. The
score is the best match found.

The threshold was set by scoring each query image against up to six backdrops
of its movie (190 pairs) and checking the high scorers by eye. Copies scored
0.83-1.00; the lowest were copies with a large title printed over the picture.
Different pictures scored up to 0.81. The two ranges nearly touch, so
SAME_PICTURE_THRESHOLD is set at the low end, 0.83: wrongly rejecting a
different picture only means the next backdrop is used, while missing a copy
would let a query find itself. The check is a filter, not a guarantee, so the
final query/backdrop pairs were also reviewed by eye.
"""
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from PIL import Image

SAME_PICTURE_THRESHOLD = 0.83
WIDTH = 128
CENTER_FRACTION = 0.6
ZOOMS = (0.6, 0.7, 0.8, 0.9, 1.0, 1.1, 1.25, 1.4, 1.6)
# Patches flatter than this (std in grey levels) would make the correlation
# divide by almost zero, so their spread is treated as at least this much.
MIN_STD = 4.0


def _grey(path) -> np.ndarray:
    with Image.open(path) as image:
        image = image.convert("L")
        height = max(1, round(WIDTH * image.height / image.width))
        return np.asarray(image.resize((WIDTH, height), Image.BILINEAR), dtype=np.float64)


def _center(array: np.ndarray, fraction: float) -> np.ndarray:
    height, width = array.shape
    crop_h, crop_w = round(height * fraction), round(width * fraction)
    top, left = (height - crop_h) // 2, (width - crop_w) // 2
    return array[top:top + crop_h, left:left + crop_w]


def _zoom(array: np.ndarray, factor: float) -> np.ndarray:
    height, width = array.shape
    size = (max(1, round(width * factor)), max(1, round(height * factor)))
    image = Image.fromarray(array.astype(np.float32), mode="F")
    return np.asarray(image.resize(size, Image.BILINEAR), dtype=np.float64)


def _best_correlation(template: np.ndarray, image: np.ndarray) -> float:
    """Highest normalised cross-correlation of template at any position in image."""
    t_h, t_w = template.shape
    if t_h > image.shape[0] or t_w > image.shape[1]:
        return -1.0
    count = t_h * t_w
    centred = template - template.mean()
    t_norm = max(np.linalg.norm(centred), MIN_STD * np.sqrt(count))

    windows = sliding_window_view(image, (t_h, t_w))
    # The template has zero mean, so the window mean drops out of the product.
    products = np.einsum("ijkl,kl->ij", windows, centred)
    sums = windows.sum(axis=(2, 3))
    sq_sums = (windows * windows).sum(axis=(2, 3))
    w_var = np.maximum(sq_sums - sums * sums / count, MIN_STD ** 2 * count)
    return float((products / (np.sqrt(w_var) * t_norm)).max())


def same_picture_score(path_a, path_b) -> float:
    """Return how closely the two images match as one picture (up to 1.0)."""
    a, b = _grey(path_a), _grey(path_b)
    best = -1.0
    for source, other in ((a, b), (b, a)):
        center = _center(source, CENTER_FRACTION)
        for factor in ZOOMS:
            best = max(best, _best_correlation(_zoom(center, factor), other))
    return best


def is_same_picture(path_a, path_b, threshold: float = SAME_PICTURE_THRESHOLD) -> bool:
    return same_picture_score(path_a, path_b) >= threshold
