"""CPU inference using numeric weights only. No framework or model downloads."""
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).with_name("digit_cnn.npz")
THRESHOLD = 0.90
REJECT = 10


def _digit_bounds(ink):
    """Ignore distant flecks only when a single connected shape holds 99% of the ink."""
    bounds = cv2.boundingRect(ink)
    count, _, stats, _ = cv2.connectedComponentsWithStats(ink)
    if count <= 2:
        return bounds
    parts = stats[1:]
    x, y, w, h, area = parts[parts[:, cv2.CC_STAT_AREA].argmax()]
    if area < .99 * parts[:, cv2.CC_STAT_AREA].sum():
        return bounds  # Preserve broken strokes and possible multi-digit inputs.
    margin = max(w, h) * .2
    near = parts[(parts[:, 0] < x + w + margin) & (parts[:, 0] + parts[:, 2] > x - margin)
                 & (parts[:, 1] < y + h + margin) & (parts[:, 1] + parts[:, 3] > y - margin)]
    left, top = near[:, :2].min(axis=0)
    right, bottom = (near[:, :2] + near[:, 2:4]).max(axis=0)
    return left, top, right - left, bottom - top


def prepare(mask):
    """Center the dark foreground in a 32-square canvas, preserving aspect."""
    ink = 255 - np.asarray(mask, dtype=np.uint8)
    x, y, w, h = _digit_bounds(ink)
    if min(w, h) < 3:
        return None
    scale = 26 / max(w, h)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    crop = cv2.resize(ink[y:y+h, x:x+w], (width, height), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((32, 32), np.float32)
    i, j = (32-height)//2, (32-width)//2
    canvas[i:i+height, j:j+width] = crop / 255
    return canvas


def probabilities(canvas, weights):
    """Reproduce PyTorch cross-correlation, ReLU, 2x2 max pooling and dense layer."""
    z = canvas[None]
    for layer in ("0", "3"):
        kernels = weights[layer + ".weight"]
        bias = weights[layer + ".bias"]
        padded = np.pad(z, ((0, 0), (1, 1), (1, 1)))
        windows = np.lib.stride_tricks.sliding_window_view(padded, (3, 3), axis=(1, 2))
        z = np.einsum("cijuv,ocuv->oij", windows, kernels) + bias[:, None, None]
        channels, h, w = z.shape
        z = np.maximum(z, 0).reshape(channels, h//2, 2, w//2, 2).max(axis=(2, 4))
    logits = weights["7.weight"] @ z.ravel() + weights["7.bias"]
    scores = np.exp(logits - logits.max())
    return scores / scores.sum()


def recognize(mask):
    canvas = prepare(mask)
    if canvas is None:
        return None
    with np.load(WEIGHTS, allow_pickle=False) as weights:
        scores = probabilities(canvas, weights)
    digit = int(scores.argmax())
    score = float(scores[digit])
    if digit == REJECT or score < THRESHOLD:
        return None
    return digit, score
