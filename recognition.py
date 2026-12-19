"""CPU inference using numeric weights only. No framework or model downloads."""
from pathlib import Path

import cv2
import numpy as np

WEIGHTS = Path(__file__).with_name("digit_cnn.npz")
THRESHOLD = 0.90
REJECT = 10


def prepare(mask):
    """Center the dark foreground in a 32-square canvas, preserving aspect."""
    ink = 255 - np.asarray(mask, dtype=np.uint8)
    x, y, w, h = cv2.boundingRect(ink)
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
