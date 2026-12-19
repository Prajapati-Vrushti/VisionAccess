"""Optional offline training. Run explicitly with Python 3.11 and PyTorch."""
import os
for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
            "MKL_NUM_THREADS", "LOKY_MAX_CPU_COUNT"):
    os.environ[key] = "1"

import hashlib
import json
from pathlib import Path
import resource
import sys
import time

import cv2
import numpy as np
from PIL import Image
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from processing import apply_kmeans
from recognition import prepare, probabilities, REJECT, THRESHOLD

ROOT = Path(__file__).parent
# Font families and random streams are assigned before synthesis.
SPLITS = {
    "train": (160, [cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX,
                    cv2.FONT_HERSHEY_COMPLEX, cv2.FONT_HERSHEY_TRIPLEX], 110000),
    "validation": (30, [cv2.FONT_HERSHEY_PLAIN], 220000),
    "test": (40, [cv2.FONT_HERSHEY_COMPLEX_SMALL], 330000),
}
PALETTES = [((134, 174, 105), (220, 106, 76)), ((70, 142, 190), (228, 164, 68)),
            ((158, 97, 180), (79, 167, 122))]


def plate(label, seed, fonts):
    rng = np.random.default_rng(seed)
    font = int(rng.choice(fonts))
    text = str(label) if label != REJECT else str(rng.integers(10, 100))
    stencil = np.zeros((160, 160), np.uint8)
    height = rng.uniform(60, 84) if label != REJECT else rng.uniform(49, 65)
    scale = height / cv2.getTextSize(text, font, 1, 1)[0][1]
    thickness = int(rng.integers(7, 14))
    (w, h), _ = cv2.getTextSize(text, font, scale, thickness)
    cv2.putText(stencil, text, ((160-w)//2, (160+h)//2), font, scale, 255, thickness)
    affine = cv2.getRotationMatrix2D((80, 80), rng.uniform(-12, 12), 1)
    affine[:, 2] += rng.integers(-5, 6, 2)
    stencil = cv2.warpAffine(stencil, affine, (160, 160))
    step = int(rng.integers(5, 8))
    y, x = np.mgrid[4:157:step, 4:157:step]
    x += rng.integers(-1, 2, x.shape)
    y += rng.integers(-1, 2, y.shape)
    inside = (x-80)**2 + (y-80)**2 < 74**2
    x, y = x[inside], y[inside]
    palette = np.array(PALETTES[rng.integers(len(PALETTES))])
    if rng.random() < .5:
        palette = palette[::-1]
    colors = palette[(stencil[y, x] > 127).astype(int)] + rng.integers(-13, 14, (len(x), 1))
    image = np.full((160, 160, 3), 255, np.uint8)
    radii = rng.integers(2, step//2 + 1, len(x))
    for u, v, radius, color in zip(x, y, radii, colors.tolist()):
        cv2.circle(image, (int(u), int(v)), int(radius), color, -1)
    return Image.fromarray(image)


def peak_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024**2 if sys.platform == "darwin" else 1024)


def guard(start):
    if peak_mb() > 1250 or time.monotonic() - start > 180:
        raise RuntimeError("Resource limit reached. Stopping.")


def dataset(split, seen, start):
    count, fonts, base = SPLITS[split]
    inputs, labels = [], []
    for i in range(count * 11):
        if i % 50 == 0:
            guard(start)
        label = i % 11
        image = plate(label, base+i, fonts)
        mask = apply_kmeans(image)
        canvas = prepare(mask) if mask is not None else None
        if canvas is None:
            raise RuntimeError(f"Segmentation failed for {base+i}")
        for data in (image.tobytes(), canvas.tobytes()):
            digest = hashlib.sha256(data).digest()
            if digest in seen:
                raise RuntimeError("Duplicate image or preprocessed input")
            seen.add(digest)
        inputs.append(canvas)
        labels.append(label)
    print(split, len(labels), "unique images", flush=True)
    return torch.from_numpy(np.stack(inputs))[:, None], torch.tensor(labels)


@torch.no_grad()
def evaluate(net, data, split):
    x, y = data
    scores = torch.cat([net(batch).softmax(1) for batch in x.split(32)])
    confidence, pred = scores.max(1)
    digit = y != REJECT
    accepted = (pred != REJECT) & (confidence >= THRESHOLD)
    correct = pred == y
    examples = []
    for i in torch.where(digit & ~correct)[0].tolist()[:5]:
        examples.append(dict(seed=SPLITS[split][2]+i, actual=int(y[i]), top=int(pred[i]),
                             score=round(float(confidence[i]), 5), accepted=bool(accepted[i])))
    return dict(total=len(y), correct=int(correct.sum()), digits=int(digit.sum()),
                digit_correct=int((correct & digit).sum()), accepted_digits=int((accepted & digit).sum()),
                accepted_correct=int((accepted & correct).sum()),
                false_accept_pairs=int((accepted & ~digit).sum()), mistakes=examples)


def main():
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.manual_seed(512)
    start = time.monotonic()
    seen = set()
    x, y = dataset("train", seen, start)
    val = dataset("validation", seen, start)
    net = nn.Sequential(nn.Conv2d(1, 8, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Conv2d(8, 16, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                        nn.Flatten(), nn.Linear(16*8*8, 11))
    optimizer = torch.optim.Adam(net.parameters(), lr=.003)
    begin = time.monotonic()
    for epoch in range(10):
        for idx in torch.randperm(len(y)).split(32):
            guard(start)
            optimizer.zero_grad()
            loss = nn.functional.cross_entropy(net(x[idx]), y[idx])
            loss.backward()
            optimizer.step()
        print("Epoch", epoch+1, "peak MB", round(peak_mb()), flush=True)
    elapsed = time.monotonic() - begin
    net.eval()
    validation = evaluate(net, val, "validation")
    print(validation, flush=True)
    if validation["digit_correct"] < .8 * validation["digits"]:
        raise RuntimeError("Validation accuracy below 80%, no export")
    arrays = {key: value.numpy() for key, value in net.state_dict().items()}
    for sample in val[0][:32]:
        expected = net(sample[None]).softmax(1).detach().numpy()[0]
        np.testing.assert_allclose(probabilities(sample[0].numpy(), arrays), expected, atol=1e-5)
    test = dataset("test", seen, start)
    metrics = evaluate(net, test, "test")
    guard(start)
    output = ROOT / "digit_cnn.npz"
    np.savez(output, **arrays)
    report = dict(torch_version=str(torch.__version__), threads=1, epochs=10, threshold=THRESHOLD,
                  training_images=len(y), training_seconds=round(elapsed, 3),
                  total_seconds=round(time.monotonic()-start, 3), peak_mb=round(peak_mb(), 1),
                  parameters=sum(p.numel() for p in net.parameters()), bytes=output.stat().st_size,
                  sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
                  validation=validation, test=metrics)
    (ROOT / "docs" / "metrics.json").write_text(json.dumps(report, indent=2)+"\n")
    print(report)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
