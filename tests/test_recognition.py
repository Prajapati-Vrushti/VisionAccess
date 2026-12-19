import hashlib
import json
import unittest

import numpy as np
from PIL import Image

from processing import apply_kmeans
from recognition import WEIGHTS, THRESHOLD, prepare, probabilities, recognize

DOCS = WEIGHTS.parent / "docs"


class RecognitionTests(unittest.TestCase):
    def test_export(self):
        report = json.loads((DOCS / "metrics.json").read_text())
        self.assertEqual(report["sha256"], hashlib.sha256(WEIGHTS.read_bytes()).hexdigest())
        self.assertEqual(report["threshold"], THRESHOLD)
        with np.load(WEIGHTS, allow_pickle=False) as weights:
            self.assertEqual(sum(a.size for a in weights.values()), report["parameters"])

    def test_held_out_results(self):
        for seed, top, expected in [(330007, 7, 7), (330001, 2, None), (330010, 10, None),
                                    (330072, 0, 0), (330100, 2, 2)]:
            with Image.open(DOCS / f"test-{seed}.png") as image:
                mask = apply_kmeans(image)
            with np.load(WEIGHTS, allow_pickle=False) as weights:
                scores = probabilities(prepare(mask), weights)
            self.assertEqual(int(scores.argmax()), top)
            self.assertAlmostEqual(float(scores.sum()), 1, places=5)
            result = recognize(mask)
            self.assertEqual(None if result is None else result[0], expected)

    def test_crop_ignores_only_minor_distant_noise(self):
        clean = np.full((120, 120), 255, np.uint8)
        clean[30:90, 45:65] = 0
        noisy = clean.copy()
        noisy[3:6, 3:6] = 0
        np.testing.assert_array_equal(prepare(noisy), prepare(clean))

        # A nearby disconnected stroke or a second substantial shape must remain.
        nearby = clean.copy()
        nearby[24:27, 49:52] = 0
        self.assertFalse(np.array_equal(prepare(nearby), prepare(clean)))
        separate = clean.copy()
        separate[30:90, 90:100] = 0
        self.assertFalse(np.array_equal(prepare(separate), prepare(clean)))

    def test_blank(self):
        self.assertIsNone(recognize(Image.new("L", (64, 64), 255)))
