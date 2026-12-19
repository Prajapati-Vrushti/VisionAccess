from io import BytesIO
from pathlib import Path
import unittest
import tomllib

import numpy as np
from PIL import Image
from streamlit.testing.v1 import AppTest

from processing import FORMATS, MAX_BYTES, apply_kmeans, load_image, png_bytes, simulate_color_blindness

SAMPLES = Path(__file__).resolve().parents[1] / "samples"


class ProcessingTests(unittest.TestCase):
    def test_image_formats(self):
        extensions = ["jpg", "jpeg", "png", "webp", "bmp", "tif", "tiff", "gif"]
        if "avif" in FORMATS and "AVIF" in Image.SAVE:
            extensions.append("avif")
        for ext in extensions:
            with self.subTest(ext=ext):
                buf = BytesIO()
                Image.new("RGB", (24, 16), "red").save(buf, FORMATS[ext])
                image = load_image(buf.getvalue(), "sample." + ext.upper())
                self.assertEqual((image.mode, image.size), ("RGB", (24, 16)))
                self.assertGreater(image.getpixel((5, 5))[0], 220)

    def test_first_gif_frame(self):
        buf = BytesIO()
        Image.new("RGB", (12, 16), "red").save(buf, "GIF", save_all=True,
            append_images=[Image.new("RGB", (12, 16), "blue")])
        self.assertEqual(load_image(buf.getvalue(), "animated.gif").getpixel((0, 0)),
                         (255, 0, 0))

    def test_webp_alpha_and_orientation(self):
        buf = BytesIO()
        exif = Image.Exif()
        exif[274] = 6
        image = Image.new("RGBA", (20, 10), (0, 0, 0, 0))
        image.putpixel((0, 0), (255, 0, 0, 255))
        image.save(buf, "WEBP", exif=exif, lossless=True)
        data = buf.getvalue()
        clean = load_image(data, "image.webp")
        self.assertEqual(clean.size, (10, 20))
        self.assertEqual(clean.getpixel((9, 0)), (255, 0, 0))
        self.assertEqual(clean.getpixel((0, 0)), (255, 255, 255))
        self.assertFalse(clean.info)
        with self.assertRaises(ValueError):
            load_image(data[:len(data)//2], "broken.webp")

    def test_invalid_uploads(self):
        png = (SAMPLES / "dots-7.png").read_bytes()
        for data, name in [(b"", "a.png"), (b"bad", "a.jpg"), (png, "a.jpg"),
                           (png, "a.gif"), (png[:200], "a.png"),
                           (b"%PDF-1.7", "a.webp"), (png, "a.pdf"),
                           (b"x" * (MAX_BYTES + 1), "a.png"),
                           (png_bytes(Image.new("1", (4000, 3001))), "large.png")]:
            with self.subTest(name=name), self.assertRaises(ValueError):
                load_image(data, name)

    def test_animation(self):
        buf = BytesIO()
        Image.new("RGB", (10, 10)).save(buf, "PNG", save_all=True,
            append_images=[Image.new("RGB", (10, 10), "red")])
        with self.assertRaises(ValueError):
            load_image(buf.getvalue(), "animated.png")

    def test_clean_resize(self):
        image = Image.new("RGBA", (2560, 1280), (255, 0, 0, 0))
        image.info["exif"] = Image.Exif().tobytes()
        clean = load_image(png_bytes(image), "../example.PNG")
        self.assertEqual(clean.size, (1280, 640))
        self.assertEqual(clean.getpixel((0, 0)), (255, 255, 255))
        self.assertFalse(clean.info)
        for ext in ("jpg", "JPEG"):
            self.assertEqual(load_image((SAMPLES / "swatches.jpg").read_bytes(),
                                        "test." + ext).size, (720, 440))

    def test_reference_primaries_and_gray(self):
        expected = {
            "Protanopia": [[109, 95, 0], [255, 229, 0], [0, 89, 255]],
            "Deuteranopia": [[163, 144, 0], [239, 214, 58], [0, 61, 251]],
            "Tritanopia": [[255, 0, 15], [0, 247, 217], [0, 107, 150]],
            "Achromatopsia": [[127]*3, [220]*3, [76]*3],
        }
        rgb = Image.fromarray(np.array([[[255,0,0], [0,255,0], [0,0,255], [128]*3]], np.uint8))
        for condition, colors in expected.items():
            output = simulate_color_blindness(rgb, condition)
            np.testing.assert_allclose(np.asarray(output)[0], colors + [[128]*3], atol=1)

    def test_masks(self):
        for number in ("7", "23"):
            with Image.open(SAMPLES / f"dots-{number}.png") as im:
                mask = apply_kmeans(im)
                self.assertEqual(png_bytes(mask), png_bytes(apply_kmeans(im)))
                # Both synthetic palettes use the redder dots as foreground.
                rgb = np.asarray(im).astype(int)
                target = rgb[..., 0] - rgb[..., 1] > 40
                others = rgb[..., 0] < rgb[..., 1]
                black = np.asarray(mask) == 0
                self.assertGreater(black[target].mean(), .95)
                self.assertLess(black[others].mean(), .05)
        for color in ("white", "red"):
            self.assertIsNone(apply_kmeans(Image.new("RGB", (100, 100), color)))


class StudioTests(unittest.TestCase):
    def test_private_defaults(self):
        config = tomllib.loads((SAMPLES.parent / ".streamlit/config.toml").read_text())
        self.assertEqual(config["server"]["address"], "127.0.0.1")
        self.assertTrue(config["server"]["enableCORS"])
        self.assertTrue(config["server"]["enableXsrfProtection"])
        self.assertFalse(config["browser"]["gatherUsageStats"])
        self.assertEqual(config["server"]["maxUploadSize"] * 1024**2, MAX_BYTES)
        self.assertEqual(config["client"]["showErrorDetails"], "none")

    def test_reselect_feature(self):
        app = AppTest.from_file("app.py", default_timeout=15).run()
        app.button[0].click().run()
        for option, action in [("Color-Vision Simulation", "Generate"),
                               ("Hidden Number Detection", "Detect Number")]:
            app.segmented_control[0].select(option).run()
            app.segmented_control[0].unselect(option).run()
            self.assertEqual(app.button[1].label, action)
            self.assertFalse(app.exception)

    def test_workflow(self):
        app = AppTest.from_file("app.py", default_timeout=15).run()
        app.button[0].click().run()
        self.assertTrue(app.button[1].disabled)
        app.file_uploader[0].upload("bad.png", b"x", "image/png").run()
        self.assertTrue(app.error)
        app.file_uploader[0].clear().run()
        buf = BytesIO()
        with Image.open(SAMPLES / "dots-7.png") as plate:
            plate.save(buf, "WEBP", lossless=True)
        data = buf.getvalue()
        app.file_uploader[0].upload("plate.webp", data, "image/webp").run()
        app.button[1].click().run()
        self.assertEqual(len(app.get("download_button")), 1)
        app.selectbox[0].select("Tritanopia").run()
        self.assertFalse(app.get("download_button"))
        app.segmented_control[0].select("Hidden Number Detection").run()
        app.file_uploader[0].upload("plate.webp", data, "image/webp").run()
        app.button[1].click().run()
        self.assertEqual(app.header[0].value, "AI Detected Number: 7")
        self.assertTrue(any("Model Score:" in m.value and "%" in m.value
                            for m in app.markdown))
        app.file_uploader[0].clear().run()
        low_score = (SAMPLES.parent / "docs/test-330001.png").read_bytes()
        app.file_uploader[0].upload("uncertain.png", low_score, "image/png").run()
        app.button[1].click().run()
        self.assertFalse(app.header)
        self.assertTrue(any(m.value == "Number not confidently recognized." for m in app.markdown))
        self.assertEqual(len(app.get("download_button")), 1)
        app.file_uploader[0].clear().run()
        app.file_uploader[0].upload("pair.png", (SAMPLES / "dots-23.png").read_bytes(), "image/png").run()
        app.button[1].click().run()
        self.assertTrue(any("Number not confidently recognized." in m.value for m in app.markdown))
        self.assertEqual(len(app.get("download_button")), 1)
        app.file_uploader[0].clear().run()
        self.assertFalse(app.get("download_button"))
        app.button[0].click().run()
        self.assertEqual(app.button[0].label, "Get Started")
        self.assertFalse(app.exception)
