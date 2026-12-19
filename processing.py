"""Local image processing adapted from ColorVision-Enhancer (see LICENSE)."""
from io import BytesIO
import warnings

import cv2
import numpy as np
from PIL import Image, ImageOps
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

cv2.setNumThreads(1)

try:
    from pillow_heif import register_heif_opener
except (ImportError, OSError):
    pass  # Optional native decoder. The other formats remain available.
else:
    register_heif_opener()

MAX_BYTES = 8 * 1024**2
MAX_PIXELS = 12_000_000

# Never pass arbitrary extensions to Pillow or enable document readers.
_ALLOWED = ("jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif", "gif", "avif", "heic", "heif")
_registered = Image.registered_extensions()
FORMATS = {ext: _registered["." + ext] for ext in _ALLOWED
           if _registered.get("." + ext) in Image.OPEN}

# Some Pillow builds register AVIF even when libavif has no AV1 decoder.
if "avif" in FORMATS and Image.OPEN["AVIF"][0].__module__ == "PIL.AvifImagePlugin":
    from PIL import AvifImagePlugin

    if not AvifImagePlugin.SUPPORTED or not any(
        AvifImagePlugin._avif.decoder_codec_available(codec)
        for codec in ("dav1d", "aom", "libgav1")
    ):
        FORMATS.pop("avif")


def load_image(data, name):
    """Use only the suffix as a decoder hint. Return a metadata-free RGB preview."""
    if len(data) > MAX_BYTES:
        raise ValueError("Choose an image up to 8 MB.")
    fmt = FORMATS.get(name.rpartition(".")[2].lower()) if "." in name else None
    if not fmt:
        raise ValueError("Unsupported image format. Try a PNG or JPEG.")
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            with Image.open(BytesIO(data), formats=[fmt]) as probe:
                if probe.format != fmt:
                    raise ValueError
                if probe.width * probe.height > MAX_PIXELS or max(probe.size) > 12000:
                    raise Image.DecompressionBombError
                if fmt != "GIF" and getattr(probe, "is_animated", False):
                    raise ValueError
                probe.verify()

            # Reopen after verification. Pillow starts at frame zero, including GIF.
            with Image.open(BytesIO(data), formats=[fmt]) as source:
                source.load()
                source.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
                oriented = ImageOps.exif_transpose(source).convert("RGBA")
                clean = Image.new("RGB", oriented.size, "white")
                clean.paste(oriented, mask=oriented.getchannel("A"))
                return clean
    except (Image.DecompressionBombWarning, Image.DecompressionBombError) as exc:
        raise ValueError("Choose an image up to 12 megapixels and 12,000 pixels per side.") from exc
    except Exception as exc:
        raise ValueError("Cannot read this image. Check the file and its extension, "
                         "or try a still PNG or JPEG.") from exc


def png_bytes(image):
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


# Machado, Oliveira & Fernandes (2009), severity 1.0, linear RGB.
MATRICES = {
    "Protanopia": [[.152286, 1.052583, -.204868],
                   [.114503, .786281, .099216],
                   [-.003882, -.048116, 1.051998]],
    "Deuteranopia": [[.367322, .860646, -.227968],
                     [.280085, .672501, .047413],
                     [-.011820, .042940, .968881]],
    "Tritanopia": [[1.255528, -.076749, -.178779],
                   [-.078411, .930809, .147602],
                   [.004733, .691367, .303900]],
    # Linear sRGB relative luminance, repeated across all channels.
    "Achromatopsia": [[.2126, .7152, .0722]] * 3,
}


def simulate_color_blindness(image, condition):
    rgb = np.asarray(image, dtype=np.float32) / 255
    linear = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4)
    transformed = cv2.transform(linear, np.asarray(MATRICES[condition], np.float32))
    np.clip(transformed, 0, 1, out=transformed)
    srgb = np.where(transformed <= .0031308, 12.92 * transformed,
                    1.055 * transformed ** (1 / 2.4) - .055)
    return Image.fromarray(np.rint(srgb * 255).astype(np.uint8))


def apply_kmeans(image):
    """Highlight the smaller chromatic group, or return None for weak separation."""
    small = image.copy()
    small.thumbnail((768, 768))
    lab = cv2.cvtColor(np.asarray(small), cv2.COLOR_RGB2LAB)
    chroma = lab[:, :, 1:].astype(np.float32) - 128
    colored = np.linalg.norm(chroma, axis=2) >= 12
    pixels = chroma[colored]
    if len(pixels) < 100:
        return None
    # Fit a bounded sample, then label all colored pixels at preview resolution.
    sample = pixels[np.linspace(0, len(pixels) - 1, min(len(pixels), 10000), dtype=int)]
    if np.linalg.norm(np.ptp(sample, axis=0)) < 15:
        return None
    with threadpool_limits(limits=1):
        model = KMeans(n_clusters=2, random_state=42, n_init=3, max_iter=40).fit(sample)
        labels = model.predict(pixels)
    a, b = model.cluster_centers_
    counts = np.bincount(labels, minlength=2)
    if np.linalg.norm(a - b) < 15 or counts.min() < .025 * len(labels):
        return None
    mask = np.zeros(colored.shape, np.uint8)
    mask[colored] = (labels == counts.argmin()).astype(np.uint8) * 255
    radius = max(1, round(min(mask.shape) / 100))
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius+1, 2*radius+1))
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    return Image.fromarray(255 - cv2.medianBlur(joined, 3))
