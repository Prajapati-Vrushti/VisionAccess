# VisionAccess — AI Color Accessibility Studio

Explore how a color-coded graphic might look under four color-vision conditions. For colored-dot patterns, isolate a contrasting group of dots and inspect the shape it forms.

**Current status** — Simulation and K-Means enhancement work locally. CNN recognition is pending. The app cannot label a number or report confidence yet. These are educational approximations and cannot diagnose vision conditions.

![VisionAccess home](docs/home.png)

## Run on Apple Silicon

Use native arm64 Python 3.11, the version used for development. From the project root, create an isolated environment. Installing packages requires network access unless you already have the wheels.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [the local app](http://127.0.0.1:8501) and select **Get Started**. Stop with Ctrl+C. Launch from this directory so Streamlit reads the included privacy settings. Restart after code edits because file watching is disabled.

## Try the two workflows

1. **Color-Vision Simulation** — Upload [the swatches](samples/swatches.jpg), choose Protanopia, Deuteranopia, Tritanopia or Achromatopsia, and click **Generate**. Compare corresponding colors and download the PNG.
2. **Hidden Number Detection** — Choose [one digit](samples/dots-7.png) or [two digits](samples/dots-23.png) and click **Detect Number**. Inspect and download the black-and-white mask. The message “Number not confidently recognized.” is permanent until a verified classifier is integrated. If colors cannot be separated, no mask is offered.

![Protanopia comparison](docs/simulation.png)
![Enhanced dot pattern with recognition pending](docs/dots.png)

[Mobile layout](docs/mobile.png) · [Interview notes and proposed CNN evaluation](docs/interview.md)

## Architecture

- **app.py** uses Streamlit session state for Home and Image Analysis. Changing modes, conditions or files clears the previous result. Processing runs on the action button. Downloading does not rerun inference or clustering.
- **processing.py** validates the file with Pillow, decodes it, applies EXIF orientation, composites transparency onto white and creates a fresh RGB image without source metadata. Inputs are still JPEG or PNG, at most 8 MiB, 12 million pixels and 12,000 pixels per side. The original preview and simulation are limited to 1,280 pixels on the longest side. Downloads use processing resolution.
- **Simulation** assumes sRGB. NumPy decodes the sRGB transfer curve, OpenCV applies a matrix in linear RGB, and the result is clipped and encoded for display. The first three transforms use the severity-1 matrices from Machado, Oliveira and Fernandes, *A Physiologically-based Model for Simulation of Color Vision Deficiency* (2009), DOI 10.1109/TVCG.2009.113. Achromatopsia uses linear sRGB relative luminance (0.2126 R + 0.7152 G + 0.0722 B). This grayscale proxy omits light sensitivity and acuity changes. Embedded color profiles are not converted. Individual perception varies.
- **Enhancement** uses OpenCV to convert a preview of up to 768 pixels per side to Lab. Ignoring lightness helps group similarly colored dots with differing brightness. After excluding nearly neutral pixels, scikit-learn K-Means fits two centers to up to 10,000 samples and assigns the remaining colored pixels. The smaller group is treated as foreground. Morphological closing connects nearby dots and a median filter reduces speckles. Fixed thresholds reject weak separation. This heuristic can select the background, merge strokes or miss low-saturation patterns. It cannot tell whether the shape is a digit.
- **tests/test_studio.py** exercises processing and Streamlit interaction. **samples/generate.py** regenerates the three original synthetic examples with fixed seeds. They are demonstrations, not clinical plates or a held-out recognition dataset.

## Verification and privacy

```sh
python -m unittest discover -s tests -v
```

Tests cover malformed and oversized inputs, animation, resizing, transparency, JPEG/PNG, RGB primary and neutral regression values, two synthetic masks, weak colors, navigation, downloads appearing and stale-result removal. Manual localhost browser checks verified both downloaded PNGs against processing output. There is no measured recognition accuracy.

The server binds to 127.0.0.1 with CORS and XSRF protections enabled, usage reporting disabled and browser error details hidden. The app uses in-memory buffers and session state. It never opens an uploaded filename as a path or calls an AI provider. Streamlit can retain session data temporarily after disconnection. Stop the server to release its memory. Browser downloads remain on your device. Use a trusted local computer and avoid public hosting. Check dependency advisories before distributing this project.

## Origin and license

Adapted from [ColorVision-Enhancer by Begüm Alakuş](https://github.com/begumaLakus/ColorVision-Enhancer). The original provided a Streamlit uploader, side-by-side deuteranopia simulation, K-Means palette reduction and HSV correction. VisionAccess changes the interface, implements linear-light simulations, repurposes clustering for dot masks, and adds validation, local defaults, downloads and tests. The earlier unsigned HSV arithmetic could wrap around and the original simulation operated on encoded values. Neither path runs in the new app.

The original main_engine.py and stage*.py experiments remain for attribution and study. They reference local sample paths, may open windows or write files and are outside the app. Upstream images, screenshots and experiment outputs are excluded because their reuse rights were unverified. The baseline commit is a source snapshot from an archive. Upstream history was unavailable.

Keep the [MIT license and copyright notice](LICENSE) with copies or substantial portions. The new source, synthetic examples and project screenshots are also provided under MIT. Dependencies retain their own licenses.
