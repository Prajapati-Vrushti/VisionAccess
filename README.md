# VisionAccess — AI Color Accessibility Studio

VisionAccess is a local image analysis app for exploring color vision and enhancing colored-dot patterns. It is an educational tool and cannot diagnose vision conditions.

## Feature status

- **Completed · Color-Vision Simulation** — Compare an original image with one of four simulated views and download the result.
- **Completed · Colored-dot enhancement** — K-Means groups dots by color to produce a downloadable black-and-white mask when the colors separate clearly.
- **Experimental · CNN recognition** — A small CNN attempts to identify a single digit in the mask. It can miss a visible digit or return an incorrect prediction with a high score. Recognition remains unreliable on real-world images.

## Website Preview

![VisionAccess homepage with Get Started and both image analysis tools](docs/screenshots/home.png)

**Color-Vision Simulation** — Compare the original fruit bowl on the left with the protanopia simulation on the right.

![Red strawberries appear olive in the protanopia simulation, while the blueberries remain blue](docs/screenshots/protanopia.jpg)

**Hidden Number Detection** — The mask makes the 7 easier to see. This example shows enhancement only. The CNN did not return a digit.

![Orange and olive dot pattern beside the enhanced image showing a black 7](docs/screenshots/hidden-number.png)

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
2. **Hidden Number Detection** — Upload the [single-digit sample](samples/dots-7.png) and click **Detect Number**. If the colors separate, you can inspect and download the mask even when no digit appears. The app withholds predictions below 90% or when the rejection class wins. Try the [two-digit sample](samples/dots-23.png) or the [low-score example](docs/test-330001.png) to explore this behavior.

Additional views: [VisionAccess home](docs/home.png) · [Protanopia comparison](docs/simulation.png) · [Experimental CNN prediction on a synthetic sample](docs/dots.png)

[Mobile layout](docs/mobile.png) · [Interview notes and CNN evaluation](docs/interview.md)

## Architecture

- **app.py** uses Streamlit session state for Home and Image Analysis. Changing modes, conditions or files clears the previous result. Processing runs on the action button. Downloading does not rerun inference or clustering.
- **processing.py** validates the file with Pillow, decodes it, applies EXIF orientation, composites transparency onto white and creates a fresh RGB image without source metadata. Both tools accept JPEG, PNG, WebP, BMP, TIFF and GIF (first frame only). AVIF and HEIC/HEIF appear when a compatible Pillow decoder is available. HEIC/HEIF can use the optional pillow-heif plugin. Other animations and multipage files are unsupported. Limits are 8 MiB, 12 million pixels and 12,000 pixels per side. The original preview and simulation are limited to 1,280 pixels on the longest side. Downloads use processing resolution.
- **Simulation** assumes sRGB. NumPy decodes the sRGB transfer curve, OpenCV applies a matrix in linear RGB, and the result is clipped and encoded for display. The first three transforms use the severity-1 matrices from Machado, Oliveira and Fernandes, *A Physiologically-based Model for Simulation of Color Vision Deficiency* (2009), DOI 10.1109/TVCG.2009.113. Achromatopsia uses linear sRGB relative luminance (0.2126 R + 0.7152 G + 0.0722 B). This grayscale proxy omits light sensitivity and acuity changes. Embedded color profiles are not converted. JPEG decoders may produce slightly different colors near edges. Use the same lossless PNG for pixel-level comparisons across environments. Individual perception varies.
- **Enhancement** uses OpenCV to convert a preview of up to 768 pixels per side to Lab. Ignoring lightness helps group similarly colored dots with differing brightness. After excluding nearly neutral pixels, scikit-learn K-Means fits two centers to up to 10,000 samples and assigns the remaining colored pixels. The smaller group is treated as foreground. Morphological closing connects nearby dots and a median filter reduces speckles. Fixed thresholds reject weak separation. This heuristic can select the background, merge strokes or miss low-saturation patterns. It cannot tell whether the shape is a digit.
- **tests/test_studio.py** covers processing, privacy defaults and Streamlit interaction. **tests/test_recognition.py** checks the exported model and example predictions. **samples/generate.py** regenerates the three original synthetic examples with fixed seeds. They are demonstrations, not clinical plates or a held-out recognition dataset.

## Experimental single-digit CNN

The app loads only local numeric arrays from **digit_cnn.npz** with pickle disabled. **recognition.py** crops the dark foreground, keeps its aspect ratio and centers it in a 32×32 grayscale canvas. Two padded 3×3 convolutions (8 then 16 channels), each with ReLU and 2×2 max pooling, feed a 1,024-to-11 linear layer. Softmax produces scores for 0–9 and a reject class trained on digit pairs. NumPy implements the same forward pass as PyTorch. The model has 12,523 trainable parameters. Training never runs on app startup.

### Synthetic evaluation

The training, validation and test images share a generator and palette choices. These results do not establish accuracy on real plates or photographs.

| Synthetic split | Digit accuracy before threshold | Accepted digits | Correct among accepted | Pairs accepted |
|---|---:|---:|---:|---:|
| Validation | 288/300 (96.0%) | 284 | 280/284 (98.59%) | 0/30 |
| Test | 386/400 (96.5%) | 380 | 373/380 (98.16%) | 0/40 |

At the fixed 0.90 cutoff, 373 of 400 synthetic test digits received a correct displayed prediction, 20 were withheld and 7 were wrong. Including the separate pair class, raw accuracy was 318/330 on validation and 426/440 on test. The score is not a calibrated probability of correctness. The model cannot read multiple digits and may misclassify unfamiliar color schemes or unrelated images.

| Synthetic input | Actual | Highest score | Display |
|---|---:|---:|---|
| ![Seven](docs/test-330007.png) | 7 | 7 at 99.66% | 7 |
| ![One](docs/test-330001.png) | 1 | 2 at 82.40% | Withheld |
| ![Six](docs/test-330072.png) | 6 | 0 at 94.15% | 0, incorrect |
| ![One](docs/test-330100.png) | 1 | 2 at 99.04% | 2, incorrect |

### Reproducing the experiment

The optional **train_cnn.py** script needs PyTorch (tested with 2.12.0) in addition to the app dependencies. Run `python train_cnn.py` only to retrain. It replaces the model and [metrics](docs/metrics.json). The shipped model and procedurally generated examples are part of this MIT-licensed project. No external plate collection or pretrained weights were used.

The generator varies dot placement, radii, colors, scale, rotation and stroke thickness. Each image goes through the same K-Means and normalization pipeline as uploads. The three splits use disjoint seed ranges and OpenCV fonts. Training uses Simplex, Duplex, Complex and Triplex. Validation uses Plain and test uses Complex Small. All 2,530 RGB images and their normalized inputs passed duplicate checks. No held-out image was used for gradient updates. There were 160, 30 and 40 examples per class in train, validation and test respectively. The test split was evaluated after training and validation. The examples above are now regression fixtures, so use a fresh independent test set for future tuning.

One CPU thread, batch size 32, Adam at 0.003, cross-entropy and 10 epochs took 2.804 seconds for optimization, 31.687 seconds including generation and evaluation. Peak process memory was about 492 MiB on the development Mac. The training script checks for peak usage above 1,250 MiB or elapsed time above 180 seconds. Results and timing can vary by environment.

## Future Improvements

Work toward reliable hidden-number recognition across different dot patterns, palettes and lighting conditions. Evaluate on independent, labeled real images and report incorrect predictions and rejection rates alongside accuracy.

## Verification and privacy

```sh
python -m unittest discover -s tests -v
```

Tests cover malformed and oversized inputs, animation, resizing, transparency, common upload formats, RGB primary and neutral regression values, two synthetic masks, weak colors, navigation, downloads appearing and stale-result removal. Localhost browser checks verified the four simulation downloads and enhanced mask pixel by pixel against the processing output in the serving environment. The tests also check exported weights, held-out predictions and abstentions.

The server binds to 127.0.0.1 with CORS and XSRF protections enabled, usage reporting disabled and browser error details hidden. The app uses in-memory buffers and session state. It never opens an uploaded filename as a path or calls an AI provider. Streamlit can retain session data temporarily after disconnection. Stop the server to release its memory. Browser downloads remain on your device. Use a trusted local computer and avoid public hosting. Check dependency advisories before distributing this project.

## Origin and license

Adapted from [ColorVision-Enhancer by Begüm Alakuş](https://github.com/begumaLakus/ColorVision-Enhancer). The original provided a Streamlit uploader, side-by-side deuteranopia simulation, K-Means palette reduction and HSV correction. VisionAccess changes the interface, implements linear-light simulations, repurposes clustering for dot masks, and adds validation, local defaults, downloads, synthetic training, CNN inference and tests. The earlier unsigned HSV arithmetic could wrap around and the original simulation operated on encoded values. Neither path runs in the new app.

The original main_engine.py and stage*.py experiments remain for attribution and study. They reference local sample paths, may open windows or write files and are outside the app. Upstream images, screenshots and experiment outputs are excluded because their reuse rights were unverified. The baseline commit is a source snapshot from an archive. Upstream history was unavailable.

Keep the [MIT license and copyright notice](LICENSE) with copies or substantial portions. The new source, synthetic examples and project screenshots are also provided under MIT. Dependencies retain their own licenses.
