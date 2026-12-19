# ColorVision-Enhancer 👁️

An AI-powered accessibility tool that helps people with color vision deficiency (CVD) — particularly red-green color blindness (deuteranopia) — perceive images more clearly. The app simulates how an image looks to a color-blind person, then applies an AI-assisted correction pipeline to make red and green regions easier to tell apart.

Built as an AI/image-processing project combining classic color science with machine learning.

## The Problem

People with deuteranopia struggle to distinguish red and green hues, which can make everyday images (charts, signs, photos) hard to interpret. This project tackles that in two steps: first it **simulates** the deficiency so anyone can see what a color-blind person sees, then it **corrects** the image so the two colors become distinguishable again.

## How It Works

The pipeline runs in three stages:

1. **Color blindness simulation** — the image is converted from RGB to LMS color space (the color space of the human eye's cone cells) using the transformation matrices from Viénot et al. (1999), then a deuteranopia matrix is applied to simulate how the image appears to someone with red-green color blindness.
2. **AI color simplification (K-Means)** — a K-Means clustering model groups the image's pixels into a small number of dominant colors, reducing visual noise and making the subsequent correction step more effective.
3. **Contrast correction (HSV)** — the simplified image is converted to HSV color space, red and green regions are masked out, and their brightness is pushed apart (red is brightened, green is darkened) so the two colors become easier to distinguish, even under simulated color blindness.

## Screenshots

### 1. Original image vs. color blindness simulation
![Original vs simulation](screenshots/1.png)

### 2. AI correction pipeline (K-Means → contrast correction → result simulation)
![AI correction pipeline](screenshots/2.png)

### 3. Final result
![Final result](screenshots/3.png)

## Tech Stack

- [Streamlit](https://streamlit.io/) — web interface
- [NumPy](https://numpy.org/) — matrix operations for color space conversions
- [OpenCV](https://opencv.org/) — HSV color space processing and masking
- [Pillow](https://python-pillow.org/) — image I/O
- [scikit-learn](https://scikit-learn.org/) — K-Means clustering

## Project Structure

```
ColorVision-Enhancer/
├── app.py                     # Main Streamlit application (run this)
├── requirements.txt
├── images/                    # Sample input images used for testing
├── screenshots/                # App screenshots (for this README)
├── main_engine.py              # Standalone K-Means color reduction script
├── stage1_load_image.py        # Image loading experiment
├── stage2_lms_convert.py       # RGB → LMS conversion experiment
├── stage3_correction.py        # HSV-based correction experiment
└── stage3_simulate_view.py     # Deuteranopia simulation experiment
```

`app.py` is a self-contained Streamlit app — you don't need any of the other scripts to run it. The `main_engine.py` and `stage*.py` files are standalone scripts from the development process; each one prototypes one piece of the pipeline (K-Means reduction, LMS conversion, HSV correction, and simulation) before it was integrated into `app.py`.

## Getting Started

### Prerequisites

- Python 3.9+

### Installation

```bash
git clone https://github.com/begumaLakus/ColorVision-Enhancer.git
cd ColorVision-Enhancer
pip install -r requirements.txt
```

### Usage

```bash
streamlit run app.py
```

This opens the app in your browser (usually at `http://localhost:8501`). From there:

1. Upload an image (`.jpg`, `.jpeg`, or `.png`).
2. See the original image next to a simulation of how it looks to someone with deuteranopia.
3. Click **"🚀 Görüntüyü İyileştir ve Çözüm Üret"** to run the full AI correction pipeline and compare the K-Means simplification, the corrected output, and a simulation of the corrected result.

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
