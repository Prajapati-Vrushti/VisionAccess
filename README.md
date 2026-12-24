# VisionAccess

VisionAccess is a local Streamlit app for exploring how color affects what we see in an image. You can compare a photo with four simulated views or enhance a colored-dot pattern to reveal a hidden shape.

I developed VisionAccess independently as an adaptation of Begüm Alakuş’s [ColorVision-Enhancer](#acknowledgements). I wanted to explore two related questions. How does an image change when colors become harder to distinguish? Can separating dots by color help a neural network read a digit?

VisionAccess is an educational project. It cannot test your vision or diagnose a color-vision condition.

## Features

- **Color-Vision Simulation** — Choose protanopia, deuteranopia, tritanopia or achromatopsia. Compare the two images side by side and download the simulation.
- **K-Means image enhancement** — Separate colored dots into two groups and download a black-and-white image when the colors are distinct enough.
- **Experimental digit recognition** — A convolutional neural network (CNN) tries to read one digit. You can still inspect the enhanced image when the model withholds its prediction.

## Website Preview

**Home** — Choose a tool to start exploring an image.

![VisionAccess homepage with both image analysis tools](docs/screenshots/home.png)

**Color-Vision Simulation** — Notice how the red strawberries change in the protanopia simulation on the right.

![Fruit bowl beside a simulation in which the strawberries appear olive](docs/screenshots/protanopia.jpg)

**Hidden Number Detection** — The enhanced image makes the 7 easier to see. The app displayed no prediction for this example.

![Colored dots beside a black-and-white pattern showing a 7](docs/screenshots/hidden-number.png)

More views · [Home](docs/home.png) · [Color swatches](docs/simulation.png) · [CNN prediction on a synthetic sample](docs/dots.png) · [Mobile layout](docs/mobile.png)

## Technologies Used

- **Python and Streamlit** for the local web app
- **Pillow, OpenCV and NumPy** for loading images, processing colors and running the trained model
- **scikit-learn** for K-Means clustering
- **PyTorch** for training the CNN

## How to Run

I developed the app on Apple Silicon with Python 3.11. On macOS, open a terminal in the project folder, create a virtual environment and install the dependencies.

```sh
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

Start Streamlit from the same folder so it loads the included privacy settings. The trained model is included, so you can run the app without installing PyTorch.

```sh
python -m streamlit run app.py
```

Open [VisionAccess](http://127.0.0.1:8501) and select **Get Started**. Try the [color swatches](samples/swatches.jpg) with **Generate** or the [single-digit pattern](samples/dots-7.png) with **Detect Number**. Press Ctrl+C in the terminal to stop the app.

## How It Works

**Simulation** changes the color of each pixel using a transformation for the selected condition. The achromatopsia option uses grayscale. These views are approximations, and individual experiences vary.

**Enhancement** uses K-Means to group dots by color while ignoring differences in brightness. The app treats the smaller group as the foreground. This can reveal a shape, but it can also pick the background by mistake.

**Recognition** crops and centers the shape before passing it to the CNN. The app hides the prediction if the highest score is below 90% or the model selects its rejection class. Try the [two-digit pattern](samples/dots-23.png) or the [low-score example](docs/test-330001.png).

## Model Performance

The CNN reached **96.5% accuracy on the original synthetic test set**. It classified 386 of 400 single-digit images correctly before applying the score threshold. This result does not measure accuracy on real photographs or Ishihara plates.

Even a high score can be wrong. In the examples below, the app displayed 7 correctly, withheld a prediction for 1, then misread 6 as 0 and 1 as 2.

![Correct 7](docs/test-330007.png)
![Withheld 1](docs/test-330001.png)
![6 misread as 0](docs/test-330072.png)
![1 misread as 2](docs/test-330100.png)

[Evaluation notes](docs/interview.md) · [Saved metrics](docs/metrics.json)

## Limitations and Future Improvements

Recognition is still unreliable on real images. I’d like to vary the lighting, dot patterns and colors in the training images, then test the model on an independent set of labeled photographs. I’d also like to improve how it rejects unfamiliar patterns that lead to confident mistakes.

## Privacy

Images are processed in memory on your computer. The app listens only on localhost, disables usage reporting and sends no images to external services. The app is not intended for public hosting. Stop the server to clear session data. Downloaded files stay on your device.

## Author

**Vrushtiben Prajapati** · [GitHub profile](https://github.com/Prajapati-Vrushti)

## My Contributions

- Redesigned the Streamlit interface with a responsive homepage and a separate image analysis page.
- Expanded the original deuteranopia simulation to cover four color-vision conditions.
- Adapted K-Means palette reduction to separate colored dots into foreground and background groups.
- Developed an experimental CNN to read single digits from enhanced images.
- Generated synthetic dot patterns and evaluated the CNN on a separate test set.
- Added upload validation, localhost-only defaults and PNG downloads for both tools.
- Wrote automated tests and documented the setup, evaluation results and model limitations.

## Acknowledgements

Thank you to Begüm Alakuş for releasing [ColorVision-Enhancer](https://github.com/begumaLakus/ColorVision-Enhancer) under the MIT License. Its Streamlit uploader, color simulation and K-Means palette reduction provided the starting point for VisionAccess.

## License

- Original VisionAccess contributions and modifications © 2026 Vrushtiben Prajapati
- Original ColorVision-Enhancer code © 2026 Begüm Alakuş

VisionAccess is distributed under the [MIT License](LICENSE). You can compare its terms with the [Open Source Initiative’s MIT License text](https://opensource.org/license/mit). Keep both copyright notices and the license text with copies or substantial portions of the software.
