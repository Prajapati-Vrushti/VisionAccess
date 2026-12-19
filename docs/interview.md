# Explaining VisionAccess

## A short project description

“I adapted an existing Python accessibility project to compare images under four color-vision simulations. I used unsupervised clustering to separate colored dots and make a potential number easier to see. I tested the two stages independently. The program currently leaves reading the number to the viewer.”

Use this description only for work you understand and can demonstrate. Explain which parts came from the original author and which changes you reviewed or implemented with coding assistance. A useful live demo is to compare the red and green swatches, then switch to the blue and orange plate and explain why a visible 23 is different from a predicted label.

**CV wording** — Adapted a local Streamlit image tool with four color-vision simulations, OpenCV and scikit-learn dot segmentation, bounded in-memory uploads and automated workflow tests.

## Five interview questions

1. **Why convert sRGB before multiplying by a matrix?** Display values encode brightness nonlinearly. Decoding them makes the values proportional to light, which is what these matrices expect. I encode the result again for display.
2. **Why use K-Means?** It repeatedly assigns pixels to the closest color center and updates each center to the average of its group. Two groups often separate the dots forming a number from their surroundings. It needs no digit labels. Choosing the smaller group can fail if the number dominates the plate.
3. **What would a CNN add?** A convolutional neural network learns small filters that respond to edges, curves and combinations of strokes. With labeled examples it can assign scores to digit classes. A classifier trained only on handwritten digits may perform poorly on broken dot patterns. No CNN is loaded here.
4. **How would you test recognition?** Keep different layouts and source plates in separate training, validation and test sets. Tune rejection thresholds only on validation data. Measure exact-number accuracy, mistakes by class, rejection rate and false accepts on blank plates on the untouched test set. Report accepted-case accuracy together with coverage so rejecting most examples cannot hide failures.
5. **Why this technology stack?** Streamlit keeps the UI in Python. Pillow checks and decodes uploads, NumPy performs array math, OpenCV handles color conversion and mask cleanup, and scikit-learn supplies reproducible K-Means. Limiting image sizes and CPU threads keeps the local workload small.

## Proposed recognition experiment · requires approval

First consider a licensed checkpoint with documented source, checksum, class mapping, input size, polarity, scaling and normalization. Verify that its task matches colored-dot images. Never load an untrusted pickle. Check real examples before making claims.

If no suitable model is available, start with **single digits only**. Generate about 6,000 original labeled plates plus empty and distracting patterns. Vary spacing, palettes, font shapes, scale, rotation and blur. Split by design family before augmentation (70/15/15). Reserve independently made, permission-cleared photographs for a separate domain-shift check. The current demo fixtures stay outside evaluation.

Train a small two-block CNN with 32×32 normalized grayscale masks, ten digit classes and a reject class. Start with three to five epochs, one or two CPU threads and no GPU. A rough planning estimate is 5–20 minutes and under 2 GB of working memory, excluding framework installation. These figures are unmeasured. Time a small batch first and stop if the machine becomes warm. Multi-digit inputs need verified segmentation and left-to-right reading or a sequence model. Reject ambiguous inputs until that is evaluated.

Save preprocessing settings with the weights. Calibrate scores on validation examples, select a threshold and display “Number not confidently recognized.” below it. A high score alone cannot guarantee correctness. Record the evaluation split, counts, accuracy, coverage and failures before enabling predictions.
