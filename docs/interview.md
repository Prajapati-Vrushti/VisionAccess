# Explaining VisionAccess

## A short project description

“I adapted an existing Python accessibility project to compare images under four color-vision simulations. I used unsupervised clustering to separate colored dots and make a potential number easier to see. I tested the two stages independently. I trained a lightweight CNN on synthetic images and evaluated it on a separate set of unseen patterns.”

Use this description only for work you understand and can demonstrate. Explain which parts came from the original author and which changes you reviewed or implemented with coding assistance. A useful live demo is to compare the red and green swatches, then show the predicted 7 and the rejected 23. Explain why the mask can show two digits even though the classifier only recognizes one.

**CV wording** — Adapted a local Streamlit image tool with four color-vision simulations, OpenCV and scikit-learn dot segmentation, bounded in-memory uploads, a 12,523-parameter CNN and automated workflow tests.

## Five interview questions

1. **Why convert sRGB before multiplying by a matrix?** Display values encode brightness nonlinearly. Decoding them makes the values proportional to light, which is what these matrices expect. I encode the result again for display.
2. **Why use K-Means?** It repeatedly assigns pixels to the closest color center and updates each center to the average of its group. Two groups often separate the dots forming a number from their surroundings. It needs no digit labels. Choosing the smaller group can fail if the number dominates the plate.
3. **What does the CNN add?** A convolutional neural network learns small filters that respond to edges, curves and combinations of strokes. With labeled examples it can assign scores to digit classes. A classifier trained only on handwritten digits may perform poorly on broken dot patterns. Our CNN uses the enhanced mask to score ten digits and a rejection class.
4. **How did you test recognition?** I separated fonts and seeds before generating images, checked for duplicates and fixed the threshold before testing. On 400 unseen digits, 386 top choices were correct. The app displayed 380 predictions, including seven errors. The 40 digit pairs were all rejected. Real photographs still need separate evaluation.
5. **Why this technology stack?** Streamlit keeps the UI in Python. Pillow checks and decodes uploads, NumPy performs array math, OpenCV handles color conversion and mask cleanup, and scikit-learn supplies reproducible K-Means. Limiting image sizes and CPU threads keeps the local workload small.

## Explaining the limits

A score of 99% can still be wrong. One synthetic 1 received a 99.04% score for 2. A threshold reduces uncertain guesses but cannot catch every mistake. The training data shares a generator with the evaluation data, and K-Means may remove important strokes on unfamiliar plates. The next evaluation should use independently created, permission-cleared examples, including no-number distractors. Never describe synthetic test accuracy as clinical accuracy.
