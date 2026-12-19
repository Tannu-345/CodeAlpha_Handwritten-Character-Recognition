# Day 17 – Error Analysis and Centre-of-Mass Evaluation

## 1. Experiment Overview
- **Dataset:** MNIST test dataset (10,000 grayscale 28×28 images)
- **Model:** Existing augmented `DigitCNN` (`models/digit_cnn_augmented.pth`)
- **Method A:** Original MNIST test images (unchanged)
- **Method B:** Centre-of-mass integer-pixel shifting toward `(13.5, 13.5)` with zero padding (no interpolation or resizing)
- **Training:** No retraining was performed; both methods were evaluated using the exact same model weights.

---

## 2. Classification Results

| Metric | Method A (Original MNIST) | Method B (Centre-of-Mass Shift) |
| :--- | :---: | :---: |
| **Correct Predictions** | 9,877 / 10,000 | 9,870 / 10,000 |
| **Incorrect Predictions** | 123 | 130 |
| **Accuracy** | 98.77% | 98.70% |
| **Average Confidence** | 98.11% | 98.02% |

### Prediction Comparison Summary
- **Changed predictions (`Method A != Method B`):** 56
- **Errors corrected by Method B:** 23
- **Errors introduced by Method B:** 30
- **Net additional errors:** 7

---

## 3. Alignment Results
- **Mean distance from `(13.5, 13.5)` before shifting:** 0.7662 pixels
- **Mean distance from `(13.5, 13.5)` after shifting:** 0.3813 pixels
- **Images with boundary clipping:** 0
- **Non-zero pixels clipped:** 0

Method B roughly halved the average centre-of-mass distance from `(13.5, 13.5)` without losing any foreground pixels at the image borders.

---

## 4. Error Analysis

### Corrected vs. Introduced Errors
Comparing Method A and Method B across all 10,000 test images shows that 56 predictions changed:
- **23 errors corrected:** Images that Method A misclassified were predicted correctly after centre-of-mass shifting.
- **30 errors introduced:** Images that Method A predicted correctly became misclassified after centre-of-mass shifting.
- Because more errors were introduced (30) than corrected (23), Method B resulted in **7 net additional errors** (98.70% vs. 98.77% accuracy).

### Why Improved Geometric Alignment Did Not Improve Accuracy
- **Training distribution match:** `DigitCNN` was trained on standard MNIST images (with random augmentation during training), which already have their own natural centering distribution (mean distance 0.7662 px from `(13.5, 13.5)`). Applying a different post-hoc centering rule only at test time creates a slight mismatch between how test digits are positioned and what the model saw during training.
- **Integer-pixel shifts are discrete:** Rounding the shift to whole pixels can move edges across convolution/pooling grid boundaries (`2×2` max-pooling windows), altering which features are activated in the feature maps.

### Why Confidence Does Not Guarantee Correctness
- Softmax confidence reflects how strongly the model's learned features align with one class *relative to the other nine classes*, not whether the prediction is actually right.
- As seen in the examples below, shifting an image by just 1–2 pixels can push a borderline digit into a region of feature space where the wrong class scores much higher, producing 85%–93% confidence on an incorrect prediction.

### How Small Positional Changes Affect CNN Predictions
Even though convolutional layers are locally translation-equivariant, `MaxPool2d(kernel_size=2, stride=2)` and the final `Flatten()` -> `Linear(64 * 7 * 7, 128)` layers tie specific spatial grid cells to specific weights. Shifting a stroke by 1 pixel can move key pixels into an adjacent pooling cell and change the flattened feature vector enough to flip the prediction on ambiguous digits.

### Selected Introduced-Error Examples
The following five images were selected from the 30 introduced-error examples for visual inspection:

- **Image 4575:** Actual `4`; Method A predicted `4` at `58.80%`; Method B predicted `2` at `93.49%`.
- **Image 6740:** Actual `9`; Method A predicted `9` at `66.03%`; Method B predicted `0` at `89.86%`.
- **Image 1112:** Actual `4`; Method A predicted `4` at `59.82%`; Method B predicted `6` at `85.84%`.
- **Image 3448:** Actual `3`; Method A predicted `3` at `50.54%`; Method B predicted `2` at `83.96%`.
- **Image 6755:** Actual `8`; Method A predicted `8` at `78.90%`; Method B predicted `9` at `78.42%`.

---

## 5. Visual Evidence
Side-by-side visual comparison of the original (Method A) and centre-of-mass-shifted (Method B) images for indices `4575`, `6740`, `1112`, `3448`, and `6755` is saved in:

- [mnist_centering_error_examples.png](file:///e:/tan/ML_learning/handwritten_character_recognition/experiments/output/mnist_centering_error_examples.png) (`experiments/output/mnist_centering_error_examples.png`)

---

## 6. Conclusion
- **Method B improved geometric alignment**, reducing mean centre-of-mass distance from `0.7662` px to `0.3813` px with zero boundary clipping.
- **Method B did not improve overall classification accuracy** (`98.70%` vs. `98.77%` for Method A, with 7 net additional errors).
- **Method A remains the preferred default preprocessing** for this experiment.
- This result does **not** mean centre-of-mass centering is universally ineffective—these conclusions apply specifically to this `DigitCNN` model, the MNIST test dataset, and this test-time integer-shifting experiment.

---

## 7. Learning Outcomes
- **Error analysis:** Inspecting individual misclassified examples (and comparing where two methods agree or disagree) to understand *why* a model fails, rather than looking only at a single headline score.
- **Confusion matrix:** A table comparing actual labels (rows) against predicted labels (columns), showing which specific digit pairs (e.g., `4` vs. `6` or `3` vs. `2`) the model confuses.
- **Prediction confidence:** The highest softmax probability output by the model; it measures relative certainty among the 10 classes, not a guarantee that the answer is correct.
- **Classification accuracy:** The percentage of total predictions that match the true label (`9,877 / 10,000 = 98.77%`).
- **Distribution sensitivity:** How a model's performance can change when test-time inputs are transformed differently from the training data distribution.
- **Evidence-based model evaluation:** Testing a hypothesis (like centre-of-mass centering) on a controlled benchmark and keeping or rejecting changes based on measured results rather than intuition alone.
