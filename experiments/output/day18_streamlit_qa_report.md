# Day 18 – Streamlit Application QA Report

## 1. Objective
Verify the end-to-end functionality, state persistence, edge-case handling, and stability of the Streamlit handwritten digit recognition application ([app/app.py](file:///e:/tan/ML_learning/handwritten_character_recognition/app/app.py)) using the trained augmented CNN model (`models/digit_cnn_augmented.pth`).

---

## 2. Testing Environment
- **Application:** `app/app.py` (Streamlit UI with Upload Image and Draw Digit tabs)
- **Model:** `DigitCNN` (`models/cnn.py`) with `models/digit_cnn_augmented.pth`
- **Preprocessing:** `preprocess_image()` (`preprocess_input.py`)
- **Python Environment:** `.venv` (Python 3.14.10, PyTorch 2.15.0+cpu, Pillow 13.0.0)

---

## 3. Test Cases and Results

| # | Test Case | Expected Outcome | Result |
| :---: | :--- | :--- | :---: |
| 1 | **App Startup** | Application launches cleanly without errors | **Pass** |
| 2 | **Upload & Draw Predictions** | Both uploaded-image and drawn-digit predictions return digit, confidence, and probability chart | **Pass** |
| 3 | **Tab Switching Persistence** | Both upload and draw predictions persist independently when switching between tabs | **Pass** |
| 4 | **Reset Canvas** | Resetting the canvas clears the drawing and removes its previous prediction | **Pass** |
| 5 | **Replace Uploaded Image** | Uploading a different image clears the previous upload prediction | **Pass** |
| 6 | **Blank Canvas** | Submitting an empty canvas displays a warning instead of running inference | **Pass** |
| 7 | **Invalid PNG File** | Corrupted or invalid PNG upload is rejected gracefully | **Pass** |
| 8 | **1×1 Pixel Image** | Tiny 1×1 image is preprocessed and predicted without crashing | **Pass** |
| 9 | **4000×4000 Image** | Large square image is preprocessed and predicted without crashing | **Pass** |
| 10 | **4000×100 Image** | Extreme aspect-ratio image is preprocessed and predicted without crashing | **Pass** |
| 11 | **Consecutive Predictions** | Sequential predictions on `digit2.png`, `digit7.png`, and `digit8.png` succeed without restarting Streamlit | **Pass** |
| 12 | **Runtime Stability** | No crashes, freezing, or unexpected errors observed | **Pass** |

---

## 4. Observations
- **Session state isolation:** `st.session_state` keys (`upload_prediction`, `upload_file_hash`, and `draw_prediction`) keep the Upload Image and Draw Digit tabs independent and preserve results across Streamlit reruns.
- **Content-based upload tracking:** Hashing the uploaded file bytes ensures stale predictions are cleared whenever a new image is selected.
- **Extreme image dimensions:** Aspect-ratio-preserving resizing (`20×20` bounding box) and RGBA/EXIF handling in `prepare_uploaded_image()` handled `1×1`, `4000×4000`, and `4000×100` inputs smoothly.

---

## 5. Known Limitations
1. **Closed-set 10-class predictions:** The model always predicts one of its ten digit classes (`0–9`), even when given unrelated photographs or blank/non-digit images.
2. **Confidence is not a guarantee:** Displayed softmax percentages represent the model's confidence estimate across the 10 classes, not a guarantee that the prediction is correct.
3. **Technical error details:** Invalid-image error messages currently expose underlying exception details (`UnidentifiedImageError` / `OSError`) and could be simplified into friendlier user-facing messages.

---

## 6. Conclusion
The Day 18 QA pass confirms that [app/app.py](file:///e:/tan/ML_learning/handwritten_character_recognition/app/app.py) is stable, handles normal and edge-case image inputs without crashing, and reliably preserves or resets prediction state across tab switches and user actions. The identified limitations are expected for a 10-class MNIST classifier and minor UX polish, and can be addressed in future iterations if needed.
