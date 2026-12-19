import hashlib
import os
import sys
import tempfile

import numpy as np
import streamlit as st
import torch
from PIL import Image, ImageOps, UnidentifiedImageError
from streamlit_drawable_canvas import st_canvas

# Ensure the project root is on sys.path so imports work when running `streamlit run app/app.py`.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.cnn import DigitCNN
from preprocess_input import preprocess_image

MODEL_PATH = os.path.join(PROJECT_ROOT, "models", "digit_cnn_augmented.pth")


@st.cache_resource
def load_model():
    """Load the trained augmented DigitCNN model once and cache it across reruns."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if not os.path.isfile(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model file not found at '{MODEL_PATH}'. "
            "Please run train_augmented.py first."
        )

    model = DigitCNN().to(device)
    state_dict = torch.load(MODEL_PATH, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()
    return model, device


def predict_from_image_path(image_path: str, model: DigitCNN, device: torch.device):
    """Preprocess an image file using preprocess_image() and return (digit, confidence%, probs)."""
    image_tensor = preprocess_image(image_path)
    input_batch = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        outputs = model(input_batch)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, dim=1)

    predicted_digit = int(predicted_class.item())
    confidence_percent = float(confidence.item() * 100.0)
    all_probs = probabilities.squeeze(0).cpu().tolist()
    return predicted_digit, confidence_percent, all_probs


def prepare_uploaded_image(pil_image: Image.Image) -> Image.Image:
    """Fix EXIF orientation and composite transparent images onto a white background."""
    pil_image = ImageOps.exif_transpose(pil_image)

    has_alpha = (
        pil_image.mode in ("RGBA", "LA")
        or (pil_image.mode == "P" and "transparency" in pil_image.info)
    )
    if has_alpha:
        rgba = pil_image.convert("RGBA")
        white_bg = Image.new("RGBA", rgba.size, (255, 255, 255, 255))
        return Image.alpha_composite(white_bg, rgba).convert("RGB")

    return pil_image.convert("RGB")


def predict_from_pil(pil_image: Image.Image, model: DigitCNN, device: torch.device):
    """Save a PIL image to a temporary PNG so it can reuse preprocess_image(image_path)."""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            temp_path = tmp.name
        pil_image.save(temp_path, format="PNG")
        return predict_from_image_path(temp_path, model, device)
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def show_preprocessed_diagnostic(pil_image: Image.Image) -> None:
    """Temporarily display the exact 28x28 preprocessed tensor without altering prediction logic."""
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".png", delete=False) as tmp:
            temp_path = tmp.name
        pil_image.save(temp_path, format="PNG")
        tensor = preprocess_image(temp_path)
        st.image(
            tensor.squeeze(0).cpu().numpy(),
            caption="Diagnostic: Preprocessed 28x28 Grayscale Tensor",
            clamp=True,
            width=140,
        )
        st.write(
            f"Preprocessed tensor shape: {tuple(tensor.shape)} | "
            f"Min: {tensor.min().item():.4f} | "
            f"Max: {tensor.max().item():.4f}"
        )

        # Calculate intensity-weighted centre of mass in pixel coordinates [0, 27].
        img_2d = tensor.squeeze(0).cpu().numpy()
        total_intensity = float(img_2d.sum())
        if total_intensity <= 0.0:
            st.write("Centre of mass: N/A (image has zero total intensity)")
        else:
            y_coords = np.arange(28, dtype=np.float64)[:, None]
            x_coords = np.arange(28, dtype=np.float64)[None, :]
            com_x = float((img_2d * x_coords).sum() / total_intensity)
            com_y = float((img_2d * y_coords).sum() / total_intensity)
            offset_x = com_x - 13.5
            offset_y = com_y - 13.5
            st.write(
                f"Centre of mass X: {com_x:.2f} | "
                f"Centre of mass Y: {com_y:.2f} | "
                f"Horizontal offset: {offset_x:+.2f} | "
                f"Vertical offset: {offset_y:+.2f}"
            )
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)


def display_prediction(predicted_digit: int, confidence_percent: float, all_probs: list[float]) -> None:
    """Render the prediction result and per-digit probabilities."""
    st.markdown("---")
    left_col, right_col = st.columns([1, 1.5], gap="medium")

    with left_col:
        with st.container(border=True):
            st.markdown("#### Prediction Result")
            st.markdown(
                f"""
                <div style="padding: 0.75rem 0 0.5rem 0;">
                    <div style="font-size: 0.85rem; color: #64748b; text-transform: uppercase; letter-spacing: 0.05em;">
                        Predicted Digit
                    </div>
                    <div style="font-size: 3.25rem; font-weight: 700; line-height: 1.1; color: inherit; margin-top: 0.25rem;">
                        {predicted_digit}
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.metric(label="Model Confidence Estimate", value=f"{confidence_percent:.2f}%")
            st.caption("Note: This percentage is the model's confidence estimate, not a guarantee of correctness.")

    with right_col:
        with st.container(border=True):
            st.markdown("#### Class Probabilities (0–9)")
            prob_dict = {str(digit): round(prob * 100.0, 2) for digit, prob in enumerate(all_probs)}
            st.bar_chart(prob_dict, height=230)

            with st.expander("Exact probability percentages"):
                prob_rows = {
                    "Digit": [str(digit) for digit in range(10)],
                    "Confidence (%)": [f"{prob * 100.0:.2f}%" for prob in all_probs],
                }
                st.dataframe(prob_rows, hide_index=True)


def main() -> None:
    st.set_page_config(page_title="Handwritten Digit Recognition", page_icon="✍️", layout="centered")
    st.title("Handwritten Digit Recognition")
    st.write("Upload an image of a handwritten digit (0-9) or draw one on the canvas below.")

    try:
        model, device = load_model()
    except Exception as exc:
        st.error(f"Could not load the model: {exc}")
        return

    st.session_state.setdefault("upload_prediction", None)
    st.session_state.setdefault("upload_file_hash", None)
    st.session_state.setdefault("draw_prediction", None)

    tab_upload, tab_draw = st.tabs(["Upload Image", "Draw Digit"])

    # --- Tab 1: Upload Image ---
    with tab_upload:
        uploaded_file = st.file_uploader(
            "Choose a handwritten digit image (PNG, JPG, or JPEG)",
            type=["png", "jpg", "jpeg"],
        )

        if uploaded_file is None:
            st.session_state["upload_prediction"] = None
            st.session_state["upload_file_hash"] = None
        else:
            file_hash = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
            if file_hash != st.session_state["upload_file_hash"]:
                st.session_state["upload_prediction"] = None
                st.session_state["upload_file_hash"] = file_hash

            try:
                pil_image = Image.open(uploaded_file)
                pil_image.load()
                pil_image = prepare_uploaded_image(pil_image)
            except (UnidentifiedImageError, OSError) as exc:
                st.session_state["upload_prediction"] = None
                st.error(f"Invalid image file. Please upload a valid PNG, JPG, or JPEG ({exc}).")
            else:
                st.image(pil_image, caption="Uploaded Image", width=220)

                if st.button("Predict Uploaded Digit", type="primary"):
                    try:
                        st.session_state["upload_prediction"] = predict_from_pil(
                            pil_image, model, device
                        )
                    except Exception as exc:
                        st.session_state["upload_prediction"] = None
                        st.error(f"Prediction failed: {exc}")

                if st.session_state["upload_prediction"] is not None:
                    display_prediction(*st.session_state["upload_prediction"])

    # --- Tab 2: Draw Digit ---
    with tab_draw:
        st.write("Draw a digit (0-9) in black ink on the white canvas, then click **Predict Drawn Digit**.")
        stroke_width = st.slider("Stroke width", min_value=8, max_value=30, value=18)

        canvas_result = st_canvas(
            fill_color="rgba(255, 255, 255, 0)",
            stroke_width=stroke_width,
            stroke_color="#000000",
            background_color="#FFFFFF",
            height=280,
            width=280,
            drawing_mode="freedraw",
            return_image_data=True,
            key="digit_canvas",
        )

        if canvas_result.image_data is None or np.min(canvas_result.image_data[:, :, :3]) >= 250:
            st.session_state["draw_prediction"] = None

        if st.button("Predict Drawn Digit", type="primary"):
            if canvas_result.image_data is None:
                st.session_state["draw_prediction"] = None
                st.warning("Canvas is not ready yet. Please draw a digit first.")
            else:
                rgba_array = canvas_result.image_data.astype(np.uint8)
                alpha_channel = rgba_array[:, :, 3]
                st.write(
                    f"Alpha min: {int(alpha_channel.min())}, max: {int(alpha_channel.max())} | "
                    f"Transparent (alpha == 0): {int((alpha_channel == 0).sum())} | "
                    f"Partially transparent (0 < alpha < 255): {int(((alpha_channel > 0) & (alpha_channel < 255)).sum())} | "
                    f"Opaque (alpha == 255): {int((alpha_channel == 255).sum())}"
                )
                rgb_image = Image.fromarray(rgba_array, mode="RGBA").convert("RGB")
                st.image(rgb_image, caption="Diagnostic: Canvas RGBA converted to RGB", width=220)

                # Check if the canvas is still completely white (nothing drawn).
                if np.min(np.array(rgb_image)) >= 250:
                    st.session_state["draw_prediction"] = None
                    st.warning("The canvas is blank. Please draw a digit before predicting.")
                else:
                    try:
                        show_preprocessed_diagnostic(rgb_image)
                        st.session_state["draw_prediction"] = predict_from_pil(
                            rgb_image, model, device
                        )
                    except Exception as exc:
                        st.session_state["draw_prediction"] = None
                        st.error(f"Prediction failed: {exc}")

        if st.session_state["draw_prediction"] is not None:
            display_prediction(*st.session_state["draw_prediction"])


if __name__ == "__main__":
    main()
