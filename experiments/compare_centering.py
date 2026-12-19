import os
import sys

import numpy as np
import torch
from PIL import Image, ImageOps
from torchvision import transforms

# Ensure the project root is on sys.path so we can import project modules cleanly.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.cnn import DigitCNN
from preprocess_input import preprocess_image


def extract_resized_digit(image_path: str) -> Image.Image:
    """
    Reproduce the shared preprocessing steps from preprocess_input.py up to
    resizing the cropped digit to fit within a 20x20 box.
    """
    # 1. Open the image and convert it to 8-bit grayscale ('L' mode).
    image = Image.open(image_path).convert("L")

    # 2. Invert colors so the digit is white on a black background (like MNIST).
    inverted = ImageOps.invert(image)

    # 3. Apply the existing threshold of 80 to remove faint background noise.
    inverted = inverted.point(lambda pixel: 255 if pixel > 80 else 0)

    # 4. Find the bounding box of non-black pixels and crop empty margins.
    bbox = inverted.getbbox()
    cropped = inverted.crop(bbox) if bbox is not None else inverted

    # 5. Resize while preserving aspect ratio so the longest side is 20 pixels.
    width, height = cropped.size
    scale = 20.0 / max(width, height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = cropped.resize((new_width, new_height), Image.Resampling.LANCZOS)

    return resized


def center_geometric(resized: Image.Image) -> Image.Image:
    """Method A: Paste the resized digit into the geometric center of a 28x28 canvas."""
    new_width, new_height = resized.size
    canvas = Image.new("L", (28, 28), color=0)
    paste_x = (28 - new_width) // 2
    paste_y = (28 - new_height) // 2
    canvas.paste(resized, (paste_x, paste_y))
    return canvas


def compute_center_of_mass(image_2d: np.ndarray) -> tuple[float, float] | None:
    """
    Compute the intensity-weighted (x, y) centre of mass of a 2D grayscale array.
    Returns None if total intensity is zero.
    """
    arr = image_2d.astype(np.float64)
    total_intensity = float(arr.sum())
    if total_intensity <= 0.0:
        return None

    height, width = arr.shape
    y_coords = np.arange(height, dtype=np.float64)[:, None]
    x_coords = np.arange(width, dtype=np.float64)[None, :]

    com_x = float((arr * x_coords).sum() / total_intensity)
    com_y = float((arr * y_coords).sum() / total_intensity)
    return com_x, com_y


def center_by_mass(resized: Image.Image) -> Image.Image:
    """
    Method B: Shift the resized digit so its intensity-weighted centre of mass
    aligns with (13.5, 13.5) on a 28x28 canvas, clamping to avoid clipping.
    """
    new_width, new_height = resized.size
    com = compute_center_of_mass(np.asarray(resized))

    if com is None:
        # Fallback to geometric centering if the image has zero intensity.
        return center_geometric(resized)

    com_x_local, com_y_local = com

    # Compute top-left paste coordinates so the centre of mass lands at (13.5, 13.5).
    paste_x = round(13.5 - com_x_local)
    paste_y = round(13.5 - com_y_local)

    # Clamp coordinates so no pixels of the resized digit are clipped at the canvas edges.
    paste_x = max(0, min(28 - new_width, paste_x))
    paste_y = max(0, min(28 - new_height, paste_y))

    canvas = Image.new("L", (28, 28), color=0)
    canvas.paste(resized, (paste_x, paste_y))
    return canvas


def run_inference(model: DigitCNN, device: torch.device, tensor: torch.Tensor) -> tuple[int, float, list[float]]:
    """Run CNN inference on a (1, 28, 28) tensor and return (digit, confidence%, all_probs%)."""
    input_batch = tensor.unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(input_batch)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, dim=1)

    predicted_digit = int(predicted_class.item())
    confidence_percent = float(confidence.item() * 100.0)
    all_probs = [float(p * 100.0) for p in probabilities.squeeze(0).cpu().tolist()]
    return predicted_digit, confidence_percent, all_probs


def print_results(title: str, digit: int, confidence: float, all_probs: list[float]) -> None:
    """Display the predicted digit, confidence, and all 10 class probabilities."""
    print(f"\n--- {title} ---")
    print(f"Predicted Digit: {digit}")
    print(f"Confidence:      {confidence:.2f}%")
    print("Class Probabilities (0-9):")
    for cls_idx, prob in enumerate(all_probs):
        print(f"  Digit {cls_idx}: {prob:6.2f}%")


def main() -> None:
    input_image_path = os.path.join(PROJECT_ROOT, "sample_images", "digit6_left_extended.png")
    checkpoint_path = os.path.join(PROJECT_ROOT, "models", "digit_cnn_augmented.pth")
    output_dir = os.path.join(PROJECT_ROOT, "experiments", "output")
    os.makedirs(output_dir, exist_ok=True)

    # 1. Shared preprocessing up to the 20x20 resized digit.
    resized_digit = extract_resized_digit(input_image_path)

    # 2. Create 28x28 canvases using Method A (geometric) and Method B (centre-of-mass).
    canvas_a = center_geometric(resized_digit)
    canvas_b = center_by_mass(resized_digit)

    # 3. Save both processed 28x28 images inside experiments/output/.
    output_a_path = os.path.join(output_dir, "method_a_geometric.png")
    output_b_path = os.path.join(output_dir, "method_b_center_of_mass.png")
    canvas_a.save(output_a_path)
    canvas_b.save(output_b_path)

    # 4. Convert both canvases to (1, 28, 28) tensors in [0.0, 1.0].
    to_tensor = transforms.ToTensor()
    tensor_a = to_tensor(canvas_a)
    tensor_b = to_tensor(canvas_b)

    # 5. Verify that Method A produces the exact same tensor as preprocess_image().
    reference_tensor = preprocess_image(input_image_path)
    matches_reference = torch.equal(tensor_a, reference_tensor)
    print("Method A matches preprocess_image() exactly:", matches_reference)
    if not matches_reference:
        raise AssertionError("Method A tensor does not match preprocess_image() output!")

    # 6. Print centre-of-mass coordinates before (Method A) and after (Method B) alignment.
    com_before = compute_center_of_mass(np.asarray(canvas_a))
    com_after = compute_center_of_mass(np.asarray(canvas_b))
    if com_before is not None:
        print(f"Centre of mass BEFORE alignment (Method A): ({com_before[0]:.2f}, {com_before[1]:.2f})")
    if com_after is not None:
        print(f"Centre of mass AFTER alignment  (Method B): ({com_after[0]:.2f}, {com_after[1]:.2f})")

    # 7. Load the existing trained augmented CNN checkpoint.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitCNN().to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # 8. Run inference on both preprocessed tensors and display full results.
    digit_a, conf_a, probs_a = run_inference(model, device, tensor_a)
    digit_b, conf_b, probs_b = run_inference(model, device, tensor_b)

    print_results("Method A: Existing Geometric Centering", digit_a, conf_a, probs_a)
    print_results("Method B: Centre-of-Mass Centering", digit_b, conf_b, probs_b)

    print(f"\nSaved Method A image to: {output_a_path}")
    print(f"Saved Method B image to: {output_b_path}")


if __name__ == "__main__":
    main()
