import csv
import os
import sys

import torch
from torchvision import transforms

# Ensure the project root is on sys.path so imports work from any working directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.compare_centering import (
    center_by_mass,
    center_geometric,
    extract_resized_digit,
    run_inference,
)
from models.cnn import DigitCNN

# Six original sample images (excluding processed_digit5.png) and their known labels.
SAMPLES = [
    ("sample_images/digit2.png", 2),
    ("sample_images/digit5.png", 5),
    ("sample_images/digit5_thick.png", 5),
    ("sample_images/digit6_left_extended.png", 6),
    ("sample_images/digit7.png", 7),
    ("sample_images/digit8.png", 8),
]


def main() -> None:
    checkpoint_path = os.path.join(PROJECT_ROOT, "models", "digit_cnn_augmented.pth")
    output_dir = os.path.join(PROJECT_ROOT, "experiments", "output")
    os.makedirs(output_dir, exist_ok=True)
    csv_output_path = os.path.join(output_dir, "batch_centering_comparison.csv")

    # 1. Load the existing trained augmented CNN checkpoint once for all images.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitCNN().to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    to_tensor = transforms.ToTensor()

    # 2. Counters for the summary report.
    total_images = len(SAMPLES)
    correct_a_count = 0
    correct_b_count = 0
    changed_count = 0
    corrected_by_b_count = 0
    broken_by_b_count = 0
    rows = []

    print("Running batch centering comparison (Method A: Geometric vs. Method B: Centre-of-Mass)\n")

    # 3. Evaluate each sample image with both centering methods.
    for rel_path, actual_label in SAMPLES:
        image_path = os.path.join(PROJECT_ROOT, rel_path)
        filename = os.path.basename(rel_path)

        # Apply the shared preprocessing up to the 20x20 resized digit.
        resized_digit = extract_resized_digit(image_path)

        # Generate Method A (geometric) and Method B (centre-of-mass) 28x28 canvases.
        canvas_a = center_geometric(resized_digit)
        canvas_b = center_by_mass(resized_digit)

        tensor_a = to_tensor(canvas_a)
        tensor_b = to_tensor(canvas_b)

        # Run CNN inference on both tensors using the same model weights.
        pred_a, conf_a, _ = run_inference(model, device, tensor_a)
        pred_b, conf_b, _ = run_inference(model, device, tensor_b)

        is_correct_a = pred_a == actual_label
        is_correct_b = pred_b == actual_label

        if is_correct_a:
            correct_a_count += 1
        if is_correct_b:
            correct_b_count += 1
        if pred_a != pred_b:
            changed_count += 1
        if not is_correct_a and is_correct_b:
            corrected_by_b_count += 1
        if is_correct_a and not is_correct_b:
            broken_by_b_count += 1

        print(
            f"{filename:26s} | Actual: {actual_label} | "
            f"Method A: {pred_a} ({conf_a:6.2f}%, {'OK' if is_correct_a else 'WRONG'}) | "
            f"Method B: {pred_b} ({conf_b:6.2f}%, {'OK' if is_correct_b else 'WRONG'})"
        )

        rows.append(
            {
                "filename": filename,
                "actual_label": actual_label,
                "method_a_pred": pred_a,
                "method_a_confidence": f"{conf_a:.2f}",
                "method_a_correct": is_correct_a,
                "method_b_pred": pred_b,
                "method_b_confidence": f"{conf_b:.2f}",
                "method_b_correct": is_correct_b,
            }
        )

    # 4. Save per-image results to CSV inside experiments/output/.
    fieldnames = [
        "filename",
        "actual_label",
        "method_a_pred",
        "method_a_confidence",
        "method_a_correct",
        "method_b_pred",
        "method_b_confidence",
        "method_b_correct",
    ]
    with open(csv_output_path, mode="w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    # 5. Print the overall comparison summary.
    acc_a = 100.0 * correct_a_count / total_images
    acc_b = 100.0 * correct_b_count / total_images

    print("\n--- Summary ---")
    print(f"Total images tested:                  {total_images}")
    print(f"Method A (Geometric) correct:         {correct_a_count}/{total_images} ({acc_a:.2f}%)")
    print(f"Method B (Centre-of-Mass) correct:    {correct_b_count}/{total_images} ({acc_b:.2f}%)")
    print(f"Predictions changed (A != B):         {changed_count}")
    print(f"Errors corrected by Method B:         {corrected_by_b_count}")
    print(f"Errors introduced by Method B:        {broken_by_b_count}")
    print(f"\nSaved CSV results to: {csv_output_path}")


if __name__ == "__main__":
    main()
