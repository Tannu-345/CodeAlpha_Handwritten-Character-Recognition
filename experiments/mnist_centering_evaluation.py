import csv
import os
import sys

import numpy as np
import torch
from sklearn.metrics import confusion_matrix
from torch.utils.data import DataLoader, TensorDataset
from torchvision import transforms
from torchvision.datasets import MNIST

# Ensure the project root is on sys.path so imports work from any working directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from models.cnn import DigitCNN


def compute_center_of_mass(img_2d: np.ndarray) -> tuple[float, float] | None:
    """
    Compute the intensity-weighted (x, y) centre of mass of a 28x28 image
    using pixel coordinates from 0 to 27. Returns None if total intensity is zero.
    """
    arr = img_2d.astype(np.float64)
    total_intensity = float(arr.sum())
    if total_intensity <= 0.0:
        return None

    y_coords = np.arange(arr.shape[0], dtype=np.float64)[:, None]
    x_coords = np.arange(arr.shape[1], dtype=np.float64)[None, :]

    com_x = float((arr * x_coords).sum() / total_intensity)
    com_y = float((arr * y_coords).sum() / total_intensity)
    return com_x, com_y


def shift_image_integer(img_2d: np.ndarray, dx: int, dy: int) -> tuple[np.ndarray, int]:
    """
    Translate a 28x28 image by integer pixel offsets (dx, dy) with zero padding.
    No interpolation or resizing is performed.
    Returns (shifted_2d, clipped_nonzero_pixel_count).
    """
    height, width = img_2d.shape
    shifted = np.zeros_like(img_2d)

    # Determine overlapping source and destination regions within [0, 28).
    src_y_start = max(0, -dy)
    src_y_end = min(height, height - dy)
    dst_y_start = max(0, dy)
    dst_y_end = min(height, height + dy)

    src_x_start = max(0, -dx)
    src_x_end = min(width, width - dx)
    dst_x_start = max(0, dx)
    dst_x_end = min(width, width + dx)

    if src_y_start < src_y_end and src_x_start < src_x_end:
        shifted[dst_y_start:dst_y_end, dst_x_start:dst_x_end] = img_2d[
            src_y_start:src_y_end, src_x_start:src_x_end
        ]

    # Count how many non-zero digit pixels were lost outside the 28x28 boundary.
    original_nonzero = int((img_2d > 0.0).sum())
    shifted_nonzero = int((shifted > 0.0).sum())
    clipped_pixels = max(0, original_nonzero - shifted_nonzero)

    return shifted, clipped_pixels


def run_batched_inference(
    model: DigitCNN,
    device: torch.device,
    images_tensor: torch.Tensor,
    batch_size: int = 256,
) -> tuple[list[int], list[float]]:
    """Run batched inference on (N, 1, 28, 28) images and return (predictions, confidences%)."""
    loader = DataLoader(TensorDataset(images_tensor), batch_size=batch_size, shuffle=False)
    predictions: list[int] = []
    confidences: list[float] = []

    with torch.no_grad():
        for (batch_images,) in loader:
            batch_images = batch_images.to(device)
            outputs = model(batch_images)
            probabilities = torch.softmax(outputs, dim=1)
            max_probs, pred_classes = torch.max(probabilities, dim=1)

            predictions.extend(pred_classes.cpu().tolist())
            confidences.extend((max_probs * 100.0).cpu().tolist())

    return predictions, confidences


def save_confusion_matrix_csv(cm: np.ndarray, filepath: str) -> None:
    """Save a 10x10 confusion matrix as a labeled CSV file."""
    with open(filepath, mode="w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        header = ["actual \\ predicted"] + [str(d) for d in range(10)]
        writer.writerow(header)
        for digit in range(10):
            writer.writerow([str(digit)] + cm[digit].tolist())


def main() -> None:
    data_dir = os.path.join(PROJECT_ROOT, "data")
    checkpoint_path = os.path.join(PROJECT_ROOT, "models", "digit_cnn_augmented.pth")
    output_dir = os.path.join(PROJECT_ROOT, "experiments", "output")
    os.makedirs(output_dir, exist_ok=True)

    # 1. Load the official MNIST test dataset (10,000 images, already 28x28 white-on-black).
    test_dataset = MNIST(
        root=data_dir,
        train=False,
        download=False,
        transform=transforms.ToTensor(),
    )

    num_images = len(test_dataset)
    print(f"Loaded MNIST test dataset: {num_images} images")

    # 2. Prepare Method A (original) and Method B (centre-of-mass shifted) tensors.
    tensors_a = []
    tensors_b = []
    actual_labels: list[int] = []

    com_before_list: list[tuple[float, float]] = []
    com_after_list: list[tuple[float, float]] = []
    shifts_x: list[int] = []
    shifts_y: list[int] = []
    clipped_pixel_counts: list[int] = []

    for img_tensor, label in test_dataset:
        actual_labels.append(int(label))
        tensors_a.append(img_tensor)

        # Extract the 28x28 float array in [0.0, 1.0].
        img_2d = img_tensor.squeeze(0).numpy()
        com_before = compute_center_of_mass(img_2d)

        if com_before is None:
            dx, dy = 0, 0
            shifted_2d = img_2d.copy()
            clipped_pixels = 0
            com_before_list.append((13.5, 13.5))
            com_after_list.append((13.5, 13.5))
        else:
            com_x, com_y = com_before
            dx = round(13.5 - com_x)
            dy = round(13.5 - com_y)
            shifted_2d, clipped_pixels = shift_image_integer(img_2d, dx, dy)
            com_after = compute_center_of_mass(shifted_2d) or (13.5, 13.5)

            com_before_list.append((com_x, com_y))
            com_after_list.append(com_after)

        shifts_x.append(dx)
        shifts_y.append(dy)
        clipped_pixel_counts.append(clipped_pixels)
        tensors_b.append(torch.from_numpy(shifted_2d).unsqueeze(0))

    batch_tensor_a = torch.stack(tensors_a, dim=0)
    batch_tensor_b = torch.stack(tensors_b, dim=0)

    # 3. Load the existing trained augmented CNN checkpoint.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    model = DigitCNN().to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # 4. Run batched inference on both Method A and Method B.
    preds_a, confs_a = run_batched_inference(model, device, batch_tensor_a)
    preds_b, confs_b = run_batched_inference(model, device, batch_tensor_b)

    # 5. Compute comparison metrics.
    correct_a = sum(int(p == y) for p, y in zip(preds_a, actual_labels))
    correct_b = sum(int(p == y) for p, y in zip(preds_b, actual_labels))
    incorrect_a = num_images - correct_a
    incorrect_b = num_images - correct_b

    acc_a = 100.0 * correct_a / num_images
    acc_b = 100.0 * correct_b / num_images

    avg_conf_a = float(np.mean(confs_a))
    avg_conf_b = float(np.mean(confs_b))

    changed_preds = sum(int(pa != pb) for pa, pb in zip(preds_a, preds_b))
    corrected_by_b = sum(
        int((pa != y) and (pb == y))
        for pa, pb, y in zip(preds_a, preds_b, actual_labels)
    )
    introduced_by_b = sum(
        int((pa == y) and (pb != y))
        for pa, pb, y in zip(preds_a, preds_b, actual_labels)
    )

    # Centre-of-mass alignment and boundary clipping statistics.
    dist_before = [
        np.hypot(cx - 13.5, cy - 13.5) for cx, cy in com_before_list
    ]
    dist_after = [
        np.hypot(cx - 13.5, cy - 13.5) for cx, cy in com_after_list
    ]
    images_with_clipping = sum(1 for c in clipped_pixel_counts if c > 0)
    total_clipped_pixels = sum(clipped_pixel_counts)

    # 6. Generate confusion matrices (0-9).
    labels_range = list(range(10))
    cm_a = confusion_matrix(actual_labels, preds_a, labels=labels_range)
    cm_b = confusion_matrix(actual_labels, preds_b, labels=labels_range)

    # 7. Save per-image CSV results and confusion matrices.
    results_csv_path = os.path.join(output_dir, "mnist_centering_results.csv")
    cm_a_csv_path = os.path.join(output_dir, "mnist_confusion_matrix_method_a.csv")
    cm_b_csv_path = os.path.join(output_dir, "mnist_confusion_matrix_method_b.csv")

    with open(results_csv_path, mode="w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "image_index",
            "actual_label",
            "method_a_pred",
            "method_a_confidence",
            "method_a_correct",
            "method_b_pred",
            "method_b_confidence",
            "method_b_correct",
            "com_x_before",
            "com_y_before",
            "shift_dx",
            "shift_dy",
            "com_x_after",
            "com_y_after",
            "clipped_pixels",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for idx in range(num_images):
            writer.writerow(
                {
                    "image_index": idx,
                    "actual_label": actual_labels[idx],
                    "method_a_pred": preds_a[idx],
                    "method_a_confidence": f"{confs_a[idx]:.4f}",
                    "method_a_correct": preds_a[idx] == actual_labels[idx],
                    "method_b_pred": preds_b[idx],
                    "method_b_confidence": f"{confs_b[idx]:.4f}",
                    "method_b_correct": preds_b[idx] == actual_labels[idx],
                    "com_x_before": f"{com_before_list[idx][0]:.4f}",
                    "com_y_before": f"{com_before_list[idx][1]:.4f}",
                    "shift_dx": shifts_x[idx],
                    "shift_dy": shifts_y[idx],
                    "com_x_after": f"{com_after_list[idx][0]:.4f}",
                    "com_y_after": f"{com_after_list[idx][1]:.4f}",
                    "clipped_pixels": clipped_pixel_counts[idx],
                }
            )

    save_confusion_matrix_csv(cm_a, cm_a_csv_path)
    save_confusion_matrix_csv(cm_b, cm_b_csv_path)

    # 8. Print complete summary report.
    print("\n=== Classification Results ===")
    print(
        f"Method A (Original MNIST):       "
        f"{correct_a}/{num_images} correct ({acc_a:.2f}%), "
        f"{incorrect_a} incorrect, Avg Confidence: {avg_conf_a:.2f}%"
    )
    print(
        f"Method B (Centre-of-Mass Shift): "
        f"{correct_b}/{num_images} correct ({acc_b:.2f}%), "
        f"{incorrect_b} incorrect, Avg Confidence: {avg_conf_b:.2f}%"
    )
    print(f"Changed predictions (A != B):    {changed_preds}")
    print(f"Errors corrected by Method B:    {corrected_by_b}")
    print(f"Errors introduced by Method B:   {introduced_by_b}")

    print("\n=== Centre-of-Mass Alignment & Boundary Clipping ===")
    print(
        f"Mean distance from (13.5, 13.5) BEFORE shift: "
        f"{np.mean(dist_before):.4f} px (max: {np.max(dist_before):.4f} px)"
    )
    print(
        f"Mean distance from (13.5, 13.5) AFTER shift:  "
        f"{np.mean(dist_after):.4f} px (max: {np.max(dist_after):.4f} px)"
    )
    print(f"Images with boundary clipping:   {images_with_clipping}/{num_images}")
    print(f"Total non-zero pixels clipped:   {total_clipped_pixels}")

    print("\n=== Confusion Matrix: Method A (Original MNIST) ===")
    print(cm_a)
    print("\n=== Confusion Matrix: Method B (Centre-of-Mass Shift) ===")
    print(cm_b)

    print(f"\nSaved per-image results CSV to: {results_csv_path}")
    print(f"Saved Method A confusion matrix to: {cm_a_csv_path}")
    print(f"Saved Method B confusion matrix to: {cm_b_csv_path}")


if __name__ == "__main__":
    main()
