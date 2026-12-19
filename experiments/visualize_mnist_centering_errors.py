import os
import sys

import matplotlib.pyplot as plt
import torch
from torchvision import transforms
from torchvision.datasets import MNIST

# Ensure the project root is on sys.path so imports work from any working directory.
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

from experiments.mnist_centering_evaluation import (
    compute_center_of_mass,
    shift_image_integer,
)
from models.cnn import DigitCNN

# Specific MNIST test indices selected for visual error analysis.
TARGET_INDICES = [4575, 6740, 1112, 3448, 6755]


def predict_single(model: DigitCNN, device: torch.device, tensor_2d: torch.Tensor) -> tuple[int, float]:
    """Run inference on a (1, 28, 28) tensor and return (predicted_digit, confidence%)."""
    input_batch = tensor_2d.unsqueeze(0).to(device)
    with torch.no_grad():
        outputs = model(input_batch)
        probabilities = torch.softmax(outputs, dim=1)
        confidence, predicted_class = torch.max(probabilities, dim=1)
    return int(predicted_class.item()), float(confidence.item() * 100.0)


def main() -> None:
    data_dir = os.path.join(PROJECT_ROOT, "data")
    checkpoint_path = os.path.join(PROJECT_ROOT, "models", "digit_cnn_augmented.pth")
    output_dir = os.path.join(PROJECT_ROOT, "experiments", "output")
    os.makedirs(output_dir, exist_ok=True)
    output_image_path = os.path.join(output_dir, "mnist_centering_error_examples.png")

    # 1. Load the MNIST test dataset without downloading or PNG preprocessing.
    test_dataset = MNIST(
        root=data_dir,
        train=False,
        download=False,
        transform=transforms.ToTensor(),
    )

    # 2. Load the existing trained augmented CNN checkpoint.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = DigitCNN().to(device)
    state_dict = torch.load(checkpoint_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # 3. Create a 5-row by 2-column Matplotlib figure (Original vs. Shifted for each index).
    fig, axes = plt.subplots(len(TARGET_INDICES), 2, figsize=(8, 16))
    fig.suptitle(
        "MNIST Centering Error Analysis: Original (Method A) vs. Centre-of-Mass Shift (Method B)",
        fontsize=12,
        y=0.995,
    )

    # 4. Process each selected test image and plot both versions side by side.
    for row_idx, image_idx in enumerate(TARGET_INDICES):
        img_tensor_a, actual_label = test_dataset[image_idx]
        img_2d_a = img_tensor_a.squeeze(0).numpy()

        # Apply the exact same centre-of-mass shifting logic from mnist_centering_evaluation.py.
        com_before = compute_center_of_mass(img_2d_a)
        if com_before is None:
            dx, dy = 0, 0
            img_2d_b = img_2d_a.copy()
        else:
            dx = round(13.5 - com_before[0])
            dy = round(13.5 - com_before[1])
            img_2d_b, _ = shift_image_integer(img_2d_a, dx, dy)

        img_tensor_b = torch.from_numpy(img_2d_b).unsqueeze(0)

        # Run CNN inference on both versions.
        pred_a, conf_a = predict_single(model, device, img_tensor_a)
        pred_b, conf_b = predict_single(model, device, img_tensor_b)

        # Plot Method A (Original MNIST) in the left column.
        ax_left = axes[row_idx, 0]
        ax_left.imshow(img_2d_a, cmap="gray")
        ax_left.set_title(
            f"Idx {image_idx} | Actual: {actual_label}\n"
            f"Method A (Orig): Pred {pred_a} ({conf_a:.2f}%)",
            fontsize=10,
        )
        ax_left.axis("off")

        # Plot Method B (Centre-of-Mass Shifted) in the right column.
        ax_right = axes[row_idx, 1]
        ax_right.imshow(img_2d_b, cmap="gray")
        ax_right.set_title(
            f"Idx {image_idx} | Shift: ({dx:+d}, {dy:+d})\n"
            f"Method B (CoM): Pred {pred_b} ({conf_b:.2f}%)",
            fontsize=10,
        )
        ax_right.axis("off")

    plt.tight_layout()
    plt.savefig(output_image_path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved visualization to: {output_image_path}")


if __name__ == "__main__":
    main()
