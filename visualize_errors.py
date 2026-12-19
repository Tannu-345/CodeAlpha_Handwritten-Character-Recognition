import matplotlib.pyplot as plt
import torch

from data_loader import get_data_loaders
from models.cnn import DigitCNN


def main() -> None:
    # 1. Choose GPU (CUDA) if available, otherwise fall back to CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Load the test DataLoader using the existing helper function.
    _, _, test_loader = get_data_loaders(seed=42)

    # 3. Create the DigitCNN model and load the trained weights.
    model = DigitCNN().to(device)
    state_dict = torch.load("models/digit_cnn.pth", map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    # 4. Switch the model to evaluation mode.
    model.eval()

    max_errors_to_show = 12
    misclassified_samples = []

    # 5. Run inference without tracking gradients and collect the first 12 misclassified images.
    with torch.no_grad():
        for images, labels in test_loader:
            images_on_device = images.to(device)
            labels_on_device = labels.to(device)

            outputs = model(images_on_device)
            _, predicted = torch.max(outputs, dim=1)

            # Find indices in this batch where the prediction does not match the actual label.
            mismatch_mask = predicted != labels_on_device
            mismatch_indices = torch.nonzero(mismatch_mask, as_tuple=False).squeeze(dim=1)

            for idx in mismatch_indices.tolist():
                image_2d = images[idx].squeeze(0).cpu()
                actual_label = int(labels[idx].item())
                predicted_label = int(predicted[idx].cpu().item())

                misclassified_samples.append((image_2d, actual_label, predicted_label))
                if len(misclassified_samples) >= max_errors_to_show:
                    break

            if len(misclassified_samples) >= max_errors_to_show:
                break

    if not misclassified_samples:
        print("No misclassified images found in the test dataset!")
        return

    # 6. Display the collected misclassified images in a 3x4 grid using Matplotlib.
    fig, axes = plt.subplots(3, 4, figsize=(10, 8))
    fig.suptitle("First 12 Misclassified MNIST Test Images", fontsize=14)

    for i, ax in enumerate(axes.flat):
        if i < len(misclassified_samples):
            image_2d, actual_label, predicted_label = misclassified_samples[i]
            ax.imshow(image_2d, cmap="gray")
            ax.set_title(f"Actual: {actual_label} | Pred: {predicted_label}")
        ax.axis("off")

    plt.tight_layout()
    plt.savefig("misclassified_digits.png")
    plt.show()


if __name__ == "__main__":
    main()
