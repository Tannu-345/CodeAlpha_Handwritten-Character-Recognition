import torch
import torch.nn as nn
from sklearn.metrics import confusion_matrix

from data_loader import get_data_loaders
from models.cnn import DigitCNN


def main() -> None:
    # 1. Choose GPU (CUDA) if available, otherwise fall back to CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 2. Load the clean MNIST test DataLoader using the baseline data_loader.py.
    _, _, test_loader = get_data_loaders(seed=42)

    # 3. Create the DigitCNN model and move it to the selected device.
    model = DigitCNN().to(device)

    # 4. Load the augmented model weights from disk, mapped to the selected device.
    model_path = "models/digit_cnn_augmented.pth"
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)

    # 5. Switch the model to evaluation mode (disables training-only behavior).
    model.eval()

    # 6. Define the loss function to measure test loss.
    criterion = nn.CrossEntropyLoss()

    running_test_loss = 0.0
    test_correct = 0
    test_total = 0
    all_labels = []
    all_predictions = []

    # 7. Disable gradient tracking during evaluation to save memory and speed up inference.
    with torch.no_grad():
        for images, labels in test_loader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)
            running_test_loss += loss.item() * images.size(0)

            _, predicted = torch.max(outputs, dim=1)
            test_total += labels.size(0)
            test_correct += (predicted == labels).sum().item()

            all_labels.extend(labels.cpu().tolist())
            all_predictions.extend(predicted.cpu().tolist())

    # 8. Compute and print test loss, test accuracy, and correct/incorrect counts.
    avg_test_loss = running_test_loss / test_total
    test_accuracy = 100.0 * test_correct / test_total
    test_incorrect = test_total - test_correct

    print(f"Test Loss: {avg_test_loss:.4f}")
    print(f"Test Accuracy: {test_accuracy:.2f}% ({test_correct}/{test_total})")
    print(f"Correct Predictions: {test_correct}")
    print(f"Incorrect Predictions: {test_incorrect}")

    # 9. Generate and print the 10x10 confusion matrix for digits 0-9.
    cm = confusion_matrix(all_labels, all_predictions, labels=list(range(10)))
    print("\nConfusion Matrix (rows = actual digits 0-9, columns = predicted digits 0-9):")
    print(cm)


if __name__ == "__main__":
    main()
