import torch
import torch.nn as nn
import torch.optim as optim

from data_loader import get_data_loaders
from models.cnn import DigitCNN


def main() -> None:
    # 1. Set a fixed random seed so results are reproducible across runs.
    seed = 42
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    # 2. Choose GPU (CUDA) if available, otherwise fall back to CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # 3. Load the DataLoaders. We keep test_loader aside for final evaluation later.
    train_loader, val_loader, test_loader = get_data_loaders(seed=seed)

    # 4. Create the CNN model and move its parameters to the chosen device.
    model = DigitCNN().to(device)

    # 5. CrossEntropyLoss is standard for multi-class classification (digits 0-9).
    criterion = nn.CrossEntropyLoss()

    # 6. Adam optimizer updates the model's weights using the computed gradients.
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    num_epochs = 3
    best_val_accuracy = 0.0
    model_save_path = "models/digit_cnn.pth"

    # 7. Run the training loop for the specified number of epochs.
    for epoch in range(1, num_epochs + 1):
        # --- Training Phase ---
        model.train()  # Enable training behavior (e.g., gradient tracking)
        running_train_loss = 0.0
        train_correct = 0
        train_total = 0

        for images, labels in train_loader:
            # Move this batch of images and labels to the same device as the model.
            images, labels = images.to(device), labels.to(device)

            # Clear gradients from the previous step so they do not accumulate.
            optimizer.zero_grad()

            # Forward pass: compute predicted digit scores (logits).
            outputs = model(images)

            # Calculate how far the predictions are from the true labels.
            loss = criterion(outputs, labels)

            # Backward pass: compute gradients of the loss with respect to weights.
            loss.backward()

            # Update the model weights using the gradients.
            optimizer.step()

            # Accumulate loss and accuracy statistics for this batch.
            running_train_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, dim=1)
            train_total += labels.size(0)
            train_correct += (predicted == labels).sum().item()

        avg_train_loss = running_train_loss / train_total
        train_accuracy = 100.0 * train_correct / train_total

        # --- Validation Phase ---
        model.eval()  # Switch to evaluation mode
        running_val_loss = 0.0
        val_correct = 0
        val_total = 0

        # Disable gradient calculation during validation to save memory and time.
        with torch.no_grad():
            for images, labels in val_loader:
                images, labels = images.to(device), labels.to(device)

                outputs = model(images)
                loss = criterion(outputs, labels)

                running_val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs, dim=1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        avg_val_loss = running_val_loss / val_total
        val_accuracy = 100.0 * val_correct / val_total

        print(
            f"Epoch [{epoch}/{num_epochs}] | "
            f"Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}% | "
            f"Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy:.2f}%"
        )

        # Save the model weights whenever validation accuracy reaches a new best.
        if val_accuracy > best_val_accuracy:
            best_val_accuracy = val_accuracy
            torch.save(model.state_dict(), model_save_path)
            print(f"  -> Saved improved model to {model_save_path} (Val Acc: {val_accuracy:.2f}%)")


if __name__ == "__main__":
    main()
