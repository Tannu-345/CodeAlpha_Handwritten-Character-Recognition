import torch
from models.cnn import DigitCNN


def main() -> None:
    # 1. Create an instance of our DigitCNN model.
    model = DigitCNN()

    # 2. Switch the model to evaluation mode (good practice for inference/testing).
    model.eval()

    # 3. Create a dummy batch of 4 grayscale images, each with shape (1, 28, 28).
    dummy_input = torch.randn(4, 1, 28, 28)

    # 4. Run a forward pass without tracking gradients to save memory and compute.
    with torch.no_grad():
        output = model(dummy_input)

    # 5. Count the total number of trainable parameters in the model.
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)

    # 6. Print the shapes and parameter count to verify the model works as expected.
    print("Input shape:", tuple(dummy_input.shape))
    print("Output shape:", tuple(output.shape))
    print("Total trainable parameters:", trainable_params)


if __name__ == "__main__":
    main()
