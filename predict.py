import os
import sys

import torch
from PIL import UnidentifiedImageError

from models.cnn import DigitCNN
from preprocess_input import preprocess_image


def main() -> None:
    # 1. Check that the user provided an image path on the command line.
    if len(sys.argv) < 2:
        print("Error: Missing image path.")
        print("Usage: python predict.py <path_to_digit_image>")
        sys.exit(1)

    image_path = sys.argv[1]

    # 2. Verify that the provided path exists and points to a file.
    if not os.path.isfile(image_path):
        print(f"Error: Image file not found at '{image_path}'")
        sys.exit(1)

    # 3. Preprocess the image into a (1, 28, 28) tensor; handle invalid image files.
    try:
        image_tensor = preprocess_image(image_path)
    except (UnidentifiedImageError, OSError) as exc:
        print(f"Error: Could not open '{image_path}' as a valid image ({exc}).")
        sys.exit(1)

    # 4. Choose GPU (CUDA) if available, otherwise fall back to CPU.
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # 5. Create the DigitCNN model, load the trained augmented weights, and set eval mode.
    model = DigitCNN().to(device)
    model_path = "models/digit_cnn_augmented.pth"
    state_dict = torch.load(model_path, map_location=device, weights_only=True)
    model.load_state_dict(state_dict)
    model.eval()

    # 6. Add a batch dimension: (1, 28, 28) -> (1, 1, 28, 28), then move to device.
    input_batch = image_tensor.unsqueeze(0).to(device)

    # 7. Run inference without tracking gradients.
    with torch.no_grad():
        outputs = model(input_batch)

        # 8. Convert raw output scores (logits) into probabilities that sum to 1.
        probabilities = torch.softmax(outputs, dim=1)

        # 9. Pick the digit class (0-9) with the highest probability.
        confidence, predicted_class = torch.max(probabilities, dim=1)

    predicted_digit = predicted_class.item()
    confidence_percent = confidence.item() * 100.0

    # 10. Display the prediction and confidence percentage.
    print(f"Predicted Digit: {predicted_digit}")
    print(f"Confidence: {confidence_percent:.2f}%")


if __name__ == "__main__":
    main()
