import os
import sys
import torch
from PIL import Image, ImageOps
from torchvision import transforms


def preprocess_image(image_path: str, debug: bool = False) -> torch.Tensor:
    """
    Prepare a handwritten digit image (black ink on white background)
    for an MNIST-trained CNN by returning a (1, 28, 28) tensor in [0, 1].
    """
    # 1. Open the image and convert it to 8-bit grayscale ('L' mode).
    image = Image.open(image_path).convert("L")

    # 2. Invert colors: MNIST digits are white (255) on a black (0) background,
    #    whereas normal handwriting/drawings are black on white.
    inverted = ImageOps.invert(image)

    # Threshold out faint background noise so only strong digit strokes remain white.
    inverted = inverted.point(lambda pixel: 255 if pixel > 80 else 0)

    # 3. Detect the bounding box around non-black pixels and crop empty margins.
    #    If the image is completely blank (bbox is None), keep it as-is.
    bbox = inverted.getbbox()
    if bbox is not None:
        cropped = inverted.crop(bbox)
    else:
        cropped = inverted

    # 4. Resize the cropped digit to fit within a 20x20 box while preserving
    #    its aspect ratio (so tall/narrow digits are not stretched).
    width, height = cropped.size
    scale = 20.0 / max(width, height)
    new_width = max(1, round(width * scale))
    new_height = max(1, round(height * scale))
    resized = cropped.resize((new_width, new_height), Image.Resampling.LANCZOS)

    # 5. Create a black 28x28 canvas and paste the resized digit in the center.
    canvas = Image.new("L", (28, 28), color=0)
    paste_x = (28 - new_width) // 2
    paste_y = (28 - new_height) // 2
    canvas.paste(resized, (paste_x, paste_y))

    # 6. Convert the 28x28 PIL image into a PyTorch tensor of shape (1, 28, 28)
    #    with pixel values scaled to [0.0, 1.0].
    to_tensor = transforms.ToTensor()
    tensor = to_tensor(canvas)

    if debug:
        print("Canvas extrema:", canvas.getextrema())
        print("Unique pixel values:", len(set(canvas.getdata())))

        os.makedirs("sample_images", exist_ok=True)
        canvas.save("sample_images/processed_digit5.png")

    return tensor


def main() -> None:
    if len(sys.argv) < 2:
        print("Usage: python preprocess_input.py <path_to_digit_image>")
        return

    image_path = sys.argv[1]
    tensor = preprocess_image(image_path, debug=True)

    print("Processed tensor shape:", tuple(tensor.shape))
    print("Tensor data type:", tensor.dtype)
    print("Minimum pixel value:", tensor.min().item())
    print("Maximum pixel value:", tensor.max().item())


if __name__ == "__main__":
    main()
