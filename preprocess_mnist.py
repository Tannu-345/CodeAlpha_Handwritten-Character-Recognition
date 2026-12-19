import torchvision.transforms as transforms
from torchvision.datasets import MNIST


def main() -> None:
    # 1. Create a transform that converts PIL images into PyTorch tensors
    #    and scales pixel values from [0, 255] to [0.0, 1.0].
    transform = transforms.ToTensor()

    # 2. Load the MNIST training dataset from the data/ folder
    #    and apply the transformation to each image when accessed.
    dataset = MNIST(root="data", train=True, download=True, transform=transform)

    # 3. Get the first transformed image tensor and its corresponding digit label.
    first_image, first_label = dataset[0]

    # 4. Print the tensor properties and label to verify preprocessing.
    print("Shape of the first image tensor:", tuple(first_image.shape))
    print("Data type of the tensor:", first_image.dtype)
    print("Minimum pixel value:", first_image.min().item())
    print("Maximum pixel value:", first_image.max().item())
    print("First image's label:", first_label)


if __name__ == "__main__":
    main()
