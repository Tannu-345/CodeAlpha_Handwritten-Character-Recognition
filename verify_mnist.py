from torchvision.datasets import MNIST


def main() -> None:
    dataset = MNIST(root="data", train=True, download=True)

    first_image, first_label = dataset[0]
    raw_first_image = dataset.data[0]

    print("Dataset download successful:", len(dataset) > 0)
    print("Total number of training images:", len(dataset))
    print("Shape of the first image:", tuple(raw_first_image.shape))
    print("Label of the first image:", first_label)
    print("Image data type:", raw_first_image.dtype, f"(PIL type: {type(first_image).__name__})")


if __name__ == "__main__":
    main()
