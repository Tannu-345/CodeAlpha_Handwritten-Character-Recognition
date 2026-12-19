import torch
from torch.utils.data import DataLoader, random_split
from torchvision import transforms
from torchvision.datasets import MNIST


def get_data_loaders(
    data_dir: str = "data",
    batch_size: int = 64,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    # 1. Create a transform to convert PIL images into PyTorch tensors
    #    and scale pixel values from [0, 255] to [0.0, 1.0].
    transform = transforms.ToTensor()

    # 2. Load the full MNIST training dataset (60,000 images).
    full_train_dataset = MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=transform,
    )

    # 3. Split the 60,000 training images into 54,000 training and 6,000 validation images.
    #    Using a fixed random seed ensures the split is identical every time you run the script.
    generator = torch.Generator().manual_seed(seed)
    train_dataset, val_dataset = random_split(
        full_train_dataset,
        [54000, 6000],
        generator=generator,
    )

    # 4. Load the official MNIST test dataset (10,000 images).
    test_dataset = MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=transform,
    )

    # 5. Create DataLoaders to serve images in batches of 64.
    #    shuffle=True randomizes training order each epoch; validation/test keep a fixed order.
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def main() -> None:
    train_loader, val_loader, test_loader = get_data_loaders()

    # Print the total number of images in each split.
    print("Training images:", len(train_loader.dataset))
    print("Validation images:", len(val_loader.dataset))
    print("Test images:", len(test_loader.dataset))

    # Fetch the first batch from the training DataLoader and inspect its shapes.
    images, labels = next(iter(train_loader))
    print("First training batch images shape:", tuple(images.shape))
    print("First training batch labels shape:", tuple(labels.shape))


if __name__ == "__main__":
    main()
