import torch
from torch.utils.data import DataLoader, Subset, random_split
from torchvision import transforms
from torchvision.datasets import MNIST


def get_augmented_data_loaders(
    data_dir: str = "data",
    batch_size: int = 64,
    seed: int = 42,
) -> tuple[DataLoader, DataLoader, DataLoader]:
    # 1. Training transform: apply random rotation and translation in a single affine transform
    #    before converting to tensor.
    train_transform = transforms.Compose(
        [
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1)),
            transforms.ToTensor(),
        ]
    )

    # 2. Validation and test transform: convert to tensor only (no random augmentation).
    eval_transform = transforms.ToTensor()

    # 3. Create two MNIST training dataset instances with different transforms
    #    so training images are augmented while validation images remain clean.
    train_full_dataset = MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=train_transform,
    )
    val_full_dataset = MNIST(
        root=data_dir,
        train=True,
        download=True,
        transform=eval_transform,
    )

    # 4. Compute the exact same 54,000 / 6,000 split indices as data_loader.py using seed=42.
    generator = torch.Generator().manual_seed(seed)
    train_split, val_split = random_split(
        range(len(train_full_dataset)),
        [54000, 6000],
        generator=generator,
    )

    # 5. Bind those exact indices to their respective transformed datasets.
    train_dataset = Subset(train_full_dataset, train_split.indices)
    val_dataset = Subset(val_full_dataset, val_split.indices)

    # 6. Load the official MNIST test dataset (10,000 images) without augmentation.
    test_dataset = MNIST(
        root=data_dir,
        train=False,
        download=True,
        transform=eval_transform,
    )

    # 7. Create DataLoaders.
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, val_loader, test_loader


def main() -> None:
    train_loader, val_loader, test_loader = get_augmented_data_loaders()

    print("Training images (augmented):", len(train_loader.dataset))
    print("Validation images (clean):", len(val_loader.dataset))
    print("Test images (clean):", len(test_loader.dataset))

    images, labels = next(iter(train_loader))
    print("First augmented training batch images shape:", tuple(images.shape))
    print("First augmented training batch labels shape:", tuple(labels.shape))


if __name__ == "__main__":
    main()
