import torch
import torch.nn as nn


class DigitCNN(nn.Module):
    """A beginner-friendly Convolutional Neural Network for classifying 28x28 grayscale digits (0-9)."""

    def __init__(self) -> None:
        super().__init__()

        # First convolutional layer:
        # Takes a 1-channel (grayscale) 28x28 image and learns 32 feature maps.
        # kernel_size=3, padding=1 keeps the spatial size at 28x28.
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=32, kernel_size=3, padding=1)

        # ReLU activation introduces non-linearity so the network can learn complex patterns.
        self.relu1 = nn.ReLU()

        # Max pooling reduces spatial dimensions by half (28x28 -> 14x14)
        # by keeping only the strongest signal in each 2x2 region.
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Second convolutional layer:
        # Takes the 32 feature maps and learns 64 higher-level feature maps (14x14).
        self.conv2 = nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, padding=1)

        # Second ReLU activation for non-linearity.
        self.relu2 = nn.ReLU()

        # Second max pooling reduces spatial dimensions by half again (14x14 -> 7x7).
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)

        # Flatten converts the 3D feature maps (64 x 7 x 7) into a 1D vector of length 3136
        # so they can be fed into fully connected (linear) layers.
        self.flatten = nn.Flatten()

        # First fully connected layer:
        # Combines the 64 * 7 * 7 = 3136 extracted features into 128 hidden units.
        self.fc1 = nn.Linear(in_features=64 * 7 * 7, out_features=128)

        # ReLU activation for the hidden fully connected layer.
        self.relu3 = nn.ReLU()

        # Final output layer:
        # Maps the 128 hidden features to 10 output scores (one for each digit 0 through 9).
        self.fc2 = nn.Linear(in_features=128, out_features=10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Pass input through the first conv -> ReLU -> pooling block
        x = self.conv1(x)
        x = self.relu1(x)
        x = self.pool1(x)

        # Pass through the second conv -> ReLU -> pooling block
        x = self.conv2(x)
        x = self.relu2(x)
        x = self.pool2(x)

        # Flatten feature maps and pass through the fully connected classification head
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu3(x)
        x = self.fc2(x)

        return x
