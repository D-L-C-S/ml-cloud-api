import torch
from torch import nn

CLASS_NAMES = ["T-shirt/top", "Trouser", "Pullover", "Dress", "Coat",
               "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"]


class FashionCNN(nn.Module):
    """Small CNN for Fashion-MNIST: 1x28x28 grayscale input -> 10 class logits."""

    def __init__(self, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(1, 16, kernel_size=3, padding=1),   # -> 16x28x28
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> 16x14x14
            nn.Conv2d(16, 32, kernel_size=3, padding=1),  # -> 32x14x14
            nn.ReLU(),
            nn.MaxPool2d(2),                              # -> 32x7x7
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),                                 # -> 1568
            nn.Linear(32 * 7 * 7, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.classifier(self.features(x))


if __name__ == "__main__":
    model = FashionCNN()
    out = model(torch.randn(4, 1, 28, 28))
    print(out.shape)  # torch.Size([4, 10])
    print(sum(p.numel() for p in model.parameters()), "parameters")
