"""
main.py

Trains a small fully-connected ANN on MNIST, with:
- DataLoader(num_workers=0) for Windows compatibility
- torch.set_num_threads(...) to use torch parallel threads
- Uses GPU if available, otherwise CPU
- Saves the model to mnist_ann.pth
- Prints test accuracy after training

Run: python main.py
"""

import os
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import torchvision
from torchvision import transforms


def get_device():
    """Return the best available device (GPU if available)."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


class MNIST_ANN(nn.Module):
    """Simple fully-connected feedforward network for MNIST."""
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Flatten(),
            nn.Linear(28 * 28, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(512, 256),
            nn.ReLU(inplace=True),
            nn.Dropout(0.2),
            nn.Linear(256, 10)
        )

    def forward(self, x):
        return self.net(x)


def train_one_epoch(model, device, dataloader, optimizer, criterion):
    """Train for one epoch and return average loss."""
    model.train()
    running_loss = 0.0
    for images, labels in dataloader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * images.size(0)

    return running_loss / len(dataloader.dataset)


def evaluate(model, device, dataloader):
    """Evaluate model accuracy on the test dataset."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            preds = outputs.argmax(dim=1)
            correct += (preds == labels).sum().item()
            total += labels.size(0)
    return (correct / total) * 100.0


def main():
    parser = argparse.ArgumentParser(description="Train MNIST ANN")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--model-out", type=str, default="mnist_ann.pth")
    parser.add_argument("--threads", type=int, default=os.cpu_count() or 1,
                        help="Number of intra-op threads for torch (useful for CPU parallelism).")
    args = parser.parse_args()

    torch.set_num_threads(args.threads)

    device = get_device()
    print(f"[{datetime.now():%Y-%m-%d %H:%M:%S}] Device: {device}, torch threads: {torch.get_num_threads()}")

    transform = transforms.Compose([
        transforms.ToTensor(),  # [0,1]
        transforms.Normalize((0.5,), (0.5,))  # (x-0.5)/0.5
    ])

    root = os.path.join(os.path.expanduser("~"), ".cache", "mnist")
    train_ds = torchvision.datasets.MNIST(root=root, train=True, download=True, transform=transform)
    test_ds = torchvision.datasets.MNIST(root=root, train=False, download=True, transform=transform)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True,
                              num_workers=0, pin_memory=torch.cuda.is_available())
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=0, pin_memory=torch.cuda.is_available())

    model = MNIST_ANN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=args.lr)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    best_acc = 0.0
    for epoch in range(1, args.epochs + 1):
        loss = train_one_epoch(model, device, train_loader, optimizer, criterion)
        test_acc = evaluate(model, device, test_loader)
        scheduler.step()

        print(f"Epoch {epoch}/{args.epochs} - Loss: {loss:.4f} - Test Accuracy: {test_acc:.2f}%")

        if test_acc > best_acc:
            best_acc = test_acc
            torch.save(model.state_dict(), args.model_out)

    torch.save(model.state_dict(), args.model_out)
    print(f"\nTraining finished. Best test accuracy: {best_acc:.2f}%")
    print(f"Model saved to: {os.path.abspath(args.model_out)}")


if __name__ == "__main__":
    main()
