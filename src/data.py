import argparse
from pathlib import Path

import torch
from torch.utils.data import DataLoader, random_split
from torchvision.datasets import FashionMNIST
from torchvision.transforms import ToTensor

DATA_DIR = Path(__file__).resolve().parents[1] / "data"
GROUP_SEED = 1002
BATCH_SIZE = 128


def train_val_loaders(
    seed: int = GROUP_SEED,
    batch_size: int = BATCH_SIZE,
    root: Path = DATA_DIR,
) -> tuple[DataLoader, DataLoader]:
    """Split the official training data and shuffle only the training subset."""
    dataset = FashionMNIST(root, train=True, transform=ToTensor(), download=True)
    train, val = random_split(
        dataset, [55_000, 5_000], generator=torch.Generator().manual_seed(seed)
    )

    train_loader = DataLoader(
        train, batch_size=batch_size, shuffle=True,
        generator=torch.Generator().manual_seed(seed),
    )
    val_loader = DataLoader(val, batch_size=batch_size, shuffle=False)
    return train_loader, val_loader


def final_test_loader(batch_size: int = BATCH_SIZE, root: Path = DATA_DIR) -> DataLoader:
    """Load the held-out test set only when computing final report numbers."""
    test = FashionMNIST(root, train=False, transform=ToTensor(), download=True)
    return DataLoader(test, batch_size=batch_size, shuffle=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare and check Fashion-MNIST.")
    parser.add_argument("--seed", type=int, default=GROUP_SEED, help="Split and shuffle seed")
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()

    train, val = train_val_loaders(args.seed, args.batch_size)
    print(f"Seed {args.seed} | Train {len(train.dataset):,} | Validation {len(val.dataset):,}")
    images, labels = next(iter(train))
    print(f"Training batch {tuple(images.shape)} {images.dtype} | Labels {tuple(labels.shape)}")
    print(f"Batch pixel range [{images.min().item():.3f}, {images.max().item():.3f}]")


if __name__ == "__main__":
    main()
