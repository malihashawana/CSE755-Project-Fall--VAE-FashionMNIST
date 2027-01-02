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
    split_seed: int | None = None,
) -> tuple[DataLoader, DataLoader]:

    """Load Fashion-MNIST and create reproducible train-validation splits."""

    dataset = FashionMNIST(
        root=root,
        train=True,
        transform=ToTensor(),
        download=True
    )

    # Keep backward compatibility with existing tests.
    if split_seed is None:
        split_seed = seed

    # Create training and validation subsets.
    train, val = random_split(
        dataset,
        [55_000, 5_000],
        generator=torch.Generator().manual_seed(split_seed)
    )

    # Shuffle training data using the training seed.
    train_loader = DataLoader(
        train,
        batch_size=batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(seed)
    )

    # Validation data must not be shuffled.
    val_loader = DataLoader(
        val,
        batch_size=batch_size,
        shuffle=False
    )

    return train_loader, val_loader


def final_test_loader(
    batch_size: int = BATCH_SIZE,
    root: Path = DATA_DIR
) -> DataLoader:

    """Load the held-out test set for final evaluation only."""

    test = FashionMNIST(
        root=root,
        train=False,
        transform=ToTensor(),
        download=True
    )

    return DataLoader(
        test,
        batch_size=batch_size,
        shuffle=False
    )


def main() -> None:

    parser = argparse.ArgumentParser(
        description="Prepare and check Fashion-MNIST."
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=GROUP_SEED,
        help="Training shuffle seed"
    )

    parser.add_argument(
        "--split-seed",
        type=int,
        default=None,
        help="Optional fixed train-validation split seed"
    )

    parser.add_argument(
        "--batch-size",
        type=int,
        default=BATCH_SIZE
    )

    args = parser.parse_args()

    train, val = train_val_loaders(
        seed=args.seed,
        batch_size=args.batch_size,
        split_seed=args.split_seed
    )

    actual_split_seed = (
        args.seed
        if args.split_seed is None
        else args.split_seed
    )

    print(f"Training seed: {args.seed}")
    print(f"Split seed: {actual_split_seed}")
    print(f"Training images: {len(train.dataset):,}")
    print(f"Validation images: {len(val.dataset):,}")

    images, labels = next(iter(train))

    print(f"Training batch: {tuple(images.shape)}")
    print(f"Image dtype: {images.dtype}")
    print(f"Labels shape: {tuple(labels.shape)}")

    print(
        f"Batch pixel range: "
        f"[{images.min().item():.3f}, "
        f"{images.max().item():.3f}]"
    )


if __name__ == "__main__":
    main()