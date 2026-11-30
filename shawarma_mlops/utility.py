import numpy as np
from typing import TypedDict
from torch.utils.data import DataLoader
from shawarma_mlops.dataset import GlassVialDataset
from shawarma_mlops.config import IMAGE_DATA_DIR, METADATA_PATH
from pathlib import Path
import pandas as pd

class ImageStats(TypedDict):
    mean: list[float]
    std: list[float]
    total_samples: int

def print_section_header(title: str) -> None:
    print("\n" + "=" * 50)
    print(title)
    print("=" * 50)

def calculate_image_statistics(data_loader: DataLoader[GlassVialDataset]) -> ImageStats:
    """Calculate mean and standard deviation per channel for a dataset."""
    print("Calculating image statistics...")

    total_mean = np.zeros(3)
    total_std = np.zeros(3)
    total_samples = 0

    for images, _ in data_loader:
        batch_images = images.numpy()
        batch_size = batch_images.shape[0]

        # Reshape to (batch_size, -1, 3) for channel-wise stats
        batch_images = batch_images.transpose(0, 2, 3, 1).reshape(batch_size, -1, 3)

        batch_mean = batch_images.mean(axis=1)
        batch_std = batch_images.std(axis=1)

        total_mean += batch_mean.sum(axis=0)
        total_std += batch_std.sum(axis=0)
        total_samples += batch_size

    overall_mean = (total_mean / total_samples).tolist()
    overall_std = (total_std / total_samples).tolist()

    print(f"Image statistics: Mean={overall_mean}, Std={overall_std}")
    return {
        "mean": overall_mean,
        "std": overall_std,
        "total_samples": total_samples,
    }

def load_image_dataset() -> list[tuple[str,int]]:
    """Load (image_path, label) pairs from the raw images and the metadata."""
    print(f"Loading image dataset from {IMAGE_DATA_DIR}")
    print(f"Using metadata from {METADATA_PATH}")

    if not Path(METADATA_PATH).exists():
        raise FileNotFoundError(f"Metadata file not found at {METADATA_PATH}")

    metadata = pd.read_csv(METADATA_PATH)
    print(f"Metadata loaded. Total entries: {len(metadata)}")

    image_dataset = []
    missing_files = []
    for _, row in metadata.iterrows():
        filename = row["filename"]
        label = int(row["class"])
        image_path = Path(IMAGE_DATA_DIR) / filename
        if image_path.exists():
            image_dataset.append((image_path, label))
        else:
            missing_files.append(filename)

    print(f"Loaded {len(image_dataset)} valid images with labels")
    if missing_files:
        print(f"Warning: {len(missing_files)} image files not found")

    return image_dataset