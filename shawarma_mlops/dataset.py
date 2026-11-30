from pathlib import Path

from loguru import logger
from tqdm import tqdm
import typer
# import torch
from typing import Any
from torch.utils.data import Dataset
from collections.abc import Callable
from PIL import Image, ImageFile
from shawarma_mlops.config import PROCESSED_DATA_DIR, RAW_DATA_DIR

app = typer.Typer()


class GlassVialDataset(Dataset[Any]):
    """Loads vial images and their labels and applies the transform."""

    def __init__(self, image_paths : list[Path], labels : list[int], transform: Callable[[Any], Any] | None = None )\
          -> None:
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx : int) -> tuple[Image.Image | ImageFile.ImageFile, int]:

        image_path = self.image_paths[idx]
        label = self.labels[idx]

        with Image.open(image_path) as img:
            if img.mode != 'RGB':
                img = img.convert('RGB') #type: ignore[assignment]
            image = img.copy()

        if self.transform:
            image = self.transform(image)

        return image, label

@app.command()
def main(
    # ---- REPLACE DEFAULT PATHS AS APPROPRIATE ----
    input_path: Path = RAW_DATA_DIR / "dataset.csv",
    output_path: Path = PROCESSED_DATA_DIR / "dataset.csv",
    # ----------------------------------------------
) -> None:
    # ---- REPLACE THIS WITH YOUR OWN CODE ----
    logger.info("Processing dataset...")
    for i in tqdm(range(10), total=10):
        if i == 5:
            logger.info("Something happened for iteration 5.")
    logger.success("Processing dataset complete.")
    # -----------------------------------------


if __name__ == "__main__":
    app()
