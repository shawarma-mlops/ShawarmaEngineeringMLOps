''' All the pre-processing code can be found in this file, 
it needs some helper functions and dataset loader before it can run properly'''


import json

from loguru import logger
import numpy as np
import torch
from torch.utils.data import DataLoader
from torchvision import transforms # type: ignore[import-untyped]

from shawarma_mlops.config import (
    BATCH_SIZE,
    IMAGE_SIZE,
    IMAGE_STATISTICS_PATH,
    TRANSFORM_MEAN,
    TRANSFORM_STD,
)
from shawarma_mlops.dataset import GlassVialDataset
from shawarma_mlops.utility import calculate_image_statistics
from shawarma_mlops.utility import load_image_dataset




def define_transforms() -> tuple[transforms.transforms.Compose, transforms.transforms.Compose]:
    logger.info("Defining image transforms...")

    # Training transforms with data augmentation
    train_transforms = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(10),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=TRANSFORM_MEAN, std=TRANSFORM_STD),
    ])

    # Validation transforms (no augmentation)
    val_transforms = transforms.Compose([
        transforms.Resize(IMAGE_SIZE),
        transforms.ToTensor(),
        transforms.Normalize(mean=TRANSFORM_MEAN, std=TRANSFORM_STD),
    ])

    logger.info("Training transforms: Resize, flip, rotation, jitter, ToTensor, Normalize")
    logger.info("Validation transforms: Resize, ToTensor, Normalize")
    return train_transforms, val_transforms
    
def split_class(data:list[tuple[str,int]], train_ratio:float, val_ratio:float) \
    -> tuple[list[tuple[str,int]], list[tuple[str,int]], list[tuple[str,int]]]:
    total = len(data)
    train_size = int(total * train_ratio)
    val_size = int(total * val_ratio)
    train_data = data[:train_size]
    val_data = data[train_size:train_size + val_size]
    test_data = data[train_size + val_size:]
    return train_data, val_data, test_data
    
def split_dataset(image_dataset:list[tuple[str,int]], train_ratio:float=0.70, val_ratio:float=0.15, 
                  test_ratio:float=0.15, random_seed:float=42) -> \
                    tuple[list[tuple[str,int]],list[tuple[str,int]],list[tuple[str,int]]]:
    """Stratified split so both classes keep the same balance in every set."""
    logger.info(f"\nSplitting dataset into train ({train_ratio}), val ({val_ratio}), test ({test_ratio})...")

    np.random.seed(random_seed)
    torch.manual_seed(random_seed)

    class_0 = [(path, label) for path, label in image_dataset if label == 0]
    class_1 = [(path, label) for path, label in image_dataset if label == 1]
    logger.info(f"Class distribution before split: Class 0: {len(class_0)}, Class 1: {len(class_1)}")

    np.random.shuffle(class_0)
    np.random.shuffle(class_1)

    train_0, val_0, test_0 = split_class(class_0,train_ratio,val_ratio)
    train_1, val_1, test_1 = split_class(class_1,train_ratio,val_ratio)

    train_dataset = train_0 + train_1
    val_dataset = val_0 + val_1
    test_dataset = test_0 + test_1

    np.random.shuffle(train_dataset)
    np.random.shuffle(val_dataset)
    np.random.shuffle(test_dataset)

    logger.info("Split complete:")
    logger.info(f"  Training set: {len(train_dataset)} images")
    logger.info(f"  Validation set: {len(val_dataset)} images")
    logger.info(f"  Test set: {len(test_dataset)} images")

    train_labels = [label for _, label in train_dataset]
    val_labels = [label for _, label in val_dataset]
    test_labels = [label for _, label in test_dataset]
    logger.info(f"  Train - Class 0: {train_labels.count(0)}, Class 1: {train_labels.count(1)}")
    logger.info(f"  Val   - Class 0: {val_labels.count(0)}, Class 1: {val_labels.count(1)}")
    logger.info(f"  Test  - Class 0: {test_labels.count(0)}, Class 1: {test_labels.count(1)}")

    return train_dataset, val_dataset, test_dataset

def create_dataloaders(train_dataset:list[tuple[str,int]], val_dataset:list[tuple[str,int]], 
                       test_dataset:list[tuple[str,int]], batch_size:int=BATCH_SIZE) \
                    -> tuple[DataLoader[GlassVialDataset], 
                             DataLoader[GlassVialDataset], 
                             DataLoader[GlassVialDataset]]:
    logger.info(f"\nCreating DataLoaders with batch_size={batch_size}...")

    train_paths, train_labels = zip(*train_dataset) if train_dataset else ([], [])
    val_paths, val_labels = zip(*val_dataset) if val_dataset else ([], [])
    test_paths, test_labels = zip(*test_dataset) if test_dataset else ([], [])
    train_transforms, val_transforms = define_transforms()

    train_data = GlassVialDataset(list(train_paths), list(train_labels), train_transforms)
    val_data = GlassVialDataset(list(val_paths), list(val_labels), val_transforms)
    test_data = GlassVialDataset(list(test_paths), list(test_labels), val_transforms)

    # num_workers=0 keeps the DataLoader in-process (a class defined in a
    # notebook cannot be pickled to worker processes)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_data, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=True)

    logger.info(f"  Train: {len(train_loader)} batches")
    logger.info(f"  Val: {len(val_loader)} batches")
    logger.info(f"  Test: {len(test_loader)} batches")

    return train_loader, val_loader, test_loader

if __name__ == "__main__":
    train_transforms, val_transforms = define_transforms()
    image_dataset = load_image_dataset()
    train_dataset, val_dataset, test_dataset = split_dataset(image_dataset)
    train_loader, val_loader, test_loader = create_dataloaders(train_dataset, val_dataset, test_dataset)

    # Save the image statistics of the training set as an artifact
    image_stats = calculate_image_statistics(train_loader)
    with open(IMAGE_STATISTICS_PATH, "w") as f:
        json.dump(image_stats, f, indent=2)
    logger.success(f"Image statistics saved to {IMAGE_STATISTICS_PATH}")
