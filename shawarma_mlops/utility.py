import numpy as np
from typing import TypedDict
from torch.utils.data import DataLoader
from shawarma_mlops.dataset import GlassVialDataset
from shawarma_mlops.model import SimpleCNN
from shawarma_mlops.config import(
    IMAGE_DATA_DIR, 
    METADATA_PATH, 
    INFERENCE_LOG_PATH,
    THRESHOLD,
    IMAGE_SIZE,
    TRANSFORM_MEAN,
    TRANSFORM_STD,
)

from pathlib import Path
import pandas as pd

import base64
import json
from datetime import datetime, timezone
from io import BytesIO
from typing import Any

from mlflow.pyfunc.model import PythonModel, PythonModelContext
from mlflow.types.type_hints import TypeFromExample
import torch
import torchvision.transforms as transforms  # type: ignore[import-untyped]
from PIL import Image
from torch import nn


class LogEntry(TypedDict):
    timestamp: str
    image_path: str
    prediction: int
    confidence: float
    raw_output: float


class PredictionResult(TypedDict):
    predictions: list[int | None]
    confidences: list[float | None]
    raw_outputs: list[float | None]
    num_samples: int


class SimpleLoggingWrapper(PythonModel):
    """Wrapper that logs inference requests and returns predictions."""

    def __init__(
        self,
        model: nn.Module | None = None,
        model_path: str | Path | None = None,
        log_path: str | Path = Path(INFERENCE_LOG_PATH),
        threshold: float = THRESHOLD,
    ) -> None:
        self.model = model
        self.model_path = model_path
        self.log_path = Path(log_path)
        self.threshold = threshold

        # Transform for preprocessing images (same as training, no augmentation)
        self.transform: transforms.Compose = transforms.Compose([
            transforms.Resize(IMAGE_SIZE),
            transforms.ToTensor(),
            transforms.Normalize(mean=TRANSFORM_MEAN, std=TRANSFORM_STD),
        ])

        # Device for inference
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Ensure log directory exists
        self.log_path.parent.mkdir(parents=True, exist_ok=True)

    def get_raw_model(self) -> nn.Module | None:
        """Return the underlying PyTorch model for direct access."""
        return self.model

    def load_context(self, context: PythonModelContext | None) -> None:
        """Called by MLflow when the model is loaded. Nothing to do when the
        model was pickled together with the wrapper."""
        print("Loading SimpleLoggingWrapper context...")
        if self.model is None:
            if self.model_path and Path(self.model_path).exists():
                checkpoint = torch.load(self.model_path, map_location=self.device, weights_only=False)
                self.model = self._create_model_from_checkpoint(checkpoint)
            else:
                raise FileNotFoundError("Could not find model file")
        self.model.to(self.device)
        self.model.eval()
        print("SimpleLoggingWrapper context loaded successfully!")

    def _create_model_from_checkpoint(self, checkpoint: dict[str, Any]) -> nn.Module:
        architecture = checkpoint.get('architecture', 'SimpleCNN')
        if architecture == 'SimpleCNN':
            model = SimpleCNN()
        else:
            raise ValueError(f"Unknown architecture: {architecture}")
        if 'model_state_dict' in checkpoint:
            model.load_state_dict(checkpoint['model_state_dict'])
        else:
            model.load_state_dict(checkpoint)
        return model

    def _get_timestamp_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def _log_request(self, request_data: LogEntry) -> None:
        """Append a request log entry to the JSON log file."""
        try:
            logs: list[Any] = []
            if self.log_path.exists():
                with open(self.log_path, 'r') as f:
                    try:
                        logs = json.load(f)
                        if not isinstance(logs, list):
                            logs = []
                    except json.JSONDecodeError:
                        logs = []

            logs.append(request_data)

            with open(self.log_path, 'w') as f:
                json.dump(logs, f, indent=2)
        except Exception as e:
            print(f"Warning: Failed to log request: {e}")

    def preprocess_image(self, image_input: str | bytes | Path) -> torch.Tensor:
        """Preprocess a single image: path, raw bytes or base64 string."""
        image: Image.Image
        path: Path | None
        if isinstance(image_input, bytes):
            image = Image.open(BytesIO(image_input)).convert('RGB')
        elif isinstance(image_input, str):
            path = None
            try:
                candidate = Path(image_input)
                if candidate.exists():
                    path = candidate
            except OSError:
                path = None
            if path is not None:
                image = Image.open(path).convert('RGB')
            else:
                # Treat as base64-encoded image data (the portable contract
                # for containerized serving)
                try:
                    decoded_bytes = base64.b64decode(image_input)
                    image = Image.open(BytesIO(decoded_bytes)).convert('RGB')
                except Exception as e:
                    raise ValueError(
                        f"Cannot process string input '{image_input[:50]}...': "
                        f"not an existing file path and not valid base64 image data: {e}"
                    )
        elif isinstance(image_input, Path):
            if image_input.exists():
                image = Image.open(image_input).convert('RGB')
            else:
                raise FileNotFoundError(f"File not found: {image_input}")
        else:
            raise TypeError(f"Unsupported image input type: {type(image_input)}. Expected str, Path, or bytes.")

        tensor: torch.Tensor = self.transform(image)
        return tensor.unsqueeze(0)

    def predict(  # type: ignore
        self,
        context: PythonModelContext | None,
        model_input: TypeFromExample,
    ) -> PredictionResult:
        """Make predictions on input data and log the request."""
        if self.model is None:
            self.load_context(context)

        image_inputs: Any

        # Handle different input formats
        if isinstance(model_input, dict):
            if 'instances' in model_input:
                image_inputs = model_input['instances']
            elif 'data' in model_input:
                image_inputs = model_input['data']
            else:
                # Try to extract inputs from any key
                for key, value in model_input.items():
                    if isinstance(value, (list, str, np.ndarray, bytes)) or isinstance(value, Path):
                        image_inputs = [value] if isinstance(value, (str, Path, np.ndarray, bytes)) else value
                        break
                else:
                    raise ValueError(f"Could not extract image inputs from input: {model_input}")
        elif isinstance(model_input, (list, tuple, np.ndarray)):
            image_inputs = model_input
        else:
            image_inputs = [model_input]

        if isinstance(image_inputs, np.ndarray):
            image_inputs = image_inputs.tolist()

        # Convert to flat list of inputs
        image_inputs_list: list[Any] = []
        for item in image_inputs:
            if isinstance(item, (list, tuple)):
                image_inputs_list.extend(item)
            else:
                image_inputs_list.append(item)
        image_inputs = image_inputs_list

        predictions: list[int | None] = []
        confidences: list[float | None] = []
        raw_outputs: list[float | None] = []

        timestamp = self._get_timestamp_iso()

        for image_input in image_inputs:
            try:
                image_tensor = self.preprocess_image(image_input)
                image_tensor = image_tensor.to(self.device)

                with torch.no_grad():
                    logit = self.model(image_tensor)  # type: ignore[misc]
                    prob = torch.sigmoid(logit).item()
                    pred = 1 if prob >= self.threshold else 0

                predictions.append(int(pred))
                confidences.append(round(float(prob), 4))
                raw_outputs.append(round(float(prob), 4))

                image_identifier = "<bytes>" if isinstance(image_input, bytes) else str(image_input)
                log_entry: LogEntry = {
                    'timestamp': timestamp,
                    'image_path': image_identifier,
                    'prediction': int(pred),
                    'confidence': float(prob),
                    'raw_output': float(prob),
                }
                self._log_request(log_entry)

            except Exception as e:
                print(f"Error processing image {image_input}: {e}")
                predictions.append(None)
                confidences.append(None)
                raw_outputs.append(None)

        return {
            'predictions': predictions,
            'confidences': confidences,
            'raw_outputs': raw_outputs,
            'num_samples': len(image_inputs),
        }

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