from datetime import datetime, timedelta, timezone
from scipy.stats import ks_2samp
from pathlib import Path
import json
from typing import Any
import numpy as np
import numpy.typing as npt
from torch.utils.hooks import RemovableHandle
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from shawarma_mlops.config import (
    INFERENCE_LOG_PATH, 
    DRIFT_DEFAULT_DAYS, 
    DRIFT_BASELINE_STATS_PATH, 
    DRIFT_KS_PVALUE_THRESHOLD
)
from shawarma_mlops.dataset import GlassVialDataset

def load_inference_logs(log_path: Path = INFERENCE_LOG_PATH) -> list[dict[str, Any]]:
    """Load the inference log JSON file (may not exist yet)."""
    if not log_path.exists():
        print(f"Warning: Inference log not found at {log_path}")
        return []
    try:
        with open(log_path, "r") as f:
            logs = json.load(f)
            if not isinstance(logs, list):
                return []
            return logs
    except Exception as e:
        print(f"Warning: Failed to load inference log: {e}")
        return []


def filter_logs_by_time(logs: list[dict[str, Any]], days: int=DRIFT_DEFAULT_DAYS) -> list[dict[str, Any]]:
    """Only keep log entries from the last N days."""
    if not logs:
        return []
    cutoff = datetime.now(timezone.utc) - timedelta(days=days)
    filtered = []
    for log in logs:
        try:
            timestamp_str = log.get("timestamp", "")
            if timestamp_str:
                timestamp = datetime.fromisoformat(timestamp_str)
                if timestamp >= cutoff:
                    filtered.append(log)
        except (ValueError, TypeError):
            filtered.append(log)
    return filtered


def load_baseline_stats() -> dict[str,dict[str,Any]] | None:
    """Load the baseline statistics written during training."""
    if not DRIFT_BASELINE_STATS_PATH.exists():
        print(f"Warning: Baseline stats not found at {DRIFT_BASELINE_STATS_PATH}")
        return None 
    try:
        with open(DRIFT_BASELINE_STATS_PATH, "r") as f:
            return json.load(f) # type: ignore[no-any-return]
    except Exception as e:
        print(f"Warning: Failed to load baseline stats: {e}")
        return None 


def calculate_confidence_metrics(confidences: list[float]) -> dict[str, float]:
    confidences_array = np.array(confidences)
    return {
        "mean": float(np.mean(confidences_array)) if len(confidences_array) > 0 else 0.0,
        "std": float(np.std(confidences_array)) if len(confidences_array) > 0 else 0.0,
        "min": float(np.min(confidences_array)) if len(confidences_array) > 0 else 0.0,
        "max": float(np.max(confidences_array)) if len(confidences_array) > 0 else 0.0,
    }


def check_confidence_drift(current_confidences: list[float], baseline_stats: dict[str,dict[str,Any]]) -> dict[str, Any]:
    """KS test of the current confidence scores against the baseline."""
    if not baseline_stats or "confidence_statistics" not in baseline_stats:
        return {
            "ks_statistic": 0.0,
            "ks_pvalue": 1.0,
            "drift_detected": False,
            "threshold_ks": DRIFT_KS_PVALUE_THRESHOLD,
        }

    baseline = baseline_stats["confidence_statistics"]
    current_confidences_array = np.array(current_confidences)

    if len(current_confidences_array) < 2:
        return {
            "ks_statistic": 0.0,
            "ks_pvalue": 1.0,
            "drift_detected": False,
            "threshold_ks": DRIFT_KS_PVALUE_THRESHOLD,
        }

    baseline_mean = baseline["mean"]
    baseline_std = baseline["std"]
    current_mean = float(np.mean(current_confidences_array))

    baseline_samples = np.random.normal(baseline_mean, baseline_std, size=len(current_confidences_array))
    ks_statistic, ks_pvalue = ks_2samp(baseline_samples, current_confidences_array)

    mean_diff = abs(current_mean - baseline_mean)
    ks_drift = ks_pvalue < DRIFT_KS_PVALUE_THRESHOLD
    mean_drift = mean_diff > 0.1
    drift_detected = bool(ks_drift or mean_drift)

    return {
        "ks_statistic": float(ks_statistic),
        "ks_pvalue": float(ks_pvalue),
        "mean_diff": mean_diff,
        "current_mean": current_mean,
        "baseline_mean": baseline_mean,
        "drift_detected": drift_detected,
        "threshold_ks": DRIFT_KS_PVALUE_THRESHOLD,
        "threshold_mean": 0.1,
    }


def check_class_distribution_drift(predictions: list[int], baseline_stats: dict[str,dict[str,Any]]) -> dict[str, Any]:
    """KS test of the predicted class distribution against the baseline."""
    if not baseline_stats or "class_distribution" not in baseline_stats:
        return {
            "ks_statistic": 0.0,
            "ks_pvalue": 1.0,
            "drift_detected": False,
            "threshold_ks": DRIFT_KS_PVALUE_THRESHOLD,
        }

    baseline = baseline_stats["class_distribution"]
    baseline_total = baseline["total"]
    current_total = len(predictions)

    if current_total == 0:
        return {
            "ks_statistic": 0.0,
            "ks_pvalue": 1.0,
            "drift_detected": False,
            "threshold_ks": DRIFT_KS_PVALUE_THRESHOLD,
        }

    baseline_prop_0 = baseline["class_0_count"] / baseline_total
    baseline_prop_1 = baseline["class_1_count"] / baseline_total
    baseline_dist = np.array([baseline_prop_0, baseline_prop_1])

    baseline_samples = np.random.choice([0, 1], size=baseline_total, p=baseline_dist)
    ks_statistic, ks_pvalue = ks_2samp(baseline_samples, predictions)

    ks_drift = ks_pvalue < DRIFT_KS_PVALUE_THRESHOLD
    drift_detected = bool(ks_drift)

    return {
        "ks_statistic": float(ks_statistic),
        "ks_pvalue": float(ks_pvalue),
        "drift_detected": drift_detected,
        "threshold_ks": DRIFT_KS_PVALUE_THRESHOLD,
    }


def detect_drift(logs: list[dict[str, Any]], days: int = DRIFT_DEFAULT_DAYS, 
                 baseline_stats: dict[str,dict[str,Any]] | None = None) -> dict[str, Any]:
    """Main drift detection: confidences + class distribution."""
    filtered_logs = filter_logs_by_time(logs, days=days)

    if not filtered_logs:
        print(f"Warning: No inference logs found in the last {days} days")
        return {
            "overall_drift_detected": False,
            "num_samples": 0,
            "confidence_drift": None,
            "class_distribution_drift": None,
            "error": "No logs found",
        }

    confidences = []
    predictions = []
    for log in filtered_logs:
        if "confidence" in log and log["confidence"] is not None:
            confidences.append(float(log["confidence"]))
        if "prediction" in log and log["prediction"] is not None:
            predictions.append(int(log["prediction"]))

    num_samples = len(filtered_logs)

    confidence_results = check_confidence_drift(confidences, baseline_stats or {})
    class_dist_results = check_class_distribution_drift(predictions, baseline_stats or {})

    overall_drift = confidence_results.get("drift_detected", False) or class_dist_results.get("drift_detected", False)

    return {
        "overall_drift_detected": overall_drift,
        "num_samples": num_samples,
        "confidence_drift": confidence_results,
        "class_distribution_drift": class_dist_results,
        "confidence_stats": calculate_confidence_metrics(confidences),
        "class_distribution": {
            "class_0_count": predictions.count(0),
            "class_1_count": predictions.count(1),
            "total": len(predictions),
        },
    }


def compute_baseline_statistics(
        model: nn.Module, 
        data_loader: DataLoader[GlassVialDataset], 
        device: torch.device | str, 
        feature_layer: str = "fc1", 
        threshold: float | None = None,
) -> dict[str, Any]:
    """Compute baseline statistics for drift detection from a dataset."""
    print("\nComputing baseline statistics for drift detection...")
    print(f"Feature layer: {feature_layer}")

    model.eval()

    image_means : Any = []
    image_stds : Any = []
    class_counts : dict[int, int] = {0: 0, 1: 0}
    prediction_counts :  dict[int, int] = {0: 0, 1: 0}
    confidences : list[float] = []
    all_embeddings : list[npt.NDArray[np.float64]] = []

    # Get the feature extraction layer
    if hasattr(model, feature_layer):
        feature_extractor = getattr(model, feature_layer)
    else:
        raise ValueError(f"Model does not have layer '{feature_layer}'")

    # Hook to capture embeddings
    embeddings: list[npt.NDArray[np.float64]] = []
    def embedding_hook(module: nn.Module, input: tuple[torch.Tensor, ...], output: torch.Tensor) -> None:
        embeddings.append(output.detach().cpu().numpy())


    handle : RemovableHandle = feature_extractor.register_forward_hook(embedding_hook)

    try:
        with torch.no_grad():
            for batch_idx, (images, labels) in enumerate(data_loader):
                images = images.to(device)
                labels = labels.float().to(device).view(-1, 1)

                # Get predictions (logits -> probabilities)
                logits = model(images)
                probs = torch.sigmoid(logits).cpu().numpy().flatten()
                preds = (probs >= threshold).astype(int)

                # Compute image statistics (per channel)
                batch_mean = images.mean(dim=(0, 2, 3)).cpu().numpy()
                batch_std = images.std(dim=(0, 2, 3)).cpu().numpy()

                image_means.append(batch_mean)
                image_stds.append(batch_std)

                # Update class counts
                for label in labels.cpu().numpy().flatten():
                    class_counts[int(label)] += 1

                # Update prediction counts
                for pred in preds:
                    prediction_counts[int(pred)] += 1

                # Collect confidences
                confidences.extend(probs)

                # Get embeddings from the hook
                if embeddings:
                    all_embeddings.extend([e for e in embeddings])
                    embeddings.clear()

        # Compute final statistics
        image_means = np.array(image_means)
        image_stds = np.array(image_stds)

        baseline_stats: dict[str, Any] = {
            'image_statistics': {
                'mean_r': float(np.mean(image_means[:, 0])),
                'mean_g': float(np.mean(image_means[:, 1])),
                'mean_b': float(np.mean(image_means[:, 2])),
                'std_r': float(np.mean(image_stds[:, 0])),
                'std_g': float(np.mean(image_stds[:, 1])),
                'std_b': float(np.mean(image_stds[:, 2])),
            },
            'class_distribution': {
                'class_0_count': class_counts[0],
                'class_1_count': class_counts[1],
                'total': class_counts[0] + class_counts[1],
            },
            'prediction_distribution': {
                'pred_0_count': prediction_counts[0],
                'pred_1_count': prediction_counts[1],
                'total': prediction_counts[0] + prediction_counts[1],
            },
            'confidence_statistics': {
                'mean': float(np.mean(confidences)),
                'std': float(np.std(confidences)),
                'min': float(np.min(confidences)),
                'max': float(np.max(confidences)),
            },
            'embedding_statistics': {
                'mean': [],
                'std': [],
            },
        }

        # Compute embedding statistics if embeddings were captured
        if all_embeddings:
            all_embeddings_array = np.concatenate(all_embeddings, axis=0)
            embedding_mean = np.mean(all_embeddings_array, axis=0)
            embedding_std = np.std(all_embeddings_array, axis=0)
            baseline_stats['embedding_statistics'] = {
                'mean': embedding_mean.tolist(),
                'std': embedding_std.tolist(),
                'shape': int(all_embeddings_array.shape[1]),
            }

        print("Baseline statistics computed:")
        print(f"  Class distribution: 0={class_counts[0]}, 1={class_counts[1]}")
        print(f"  Confidence mean: {baseline_stats['confidence_statistics']['mean']:.4f}")
        if all_embeddings:
            print(f"  Embedding shape: {baseline_stats['embedding_statistics']['shape']}")

        return baseline_stats

    finally:
        handle.remove()
