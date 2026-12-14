# from loguru import logger
# from tqdm import tqdm
import typer
import json
import sys
from pprint import pprint
from typing import Any
from shawarma_mlops.model import SimpleCNN
from shawarma_mlops.config import (
    SCHEDULER_PATIENCE,
    NUM_EPOCHS,
    LEARNING_RATE,
    RANDOM_STATE,
    THRESHOLD,
    EARLY_STOP_PATIENCE,
    BATCH_SIZE,
    NUM_CLASSES,
    DRIFT_BASELINE_STATS_PATH,
    PYTORCH_MODEL_PATH,
    MODEL_RESULTS_PATH,
    MODEL_NAME,
    EXPERIMENT_NAME,
)
from shawarma_mlops.mlflow_util import (
    setup_mlflow_tracking 
)
from shawarma_mlops.utility import (
    print_section_header,
    load_image_dataset,
    SimpleLoggingWrapper
)
from shawarma_mlops.pre_processing import (
    split_dataset,
    create_dataloaders
)


from shawarma_mlops.drift_detection import compute_baseline_statistics

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import cloudpickle # type: ignore[import-untyped]
# from torch.utils.data import DataLoader

import mlflow
from shawarma_mlops.mlflow_util import (
    wait_until_ready,
)
from mlflow import MlflowClient

from sklearn.metrics import ( # type: ignore[import-untyped]
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Device:", device)


def train_cnn_model(train_loader: Any, 
                    val_loader: Any,
                    num_epochs: int = NUM_EPOCHS, 
                    learning_rate: float = LEARNING_RATE, 
                    device:Any = device, 
                    random_seed: int = RANDOM_STATE) -> Any:
    """Train the SimpleCNN model on glass vial images."""
    print(f"\n{'='*60}")
    print("TRAINING CNN MODEL")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Epochs: {num_epochs}")
    print(f"Learning rate: {learning_rate}")
    print(f"Train batches: {len(train_loader)}")
    print(f"Val batches: {len(val_loader)}")

    torch.manual_seed(random_seed)
    np.random.seed(random_seed)

    model = SimpleCNN().to(device)

    # Weighted BCE-with-logits loss for binary classification. The dataset is
    # imbalanced, so the positive (defective) class is down-weighted by the
    # negative/positive count ratio to rebalance the loss.
    train_labels = train_loader.dataset.labels
    num_positive = int(sum(train_labels))
    num_negative = len(train_labels) - num_positive
    print(f"Training class counts: clean(0)={num_negative}, defective(1)={num_positive}")
    pos_weight = torch.tensor([num_negative / num_positive], dtype=torch.float32, device=device)
    print(f"Loss pos_weight: {pos_weight.item():.4f}")
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Halve the learning rate when validation macro-F1 plateaus
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=SCHEDULER_PATIENCE)

    history = {
        'train_loss': [], 'val_loss': [],
        'train_accuracy': [], 'val_accuracy': [],
        'train_f1': [], 'val_f1': [], 'val_f1_macro': [],
        'best_val_f1_macro': 0.0, 'best_model_state': None,
    }
    epochs_without_improvement = 0

    print("\nStarting training...")

    for epoch in range(num_epochs):
        # Training phase
        model.train()
        train_running_loss = 0.0
        train_correct = 0
        train_total = 0
        all_train_preds: list[Any] = []
        all_train_labels: list[Any] = []

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(device)
            labels = labels.float().to(device).view(-1, 1)

            # Forward pass (raw logits)
            logits = model(images)
            loss = criterion(logits, labels)

            # Backward pass and optimize
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Calculate metrics (logits -> probabilities)
            train_running_loss += loss.item()
            probs = torch.sigmoid(logits)
            predicted = (probs >= THRESHOLD).float().view(-1)
            train_total += labels.size(0)
            train_correct += (predicted == labels.view(-1)).sum().item()

            all_train_preds.extend(predicted.cpu().numpy())
            all_train_labels.extend(labels.cpu().numpy())

        epoch_train_loss = train_running_loss / len(train_loader)
        epoch_train_accuracy = train_correct / train_total
        epoch_train_f1 = f1_score(all_train_labels, all_train_preds, average='binary')

        # Validation phase
        model.eval()
        val_running_loss = 0.0
        val_correct = 0
        val_total = 0
        all_val_preds: list[Any] = []
        all_val_labels: list[Any] = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                labels = labels.float().to(device).view(-1, 1)

                logits = model(images)
                loss = criterion(logits, labels)

                val_running_loss += loss.item()
                probs = torch.sigmoid(logits)
                predicted = (probs >= THRESHOLD).float().view(-1)
                val_total += labels.size(0)
                val_correct += (predicted == labels.view(-1)).sum().item()

                all_val_preds.extend(predicted.cpu().numpy())
                all_val_labels.extend(labels.cpu().numpy())

        epoch_val_loss = val_running_loss / len(val_loader)
        epoch_val_accuracy = val_correct / val_total
        epoch_val_f1 = f1_score(all_val_labels, all_val_preds, average='binary')
        epoch_val_f1_macro = f1_score(all_val_labels, all_val_preds, average='macro')

        history['train_loss'].append(epoch_train_loss) # type: ignore[attr-defined]
        history['val_loss'].append(epoch_val_loss) # type: ignore[attr-defined]
        history['train_accuracy'].append(epoch_train_accuracy) # type: ignore[attr-defined]
        history['val_accuracy'].append(epoch_val_accuracy) # type: ignore[attr-defined]
        history['train_f1'].append(epoch_train_f1) # type: ignore[attr-defined]
        history['val_f1'].append(epoch_val_f1) # type: ignore[attr-defined]
        history['val_f1_macro'].append(epoch_val_f1_macro) # type: ignore[attr-defined]

        # Step the LR scheduler on validation macro-F1
        scheduler.step(epoch_val_f1_macro)

        # Save best model based on validation macro-F1
        if epoch_val_f1_macro > history['best_val_f1_macro']:
            history['best_val_f1_macro'] = epoch_val_f1_macro
            # Deep-copy the weights so the "best" state does not keep changing
            history['best_model_state'] = {
                key: value.detach().clone() for key, value in model.state_dict().items()
            }
            epochs_without_improvement = 0
        else:
            epochs_without_improvement += 1
            if epochs_without_improvement >= EARLY_STOP_PATIENCE:
                print(f"\nEarly stopping: no macro-F1 improvement for {EARLY_STOP_PATIENCE} consecutive epochs")
                break

        # Print epoch results
        print(f"Epoch [{epoch+1}/{num_epochs}] (lr={optimizer.param_groups[0]['lr']:.6f}):")
        print(f"  Train Loss: {epoch_train_loss:.4f} | Train Acc: {epoch_train_accuracy:.4f} ", end="")
        print(f"| Train F1: {epoch_train_f1:.4f}")
        print(f"  Val Loss: {epoch_val_loss:.4f} | Val Acc: {epoch_val_accuracy:.4f} ", end="")
        print(f"| Val F1: {epoch_val_f1:.4f} | Val Macro F1: {epoch_val_f1_macro:.4f}")

        # Log to MLflow (only if run is active)
        if mlflow.active_run():
            mlflow.log_metric("train_loss", epoch_train_loss, step=epoch)
            mlflow.log_metric("val_loss", epoch_val_loss, step=epoch)
            mlflow.log_metric("train_accuracy", epoch_train_accuracy, step=epoch)
            mlflow.log_metric("val_accuracy", epoch_val_accuracy, step=epoch)
            mlflow.log_metric("train_f1_score", epoch_train_f1, step=epoch)
            mlflow.log_metric("val_f1_score", epoch_val_f1, step=epoch)
            mlflow.log_metric("val_f1_macro", epoch_val_f1_macro, step=epoch)

    # Load best model weights
    if history['best_model_state'] is not None:
        model.load_state_dict(history['best_model_state']) # type: ignore[arg-type]
        print(f"\nRestored best model weights (best val macro F1: {history['best_val_f1_macro']:.4f})")

    print("\nTraining complete!")
    print(f"Best validation macro F1-score: {history['best_val_f1_macro']:.4f}")

    return model, history

# *******************

def evaluate_cnn_model(model: Any, 
                       test_loader: Any, 
                       device: Any = device, 
                       threshold: float = THRESHOLD) -> dict[str, Any]:
    """Evaluate the model on the test set: accuracy, F1, precision, recall, ROC-AUC."""
    print(f"\n{'='*60}")
    print("EVALUATING CNN MODEL")
    print(f"{'='*60}")
    print(f"Test batches: {len(test_loader)}")
    print(f"Threshold: {threshold}")

    model.eval()

    all_preds: Any = []
    all_labels: Any = []
    all_probs: Any = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.float().to(device).view(-1, 1)

            logits = model(images)
            probs: Any = torch.sigmoid(logits)

            probs = probs.cpu().numpy()
            preds = (probs >= threshold).astype(float).reshape(-1)

            all_probs.extend(probs)
            all_preds.extend(preds)
            all_labels.extend(labels.cpu().numpy())

    all_preds = np.array(all_preds)
    all_labels = np.array(all_labels)
    all_probs = np.array(all_probs)

    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds, average='binary')
    precision = precision_score(all_labels, all_preds, average='binary')
    recall = recall_score(all_labels, all_preds, average='binary')
    roc_auc = roc_auc_score(all_labels, all_probs)

    conf_matrix = confusion_matrix(all_labels, all_preds)
    class_report = classification_report(all_labels, all_preds, output_dict=True)

    print("\nTest Set Evaluation:")
    print(f"  Accuracy: {accuracy:.4f}")
    print(f"  F1-Score: {f1:.4f}")
    print(f"  Precision: {precision:.4f}")
    print(f"  Recall: {recall:.4f}")
    print(f"  ROC-AUC: {roc_auc:.4f}")
    print("\nConfusion Matrix:")
    print("  [[TN, FP],")
    print(f"   [FN, TP]] = {conf_matrix.tolist()}")
    print("\nClassification Report:")
    print(classification_report(all_labels, all_preds))

    # Log metrics to MLflow
    mlflow.log_metric("test_accuracy", accuracy)
    mlflow.log_metric("test_f1_score", f1)
    mlflow.log_metric("test_precision", precision)
    mlflow.log_metric("test_recall", recall)
    mlflow.log_metric("test_roc_auc", roc_auc)

    return {
        'accuracy': accuracy,
        'f1_score': f1,
        'precision': precision,
        'recall': recall,
        'roc_auc': roc_auc,
        'confusion_matrix': conf_matrix.tolist(),
        'classification_report': class_report,
    }


# *******************

def tune_threshold(model: Any, val_loader: Any, device: Any = device, threshold_range: Any = None) -> float:
    """Tune the classification thres    self.download_files_from_metadata(METADATA_PATH, IMAGE_DATA_DIR, "images/raw/")
    self.download_files_from_metadata(PROJ_ROOT / "data/test/metadata.csv", PROJ_ROOT / "data/test", "test/")hold to 
    maximize macro F1 on the validation set.

    Macro-F1 is used because maximizing the positive-class F1 alone rewards
    predicting "defective" for every image (defective is the majority class).
    """
    if threshold_range is None:
        # Fine grid: the model's probabilities can compress into a narrow band
        threshold_range = [round(t, 3) for t in np.arange(0.025, 0.976, 0.025)]

    print(f"\n{'='*60}")
    print("TUNING CLASSIFICATION THRESHOLD")
    print(f"{'='*60}")
    print(f"Threshold range: {threshold_range}")

    model.eval()

    all_probs: list[Any] = []
    all_labels: list[Any] = []

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.float().to(device).view(-1, 1)

            logits = model(images)

            all_probs.extend(torch.sigmoid(logits).cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

    all_probs = np.array(all_probs).flatten() # type: ignore[assignment]
    all_labels = np.array(all_labels) # type: ignore[assignment]

    best_threshold = THRESHOLD
    best_f1 = 0.0

    for t in threshold_range:
        preds = (all_probs >= t).astype(int)
        f1_macro = f1_score(all_labels, preds, average='macro')
        f1_positive = f1_score(all_labels, preds, average='binary')

        print(f"  Threshold {t}: MacroF1={f1_macro:.4f}, F1(defective)={f1_positive:.4f}, ", end="")
        print(f"Acc={accuracy_score(all_labels, preds):.4f}")

        if f1_macro > best_f1:
            best_f1 = f1_macro
            best_threshold = t

    print(f"\nOptimal threshold: {best_threshold} (macro F1-score: {best_f1:.4f})")

    # Log to MLflow
    mlflow.log_param("optimal_threshold", best_threshold)
    mlflow.log_metric("optimal_threshold_macro_f1", best_f1)

    return best_threshold

# *******************



app = typer.Typer()

@app.command()
def main() -> None:
    image_dataset = load_image_dataset()
    train_dataset, val_dataset, test_dataset = split_dataset(image_dataset)
    train_loader, val_loader, test_loader = create_dataloaders(train_dataset, val_dataset, test_dataset)

    print_section_header("CNN MODEL TRAINING")

    torch.manual_seed(RANDOM_STATE)
    np.random.seed(RANDOM_STATE)

    if mlflow.active_run():
        mlflow.end_run()
        print("Ended previous active MLflow run")
        
    setup_mlflow_tracking(experiment_name=EXPERIMENT_NAME)
    run = mlflow.start_run(run_name="training_notebook")

    # Log parameters to MLflow
    mlflow.log_param("model_architecture", "SimpleCNN")
    mlflow.log_param("batch_size", BATCH_SIZE)
    mlflow.log_param("num_epochs", NUM_EPOCHS)
    mlflow.log_param("learning_rate", LEARNING_RATE)
    mlflow.log_param("initial_threshold", THRESHOLD)
    mlflow.log_param("num_classes", NUM_CLASSES)
    mlflow.log_param("image_size", "64x64")
    mlflow.log_param("random_seed", RANDOM_STATE)

    # Log model architecture details
    model_params: Any = [p.numel() for p in SimpleCNN().parameters()]
    model_params = sum(model_params)
    trainable_params: Any = [p.numel() for p in SimpleCNN().parameters() if p.requires_grad]
    trainable_params = sum(trainable_params)
    mlflow.log_param("total_parameters", model_params)
    mlflow.log_param("trainable_parameters", trainable_params)

    cnn_model, training_history = train_cnn_model(
        train_loader, val_loader,
        num_epochs=NUM_EPOCHS,
        learning_rate=LEARNING_RATE,
        device=device,
        random_seed=RANDOM_STATE,
    )

    # Tune threshold on validation set
    optimal_threshold = tune_threshold(cnn_model, val_loader, device=device)

    # Evaluate on test set with optimal threshold
    test_results = evaluate_cnn_model(cnn_model, test_loader, device=device, threshold=optimal_threshold)

    baseline_stats = compute_baseline_statistics(cnn_model, 
                                                val_loader, 
                                                device, 
                                                feature_layer="fc1", 
                                                threshold=optimal_threshold
    )

    with open(DRIFT_BASELINE_STATS_PATH, 'w') as f:
        json.dump(baseline_stats, f, indent=2)
    print(f"Baseline statistics saved to {DRIFT_BASELINE_STATS_PATH}")

    # Log baseline statistics to MLflow
    mlflow.log_metric("baseline_image_mean_r", baseline_stats['image_statistics']['mean_r'])
    mlflow.log_metric("baseline_image_mean_g", baseline_stats['image_statistics']['mean_g'])
    mlflow.log_metric("baseline_image_mean_b", baseline_stats['image_statistics']['mean_b'])
    mlflow.log_metric("baseline_image_std_r", baseline_stats['image_statistics']['std_r'])
    mlflow.log_metric("baseline_image_std_g", baseline_stats['image_statistics']['std_g'])
    mlflow.log_metric("baseline_image_std_b", baseline_stats['image_statistics']['std_b'])
    mlflow.log_metric("baseline_class_0_count", baseline_stats['class_distribution']['class_0_count'])
    mlflow.log_metric("baseline_class_1_count", baseline_stats['class_distribution']['class_1_count'])
    mlflow.log_metric("baseline_confidence_mean", baseline_stats['confidence_statistics']['mean'])
    mlflow.log_metric("baseline_confidence_std", baseline_stats['confidence_statistics']['std'])
    mlflow.log_artifact(
        DRIFT_BASELINE_STATS_PATH, #type: ignore 
        "drift_detection",
    )

    # Save model state dict
    torch.save({
        'model_state_dict': cnn_model.state_dict(),
        'architecture': SimpleCNN.__name__,
        'input_shape': (3, 64, 64),
        'output_shape': (1,),
        'threshold': optimal_threshold,
        'num_classes': NUM_CLASSES,
    }, PYTORCH_MODEL_PATH)
    print(f"CNN model saved to {PYTORCH_MODEL_PATH}")

    # Save model results
    with open(MODEL_RESULTS_PATH, "w") as results_file:
        json.dump(test_results, results_file, indent=2)
    print(f"Model results saved to {MODEL_RESULTS_PATH}")

    mlflow.log_param("classification_threshold", optimal_threshold)

    # Log the pyfunc model with the SimpleLoggingWrapper as the model artifact
    wrapper = SimpleLoggingWrapper(model=cnn_model)
    mlflow.pyfunc.log_model("model_pyfunc", python_model=wrapper)
    print("Logged pyfunc model to the MLflow run")

    # model.pkl for the validator
    pkg_modules = [m for name, m in sys.modules.items() if name.startswith("shawarma_mlops")]
    for m in pkg_modules:
        cloudpickle.register_pickle_by_value(m)

    model_pkl_path = PYTORCH_MODEL_PATH.parent / "model.pkl"
    with open(model_pkl_path, "wb") as f:
        cloudpickle.dump(wrapper, f)

    for m in pkg_modules:
        cloudpickle.unregister_pickle_by_value(m)
    print(f"model.pkl saved to {model_pkl_path}")

    model_uri = f"runs:/{run.info.run_id}/model_pyfunc"
    model_details = mlflow.register_model(model_uri=model_uri, name=MODEL_NAME)
    wait_until_ready(model_details.name, model_details.version)

    print("Model registered successfully:")
    print(f"  Name: {model_details.name}")
    print(f"  Version: {model_details.version}")
    print(f"  Stage: {model_details.current_stage}")

    # Transition to staging
    client = MlflowClient()
    client.transition_model_version_stage(
        name=MODEL_NAME,
        version=model_details.version,
        stage="Staging",
        archive_existing_versions=True,
    )
    client.set_model_version_tag(MODEL_NAME, model_details.version, "deployed_to", "staging")
    client.set_model_version_tag(MODEL_NAME, model_details.version, "task", "classification")
    client.set_registered_model_alias(name=MODEL_NAME, alias="best", version=str(model_details.version))

    print(f"Successfully transitioned {MODEL_NAME} version {model_details.version} to Staging")
    pprint(dict(model_details))

    mlflow.end_run()

    print("TRAINING JOB COMPLETE")

if __name__ == "__main__":
    app()
