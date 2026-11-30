import os
from pprint import pprint
import time

import mlflow
from mlflow.tracking.client import MlflowClient
from mlflow.entities.model_registry.model_version_status import ModelVersionStatus

from shawarma_mlops.config import(
    MLFLOW_ARTIFACT_LOCATION,
    MLFLOW_STATE_DIR,
    MLFLOW_TRACKING_URI
)


def setup_mlflow_tracking(experiment_name: str | None = None) -> None:
    """Point MLflow at the local state dir and create the experiment if needed."""
    os.makedirs(MLFLOW_STATE_DIR, exist_ok=True)
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)

    if experiment_name is None:
        return

    experiment = mlflow.get_experiment_by_name(experiment_name)
    if experiment is None:
        mlflow.create_experiment(experiment_name, artifact_location=str(MLFLOW_ARTIFACT_LOCATION))
    mlflow.set_experiment(experiment_name)


def wait_until_ready(
    model_name: str,
    model_version: str,
    max_attempts: int = 10
) -> bool:
    """Wait until the model version is READY in the registry."""
    client = mlflow.MlflowClient()
    for attempt in range(max_attempts):
        try:
            model_version_details = client.get_model_version(name=model_name, version=model_version)
            status = ModelVersionStatus.from_string(model_version_details.status)  # type: ignore[no-untyped-call]
            print(f"Model status: {ModelVersionStatus.to_string(status)}")  # type: ignore[no-untyped-call]
            if status == ModelVersionStatus.READY:
                print(f"Model {model_name} version {model_version} is READY")
                return True
        except Exception as e:
            print(f"Error checking model status (attempt {attempt + 1}/{max_attempts}): {e}")
        time.sleep(1)
    print(f"Model {model_name} version {model_version} did not become READY after {max_attempts} attempts")
    return False


def register_model_and_promote(
    run: mlflow.ActiveRun,
    model_uri: str,
    model_name: str
) -> None:
    model_uri = f"runs:/{run.info.run_id}/model_pyfunc"
    model_details = mlflow.register_model(model_uri=model_uri, name=model_name)
    wait_until_ready(model_details.name, model_details.version)

    print("Model registered successfully:")
    print(f"  Name: {model_details.name}")
    print(f"  Version: {model_details.version}")
    print(f"  Stage: {model_details.current_stage}")

    # Transition to staging
    client = MlflowClient()
    client.transition_model_version_stage(
        name=model_name,
        version=model_details.version,
        stage="Staging",
        archive_existing_versions=True,
    )
    client.set_model_version_tag(model_name, model_details.version, "deployed_to", "staging")
    client.set_model_version_tag(model_name, model_details.version, "task", "classification")
    client.set_registered_model_alias(name=model_name, alias="best", version=str(model_details.version))

    print(f"Successfully transitioned {model_name} version {model_details.version} to Staging")
    pprint(dict(model_details))
