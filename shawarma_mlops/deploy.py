from mlflow.tracking import MlflowClient
import mlflow
import time
import typer
from typing import Any
import shutil
import tempfile
from datetime import datetime, timezone
from shawarma_mlops.config import (
    MODEL_NAME,
    EXPERIMENT_NAME,
    ARTIFACT_PATH,
    MODEL_PATH,
)
from shawarma_mlops.mlflow_util import setup_mlflow_tracking
import json
from loguru import logger
from pathlib import Path


client = MlflowClient()
# app = FastAPI(docs_url=None, openapi_url=None, redoc_url=None)
def get_production_model(
        client : Any = client, 
        model_name: str = MODEL_NAME
) -> tuple[str | None, str | None, str | None]:
    """Fetch the current production model, by alias or by stage.

    Returns (model_uri, version, run_id) or (None, None, None) if there is
    no model in production yet.
    """
    # First, try to get the model with the alias "Production"
    try:
        model = client.get_model_version_by_alias(name=model_name, alias="Production")
        if model:
            print('Production model name: ', model_name)
            print('Production model version:', model.version)
            print('Production model run id:', model.run_id)
            return f"models:/{model_name}@Production", model.version, model.run_id
    except Exception:
        pass

    # Fall back to checking stage="Production"
    for model in client.search_model_versions(f"name='{model_name}'"):
        if dict(model).get('current_stage') == 'Production':
            print('Production model name: ', model_name)
            print('Production model version:', model.version)
            print('Production model run id:', model.run_id)
            return f"models:/{model_name}/{model.version}", model.version, model.run_id

    print('No model in production')
    return None, None, None

def wait_for_deployment(
        model_name : str, 
        version : str, 
        stage : str ='Staging', 
        max_attempts : int = 20
) -> bool:
    status = False
    for attempt in range(max_attempts):
        model_version_details = dict(client.get_model_version(name=model_name, version=version))
        if model_version_details['current_stage'] == stage:
            print(f'Transition completed to {stage}')
            status = True
            break
        else:
            print(f"Waiting for transition to {stage} (current: {model_version_details['current_stage']})")
            time.sleep(2)
    return status


def resolve_model_uri(
        model_name : str = MODEL_NAME, 
        experiment_name : str = EXPERIMENT_NAME, 
        artifact_path : str = ARTIFACT_PATH
) -> tuple[Any, str]:
    """Resolve which model to serve: Production alias, else the newest
    registered version, else the latest run's artifact."""
    try:
        mv = client.get_model_version_by_alias(name=model_name, alias="Production")
        source = getattr(mv, "source", None) or mv.storage_location #type: ignore
        return source, f"{model_name} version {mv.version} (Production alias)"
    except Exception:
        pass

    try:
        versions = client.search_model_versions(f"name='{model_name}'")
        if versions:
            mv = max(versions, key=lambda v: int(v.version))
            source = getattr(mv, "source", None) or mv.storage_location #type: ignore
            return source, f"{model_name} version {mv.version} (newest registered; no Production alias)"
    except Exception:
        pass

    runs = mlflow.search_runs(experiment_names=[experiment_name], max_results=1, order_by=["start_time DESC"])
    if runs.empty:
        raise RuntimeError(f"""No registered {model_name} model 
                           and no runs in experiment {experiment_name} - nothing to export""")
    return f"runs:/{runs.iloc[0].run_id}/{artifact_path}", "latest run artifact (nothing registered)"

def get_best_training_run(experiment_name : str = EXPERIMENT_NAME) -> Any:
    # The best run of the experiment is the one with the highest test F1-score
    experiment = mlflow.get_experiment_by_name(experiment_name)
    experiment_best = mlflow.search_runs(
        experiment_ids=[experiment.experiment_id], #type: ignore
        order_by=["metrics.test_f1_score DESC"],
        max_results=1,
    ).iloc[0]
    print("Best run:", experiment_best["run_id"])
    print("Test F1-score:", experiment_best.get("metrics.test_f1_score"))
    return experiment_best

def select_run(best_run : Any, prod_run_id: str | None) -> Any:
    """Return the run ID to promote, or None to keep the current production model."""
    if prod_run_id is None:
        return best_run["run_id"]

    new_score = best_run.get("metrics.test_f1_score")
    prod_score = client.get_run(prod_run_id).data.metrics.get("test_f1_score")
    print(f"New: {new_score} | Production: {prod_score}")

    if prod_score is None or new_score > prod_score:
        return best_run["run_id"]
    return None

def promote_model(
        client : MlflowClient = client, 
        model_name : str = MODEL_NAME, 
        run_id : str | None = None
) -> str:
    """Register the run's model if needed and move it to Production."""
    versions = [
        mv for mv in client.search_model_versions(f"name='{model_name}'") if mv.run_id == run_id
    ]
    if not versions:
        logger.info("Run was not registered yet, registering it now")
        model_details = mlflow.register_model(f"runs:/{run_id}/{ARTIFACT_PATH}", name=model_name)
        version = model_details.version
    else:
        version = versions[0].version

    logger.info("Promoting {} version {}", model_name, version)

    # Always via Staging
    current_stage = client.get_model_version(name=model_name, version=version).current_stage
    if current_stage != "Staging":
        client.transition_model_version_stage(
            name=model_name, version=version, stage="Staging", archive_existing_versions=True
        )
        wait_for_deployment(model_name, version, "Staging")

    client.transition_model_version_stage(
        name=model_name, version=version, stage="Production", archive_existing_versions=True
    )
    wait_for_deployment(model_name, version, "Production")
    client.set_registered_model_alias(name=model_name, alias="Production", version=str(version))
    client.set_model_version_tag(model_name, version, "deployed_to", "production")
    logger.info("{} version {} is now in Production", model_name, version)
    return version



def model_export(
        export_dir: str | Path = MODEL_PATH, 
        model_uri : str | None = None, 
        model_name : str = MODEL_NAME, 
        fallback_version: Any = None
) -> None:
    """Exports model to a folder, and writes version related info for /version endpoint"""
    Path(export_dir).parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=Path(export_dir).parent) as tmp:
        download_dir = mlflow.artifacts.download_artifacts(artifact_uri=model_uri, dst_path=tmp)
        if Path(export_dir).exists():
            shutil.rmtree(export_dir)
        shutil.move(str(download_dir), export_dir)
    print(f"  Exported to: {Path(export_dir).resolve()}")

    # Bake the version info into the export for the /version endpoint
    version_info: dict[str, str | None]
    try:
        prod_mv = client.get_model_version_by_alias(name=model_name, alias="Production")
        trained_at = datetime.fromtimestamp(
            client.get_run(prod_mv.run_id).info.start_time / 1000, #type: ignore
            tz=timezone.utc).isoformat()
        version_info = {"model_version": str(prod_mv.version), "trained_at": trained_at}
    except Exception:
        version_info = {"model_version": str(fallback_version), "trained_at": None}

    with open(Path(export_dir) / "version.json", "w") as f:
        json.dump(version_info, f, indent=2)

app = typer.Typer()
@app.command()
def main() -> None:
    """Select the best model, promote it if it beats production, and export it."""
    global client
    setup_mlflow_tracking(EXPERIMENT_NAME)
    client = MlflowClient()
    print("tracking:", mlflow.get_tracking_uri())
    print("registry:", mlflow.get_registry_uri())
    best_run = get_best_training_run(EXPERIMENT_NAME)
    production_model_uri, production_model_version, prod_run_id = get_production_model(client, MODEL_NAME)
    run_id = select_run(best_run, prod_run_id)

    version = None
    if run_id is not None:
        version = promote_model(client, MODEL_NAME, run_id)

    model_uri, description = resolve_model_uri(MODEL_NAME, EXPERIMENT_NAME, ARTIFACT_PATH)
    logger.info("Exporting: {}", description)
    logger.info("  Source: {}", model_uri)
    model_export(export_dir=MODEL_PATH, model_uri=model_uri, model_name=MODEL_NAME,fallback_version=version)
if __name__ == "__main__":
    app()