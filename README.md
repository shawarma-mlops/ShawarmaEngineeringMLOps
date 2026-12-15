## Vial Classification
This code trains, tests, serves, and deploys a model that classifies images of vials as either good or defective. See more about this project [here](https://github.com/lasselundstenjensen/itu-sdse-project).
## Endpoints
Our model is currently deployed at `https://mlops-itu-jtk.livelycliff-2b3eabc6.norwayeast.azurecontainerapps.io`.

One can interact with it using these endpoints:

`[GET] /health` - returns `200 {"status": "ok"}` if the model is loaded

`[POST] /invocations` or `[POST] /infer` - predicts an image given a request body holding raw image data

`[GET] /drift` - returns information about model/data drift

`[GET] /version` - returns information about the model version

### Example curl commands:

`curl -i https://mlops-itu-jtk.livelycliff-2b3eabc6.norwayeast.azurecontainerapps.io/health` returns information about model health (is it up and running?)

`curl -i https://mlops-itu-jtk.livelycliff-2b3eabc6.norwayeast.azurecontainerapps.io/version`  returns information about model version

Tests can also be seen at [https://sdse-event-engine-r5ih8.ondigitalocean.app](MLOps dashboard) under the group Shawarma Engineering & LeBabOps 


## Local Setup
This project uses `uv` to manage all requirements, thus is needed in order to run, but nothing else needs to be installed except `dagger` and `go`.

Starting at the root folder,
```
dagger call -m ./dagger train export --path=./artifacts
```
to train the model and produce a model artifact. You can run
```
dagger call -m ./dagger test
```
which spins up a Dagger workflow that runs tests.

In order to publish a new docker image on the repository, it requires a Personal Access Token (PAT), and it also requires to be apart of our github organisation:
```
dagger call -m ./dagger publish --source=. \           
  --username=<username> \
  --token=file://<token-file> \
  --address=ghcr.io/shawarma-mlops/shawarma-api:latest
```
This uses dagger through the `dagger/serving.go` file, along with 

In order to serve the model locally, you can run:
`uv run ./shawarma_mlops/serve/serve.py`

This requires that you run the training and deployment first. Training can be run through dagger (as seen above), meanwhile deployment can be run with:
`uv run ./shawarma_mlops/deploy.py`

Then, similarly to the publically facing endpoint, you can run different curl commands such as:

`curl -i http://127.0.0.1:5001/health` returns information about model health (is it up and running?)

`curl -i http://127.0.0.1:5001/version`  returns information about model version

etc.

## Project Structure
The template for the project structure was created with [ccds](https://github.com/drivendataorg/cookiecutter-data-science), and expanded upon with relevant modules. 

The modules are described below:

`shawarma_mlops/modeling/train.py` contains code to train the model and create an artifact

`shawarma_mlops/config.py` contains constants used throughout the project.

`shawarma_mlops/dataset.py` contains definition of GlassVialDataset.

`shawarma_mlops/drift_detection.py` contains functions detecting model drift.

`shawarma_mlops/deploy.py` contains functions relating to model deployment

`shawarma_mlops/mlflow_util.py` contains helper functions relating to MLFlow model tracking and registering

`shawarma_mlops/model.py` contains the architecture of the CNN used

`shawarma_mlops/pre_processing.py` contains functions relating to pre-processing of data.

`shawarma_mlops/s3_client.py` contains code to create a client that can download from metadata pointing upstream via DVC

`shawarma_mlops/utility.py` contains helper functions for logging and image statistics.

`shawarma_mlops/serve/serve.py` contains model serving code

`dagger/main.go` contains dagger training pipeline

`dagger/serving.go` contains dagger serving pipeline


### Other notable directories:
`notebooks`, where the original Python notebooks were stored.

`models`, where any trained models are saved.

`infra` is for information about deployment on certain services.

`docs` has relevant information about proper project development.

`data` is where the training and testing data for the model is stored

`dagger` is where Go code that spin up Dagger pipelines and other helper modules are stored
