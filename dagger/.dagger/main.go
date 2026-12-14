//This is where all the go code should live, pre-processes the data calls the train.py,
//It should also be what connects to the endpoint and check for drift detection etc.
//so far train just calls pre-processing, we can also do a main function which runs both in stages

package main

import (
	"dagger/pipeline/internal/dagger"
)

type Pipeline struct{}

// Python + dependencies + source code in /app
func (m *Pipeline) base(source *dagger.Directory) *dagger.Container {
	uvCache := dag.CacheVolume("uv-cache")

	return dag.Container().
		From("python:3.13-slim").
		WithExec([]string{"pip", "install", "uv"}).
		WithWorkdir("/app").
		WithMountedCache("/root/.cache/uv", uvCache).
		WithFile("pyproject.toml", source.File("pyproject.toml")).
		WithFile("uv.lock", source.File("uv.lock")).
		WithExec([]string{"uv", "sync", "--locked", "--no-install-project"}).
		WithEnvVariable("PATH", "/app/.venv/bin:$PATH", dagger.ContainerWithEnvVariableOpts{Expand: true}).
		WithEnvVariable("PYTHONPATH", "/app").
		WithExec([]string{"mkdir", "-p", "/app/artifacts"}).
		WithDirectory(".", source, dagger.ContainerWithDirectoryOpts{
			Exclude: []string{".git", ".venv", "__pycache__", "dagger", "artifacts"},
		}).
		WithExec([]string{"dvc", "config", "core.no_scm", "true"}).
		WithExec([]string{"uv", "run", "--no-sync", "python", "shawarma_mlops/s3_client.py"})
}

// Preprocess runs the preprocessing script
func (m *Pipeline) Preprocess(
	// +defaultPath=".."
	// +ignore=[".git", ".venv", "notebooks", "docs", "mlflow-state", "mlruns"]
	source *dagger.Directory,
) *dagger.Directory {
	return m.base(source).
		WithExec([]string{"uv", "run", "--no-sync", "python", "shawarma_mlops/pre_processing.py"}).
		Directory("artifacts")
}

// Train runs preprocessing first, mounts its output artifacts into the training container,
// runs training, and returns the final artifacts directory.
func (m *Pipeline) Train(
	// +defaultPath=".."
	// +ignore=[".git", ".venv", "notebooks", "docs", "mlflow-state", "mlruns"]
	source *dagger.Directory,
) *dagger.Directory {
	preprocessed := m.Preprocess(source)

	return m.base(source).
		WithDirectory("artifacts", preprocessed).
		WithExec([]string{"uv", "run", "--no-sync", "python", "shawarma_mlops/modeling/train.py"}).
		Directory("artifacts")

}

func (m *Pipeline) Test(
	// +defaultPath=".."
	// +ignore=[".git", ".venv", "notebooks", "docs", "mlflow-state", "mlruns"]
	source *dagger.Directory,
) *dagger.Directory {
	return m.base(source).
		WithDirectory("artifacts", preprocessed).
		WithExec([]string{"uv", "run", "--no-sync", "python", "shawarma_mlops/modeling/train.py"}).
		Directory("artifacts")

}
