package main

import (
	"context"

	"dagger/pipeline/internal/dagger"
)

func (m *Pipeline) Image(
	// +ignore=[".venv", ".git", ".env"]
	source *dagger.Directory,
) *dagger.Container {
	return source.DockerBuild(dagger.DirectoryDockerBuildOpts{
		Dockerfile: "docker/Dockerfile",
		Platform:   "linux/amd64",
	})
}

func (m *Pipeline) Publish(
	ctx context.Context,
	// +ignore=[".venv", ".git", ".env"]
	source *dagger.Directory,
	username string,
	token *dagger.Secret,
	address string,
) (string, error) {
	return m.Image(source).
		WithRegistryAuth("ghcr.io", username, token).
		Publish(ctx, address)
}
