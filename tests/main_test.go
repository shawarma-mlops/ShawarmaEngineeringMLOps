package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

//************VALIDATES JSON ARTIFACTS****************//

func isValidJSONFile(path string) bool {
	data, err := os.ReadFile(path)
	return err == nil && json.Valid(data)
}

func TestValidJSON(t *testing.T) {
	dir := t.TempDir()
	valid := filepath.Join(dir, "valid.json")
	broken := filepath.Join(dir, "broken.json")

	if err := os.WriteFile(valid, []byte(`{"f1_score": 0.7}`), 0o600); err != nil {
		t.Fatalf("write valid json: %v", err)
	}
	if err := os.WriteFile(broken, []byte(`{"f1_score": `), 0o600); err != nil {
		t.Fatalf("write broken json: %v", err)
	}

	testCases := []struct {
		name     string
		path     string
		expected bool
	}{
		{"Valid JSON returns true", valid, true},
		{"Broken JSON returns false", broken, false},
		{"Missing file returns false", filepath.Join(dir, "none.json"), false},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if got := isValidJSONFile(tc.path); got != tc.expected {
				t.Errorf("isValidJSONFile(%q) = %v, want %v", tc.path, got, tc.expected)
			}
		})
	}
}

func TestActualJSONArtifact(t *testing.T) {
	pattern := filepath.Join("..", "artifacts", "*.json")
	matches, err := filepath.Glob(pattern)
	if err != nil {
		t.Fatalf("glob %q: %v", pattern, err)
	}
	if len(matches) == 0 {
		t.Skipf("no JSON artifacts matched %q; skipping", pattern)
	}

	for _, jsonPath := range matches {
		name := filepath.Base(jsonPath)
		t.Run(name, func(t *testing.T) {
			if !isValidJSONFile(jsonPath) {
				t.Errorf("JSON artifact %q is invalid JSON", jsonPath)
			}
		})
	}
}

//******************CHECK MODEL.PKL*****************//

func isNonEmptyFile(path string) bool {
	info, err := os.Stat(path)
	if err != nil {
		return false
	}
	return !info.IsDir() && info.Size() > 0
}

func TestIsNonEmptyFile(t *testing.T) {
	dir := t.TempDir()

	validModel := filepath.Join(dir, "model.pkl")
	emptyModel := filepath.Join(dir, "empty.pkl")

	if err := os.WriteFile(validModel, []byte("mock-model-bytes"), 0o600); err != nil {
		t.Fatalf("write valid model: %v", err)
	}
	if err := os.WriteFile(emptyModel, []byte{}, 0o600); err != nil {
		t.Fatalf("write empty model: %v", err)
	}

	testCases := []struct {
		name     string
		path     string
		expected bool
	}{
		{"Non-empty model file returns true", validModel, true},
		{"Empty model file returns false", emptyModel, false},
		{"Missing model file returns false", filepath.Join(dir, "missing.pkl"), false},
		{"Directory returns false", dir, false},
	}

	for _, tc := range testCases {
		t.Run(tc.name, func(t *testing.T) {
			if got := isNonEmptyFile(tc.path); got != tc.expected {
				t.Errorf("isNonEmptyFile(%q) = %v, want %v", tc.path, got, tc.expected)
			}
		})
	}
}

func TestActualModelArtifact(t *testing.T) {
	modelPath := filepath.Join("..", "artifacts", "model.pkl")

	if _, err := os.Stat(modelPath); os.IsNotExist(err) {
		t.Skipf("actual model artifact not found at %q; skipping", modelPath)
	}

	if !isNonEmptyFile(modelPath) {
		t.Errorf("actual model artifact %q is empty or not a regular file", modelPath)
	}
}