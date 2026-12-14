package main

import (
	"encoding/json"
	"os"
	"path/filepath"
	"testing"
)

// validates json
func isValidJSONFile(path string) bool {
	data, err := os.ReadFile(path)
	return err == nil && json.Valid(data)
}

func TestIsValidJSONFile(t *testing.T) {
	dir := t.TempDir()
	valid := filepath.Join(dir, "valid.json")
	broken := filepath.Join(dir, "broken.json")
	_ = os.WriteFile(valid, []byte(`{"f1_score": 0.9}`), 0o600)
	_ = os.WriteFile(broken, []byte(`{"f1_score": `), 0o600)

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
