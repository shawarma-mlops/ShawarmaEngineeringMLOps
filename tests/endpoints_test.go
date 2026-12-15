package main

import (
	"bytes"
	"encoding/base64"
	"encoding/json"
	"net/http"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

type healthResponse struct {
	Status string `json:"status"`
}

type versionResponse struct {
	ModelVersion string  `json:"model_version"`
	TrainedAt    *string `json:"trained_at"`
}

type inferPredictionsBody struct {
	Confidences []float64 `json:"confidences"`
	NumSamples  int       `json:"num_samples"`
	Predictions []int     `json:"predictions"`
	RawOutputs  []float64 `json:"raw_outputs"`
}

type inferResponse struct {
	Predictions inferPredictionsBody `json:"predictions"`
}

func loadDotEnv(path string) {
	data, err := os.ReadFile(path)
	if err != nil {
		return
	}
	for _, line := range strings.Split(string(data), "\n") {
		line = strings.TrimSpace(line)
		if line == "" || strings.HasPrefix(line, "#") {
			continue
		}
		key, val, ok := strings.Cut(line, "=")
		if !ok {
			continue
		}
		key = strings.TrimSpace(key)
		val = strings.Trim(strings.TrimSpace(val), `"'`)
		if os.Getenv(key) == "" {
			_ = os.Setenv(key, val)
		}
	}
}

func endpointConfig(t *testing.T) (baseURL string, client *http.Client) {
	t.Helper()

	loadDotEnv(".env")
	loadDotEnv(filepath.Join("..", ".env"))

	rawURL := strings.TrimSpace(os.Getenv("MODEL_ENDPOINT_URL"))
	if rawURL == "" {
		t.Skip("MODEL_ENDPOINT_URL not set; skipping live endpoint tests")
	}

	timeout := 30 * time.Second
	if rawTimeout := os.Getenv("ENDPOINT_TIMEOUT_SEC"); rawTimeout != "" {
		if parsed, err := time.ParseDuration(rawTimeout + "s"); err == nil && parsed > 0 {
			timeout = parsed
		}
	}

	return strings.TrimRight(rawURL, "/"), &http.Client{
		Timeout: timeout,
	}
}

func newEndpointRequest(t *testing.T, method, url string, body []byte) *http.Request {
	t.Helper()

	var reader *bytes.Reader
	if body != nil {
		reader = bytes.NewReader(body)
	} else {
		reader = bytes.NewReader(nil)
	}

	req, err := http.NewRequest(method, url, reader)
	if err != nil {
		t.Fatalf("build %s request to %s: %v", method, url, err)
	}
	if body != nil {
		req.Header.Set("Content-Type", "application/json")
	}
	return req
}

func TestEndpointHealth(t *testing.T) {
	baseURL, client := endpointConfig(t)

	req := newEndpointRequest(t, http.MethodGet, baseURL+"/health", nil)
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("health request failed: %v", err)
	}
	defer resp.Body.Close()

	var decoded healthResponse
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		t.Fatalf("decode /health response: %v", err)
	}

	// If MLflow upstream is still starting up on cold start, serve.py returns 503 {"status": "loading"}.
	if resp.StatusCode == http.StatusServiceUnavailable {
		t.Skipf("service not ready yet (503 status=%q); retry after MLflow finishes starting", decoded.Status)
	}
	if resp.StatusCode != http.StatusOK {
		t.Fatalf("health status = %d, want %d", resp.StatusCode, http.StatusOK)
	}
	if decoded.Status != "ok" {
		t.Errorf("health status body = %q, want %q", decoded.Status, "ok")
	}
}

func TestEndpointVersion(t *testing.T) {
	baseURL, client := endpointConfig(t)

	req := newEndpointRequest(t, http.MethodGet, baseURL+"/version", nil)
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("version request failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("version status = %d, want %d", resp.StatusCode, http.StatusOK)
	}

	var decoded versionResponse
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		t.Fatalf("decode /version response: %v", err)
	}
	if decoded.ModelVersion == "" {
		t.Errorf("expected non-empty model_version in /version response")
	}
}

func TestEndpointInferValidPayload(t *testing.T) {
	baseURL, client := endpointConfig(t)

	// Load a small real image file (e.g. PNG/JPEG) and encode as base64 for SimpleLoggingWrapper.
	imgPath := filepath.Join("test_image", "Clean_151_TLC00-20240326150919-041901.jpg")
	imgBytes, err := os.ReadFile(imgPath)
	if err != nil {
		t.Fatalf("read test image %q: %v", imgPath, err)
	}
	b64Image := base64.StdEncoding.EncodeToString(imgBytes)

	payload, err := json.Marshal(map[string]any{
		"instances": []string{b64Image},
	})
	if err != nil {
		t.Fatalf("marshal infer payload: %v", err)
	}

	req := newEndpointRequest(t, http.MethodPost, baseURL+"/infer", payload)
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("infer request failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("infer status = %d, want %d", resp.StatusCode, http.StatusOK)
	}

	var decoded inferResponse
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		t.Fatalf("decode /infer response JSON: %v", err)
	}

	p := decoded.Predictions
	if p.NumSamples != 1 {
		t.Errorf("num_samples = %d, want 1", p.NumSamples)
	}
	if len(p.Predictions) != p.NumSamples {
		t.Errorf("len(predictions) = %d, want %d (num_samples)", len(p.Predictions), p.NumSamples)
	}
	if len(p.Confidences) != p.NumSamples {
		t.Errorf("len(confidences) = %d, want %d (num_samples)", len(p.Confidences), p.NumSamples)
	}
	if len(p.RawOutputs) != p.NumSamples {
		t.Errorf("len(raw_outputs) = %d, want %d (num_samples)", len(p.RawOutputs), p.NumSamples)
	}
	for i, pred := range p.Predictions {
		if pred != 0 && pred != 1 {
			t.Errorf("predictions[%d] = %d, want binary class 0 or 1", i, pred)
		}
	}
	for i, conf := range p.Confidences {
		if conf < 0.0 || conf > 1.0 {
			t.Errorf("confidences[%d] = %f, want in [0.0, 1.0]", i, conf)
		}
	}
}

func TestEndpointInferInvalidPayload(t *testing.T) {
	baseURL, client := endpointConfig(t)

	invalidPayload := []byte(`{"invalid_field": true}`)

	req := newEndpointRequest(t, http.MethodPost, baseURL+"/infer", invalidPayload)
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("invalid infer request failed: %v", err)
	}
	defer resp.Body.Close()

	// MLflow typically returns 400 on bad input schema, or 502 if upstream is unreachable.
	if resp.StatusCode < http.StatusBadRequest {
		t.Errorf("invalid payload status = %d, want >= 400", resp.StatusCode)
	}
}

func TestEndpointDrift(t *testing.T) {
	baseURL, client := endpointConfig(t)

	req := newEndpointRequest(t, http.MethodGet, baseURL+"/drift?days=7", nil)
	resp, err := client.Do(req)
	if err != nil {
		t.Fatalf("drift request failed: %v", err)
	}
	defer resp.Body.Close()

	if resp.StatusCode != http.StatusOK {
		t.Fatalf("drift status = %d, want %d", resp.StatusCode, http.StatusOK)
	}

	var decoded map[string]any
	if err := json.NewDecoder(resp.Body).Decode(&decoded); err != nil {
		t.Fatalf("decode /drift response JSON: %v", err)
	}
	if len(decoded) == 0 {
		t.Errorf("expected non-empty JSON object from /drift")
	}
}