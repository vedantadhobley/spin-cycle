package main

import (
	"encoding/json"
	"net/http"
	"net/http/httptest"
	"testing"
	"time"

	"spin-cycle/internal/evaluation"
)

func TestRunScenarioRecordsRejectedCompletion(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		time.Sleep(5 * time.Millisecond)
		response := map[string]any{
			"model":   "gpt-oss-120b",
			"choices": []any{map[string]any{"message": map[string]any{"content": "", "reasoning_content": "budget exhausted"}}},
			"usage":   map[string]any{"prompt_tokens": 600, "completion_tokens": 2048, "total_tokens": 2648},
		}
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Request-ID", "req_empty")
		_ = json.NewEncoder(w).Encode(response)
	}))
	defer server.Close()

	result := runScenario(evaluation.ControlClient{
		Endpoint: server.URL,
		Model:    "gpt-oss-120b",
	}, evaluation.Scenario{ID: "empty", Split: "regression"}, time.Second)

	if result.Error != "completion returned empty content" || result.Passed {
		t.Fatalf("result status = %#v", result)
	}
	if result.RequestID != "req_empty" || result.Usage.CompletionTokens != 2048 ||
		result.ReasoningContent != "budget exhausted" || result.DurationMS < 5 {
		t.Fatalf("result metadata = %#v", result)
	}
}
