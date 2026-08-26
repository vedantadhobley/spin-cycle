package evaluation

import (
	"context"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"testing"
)

func TestControlClientValidatesContractAndCompletes(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		switch req.URL.Path {
		case "/v1/models":
			w.Header().Set("Content-Type", "application/json")
			_, _ = w.Write([]byte(`{
  "object":"list",
  "data":[{"id":"gemma-4-12b","object":"model"}],
  "configured_models":[{
    "id":"gemma-4-12b","ready":true,"owned_by":"nexus","workload":"chat","contract_version":5,
    "capabilities":{
      "reasoning_effort":{"supported":["none","high"],"default":"none"},
      "response_format":{"supported":["text","json_schema"]}
    }
  }]
}`))
		case "/v1/chat/completions":
			var body map[string]any
			if err := json.NewDecoder(req.Body).Decode(&body); err != nil {
				t.Fatal(err)
			}
			if body["reasoning_effort"] != "high" || body["model"] != "gemma-4-12b" || body["max_tokens"] != float64(1600) {
				t.Fatalf("unexpected request controls: %#v", body)
			}
			if _, exists := body["cache_prompt"]; exists {
				t.Fatal("request contains private cache control")
			}
			format, ok := body["response_format"].(map[string]any)
			if !ok || format["type"] != "json_schema" {
				t.Fatalf("response_format = %#v", body["response_format"])
			}
			content := `{"claim_role":"empirical","verdict":"true","confidence":1,"evidence_bindings":[{"evidence_id":"nasa-release","relation":"supports","rationale":"Direct release."}],"coverage":{"state":"complete","missing":[]},"explanation":"The release establishes the claim."}`
			response := map[string]any{
				"model":   "gemma-4-12b",
				"choices": []any{map[string]any{"message": map[string]any{"content": content, "reasoning_content": "checked evidence"}}},
				"usage":   map[string]any{"prompt_tokens": 100, "completion_tokens": 50, "total_tokens": 150},
			}
			w.Header().Set("Content-Type", "application/json")
			w.Header().Set("X-Request-ID", "req_test")
			_ = json.NewEncoder(w).Encode(response)
		default:
			http.NotFound(w, req)
		}
	}))
	defer server.Close()

	client := ControlClient{
		Endpoint: server.URL, Model: "gemma-4-12b", ExpectedOwner: "nexus", ContractVersion: 5,
		ReasoningEffort: "high", MaxTokens: 1600,
	}
	contract, err := client.ValidateModel(context.Background())
	if err != nil {
		t.Fatal(err)
	}
	if !contract.Ready || contract.ContractVersion != 5 {
		t.Fatalf("contract = %#v", contract)
	}
	completion, err := client.Complete(context.Background(), []Message{{Role: "user", Content: "test"}})
	if err != nil {
		t.Fatal(err)
	}
	if completion.RequestID != "req_test" || completion.Usage.TotalTokens != 150 || completion.ReasoningContent != "checked evidence" {
		t.Fatalf("completion = %#v", completion)
	}
}

func TestControlClientRejectsUnavailableModel(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		_, _ = w.Write([]byte(`{
  "object":"list","data":[],
  "configured_models":[{
    "id":"gemma-4-12b","ready":false,"owned_by":"nexus","workload":"chat","contract_version":5,
    "capabilities":{
      "reasoning_effort":{"supported":["none","high"],"default":"none"},
      "response_format":{"supported":["text","json_schema"]}
    }
  }]
}`))
	}))
	defer server.Close()

	client := ControlClient{Endpoint: server.URL, Model: "gemma-4-12b", ExpectedOwner: "nexus", ContractVersion: 5}
	if _, err := client.ValidateModel(context.Background()); err == nil {
		t.Fatal("unavailable model was accepted")
	}
}

func TestControlClientPreservesGatewayError(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
		w.Header().Set("Content-Type", "application/json")
		w.Header().Set("X-Request-ID", "req_capacity")
		w.Header().Set("Retry-After", "1")
		w.WriteHeader(http.StatusTooManyRequests)
		_, _ = w.Write([]byte(`{
  "error":{"message":"Ready capacity is saturated.","type":"rate_limit_error","param":"model","code":"capacity_exceeded"},
  "request_id":"req_capacity"
}`))
	}))
	defer server.Close()

	client := ControlClient{Endpoint: server.URL, Model: "gemma-4-12b"}
	_, err := client.Complete(context.Background(), []Message{{Role: "user", Content: "test"}})
	var gatewayErr *GatewayError
	if !errors.As(err, &gatewayErr) {
		t.Fatalf("Complete() error = %T %v", err, err)
	}
	if gatewayErr.Code != "capacity_exceeded" || gatewayErr.RetryAfter != "1" || gatewayErr.RequestID != "req_capacity" {
		t.Fatalf("gateway error = %#v", gatewayErr)
	}
}

func TestControlClientPreservesCompletionMetadataOnEmptyContent(t *testing.T) {
	server := httptest.NewServer(http.HandlerFunc(func(w http.ResponseWriter, req *http.Request) {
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

	client := ControlClient{Endpoint: server.URL, Model: "gpt-oss-120b"}
	completion, err := client.Complete(context.Background(), []Message{{Role: "user", Content: "test"}})
	if err == nil || err.Error() != "completion returned empty content" {
		t.Fatalf("Complete() error = %v", err)
	}
	if completion.RequestID != "req_empty" || completion.Usage.CompletionTokens != 2048 ||
		completion.ReasoningContent != "budget exhausted" || completion.Duration <= 0 {
		t.Fatalf("completion = %#v", completion)
	}
}
