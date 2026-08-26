package evaluation

import (
	"bytes"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"net/http"
	"net/url"
	"strings"
	"time"
)

const maxResponseBytes = 4 << 20

type ControlClient struct {
	Endpoint        string
	Model           string
	ExpectedOwner   string
	ContractVersion int
	ReasoningEffort string
	MaxTokens       int
	HTTPClient      *http.Client
}

type ModelContract struct {
	ID              string           `json:"id"`
	Ready           bool             `json:"ready"`
	OwnedBy         string           `json:"owned_by"`
	Workload        string           `json:"workload"`
	ContractVersion int              `json:"contract_version"`
	Capabilities    ChatCapabilities `json:"capabilities"`
}

type ChatCapabilities struct {
	ReasoningEffort struct {
		Supported []string `json:"supported"`
		Default   string   `json:"default"`
	} `json:"reasoning_effort"`
	ResponseFormat struct {
		Supported               []string `json:"supported"`
		RequiresReasoningEffort string   `json:"requires_reasoning_effort"`
	} `json:"response_format"`
}

type Usage struct {
	PromptTokens     int `json:"prompt_tokens"`
	CompletionTokens int `json:"completion_tokens"`
	TotalTokens      int `json:"total_tokens"`
}

type Completion struct {
	Content          string
	ReasoningContent string
	Model            string
	RequestID        string
	Usage            Usage
	Duration         time.Duration
}

type GatewayError struct {
	StatusCode int
	Type       string
	Code       string
	Message    string
	Param      string
	RequestID  string
	RetryAfter string
}

func (e *GatewayError) Error() string {
	detail := fmt.Sprintf("Control returned HTTP %d", e.StatusCode)
	if e.Code != "" {
		detail += " " + e.Code
	}
	if e.Message != "" {
		detail += ": " + e.Message
	}
	if e.RequestID != "" {
		detail += " (request " + e.RequestID + ")"
	}
	return detail
}

func (c ControlClient) ValidateModel(ctx context.Context) (ModelContract, error) {
	endpoint, err := c.endpointURL("/v1/models")
	if err != nil {
		return ModelContract{}, err
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, endpoint, nil)
	if err != nil {
		return ModelContract{}, fmt.Errorf("create model-discovery request: %w", err)
	}
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", "spin-cycle-evaluation/1")

	resp, err := c.client().Do(req)
	if err != nil {
		return ModelContract{}, fmt.Errorf("query Control model discovery: %w", err)
	}
	defer resp.Body.Close()
	body, err := readLimited(resp.Body)
	if err != nil {
		return ModelContract{}, fmt.Errorf("read Control model discovery: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return ModelContract{}, parseGatewayError(resp, body)
	}

	var discovery struct {
		Data []struct {
			ID string `json:"id"`
		} `json:"data"`
		Configured []struct {
			ID              string          `json:"id"`
			Ready           bool            `json:"ready"`
			OwnedBy         string          `json:"owned_by"`
			Workload        string          `json:"workload"`
			ContractVersion int             `json:"contract_version"`
			Capabilities    json.RawMessage `json:"capabilities"`
		} `json:"configured_models"`
	}
	if err := json.Unmarshal(body, &discovery); err != nil {
		return ModelContract{}, fmt.Errorf("decode Control model discovery: %w", err)
	}

	readyInData := false
	for _, model := range discovery.Data {
		if model.ID == c.Model {
			readyInData = true
			break
		}
	}
	for _, configured := range discovery.Configured {
		if configured.ID != c.Model {
			continue
		}
		var capabilities ChatCapabilities
		if err := json.Unmarshal(configured.Capabilities, &capabilities); err != nil {
			return ModelContract{}, fmt.Errorf("decode %s capabilities: %w", c.Model, err)
		}
		contract := ModelContract{
			ID: configured.ID, Ready: configured.Ready, OwnedBy: configured.OwnedBy,
			Workload: configured.Workload, ContractVersion: configured.ContractVersion,
			Capabilities: capabilities,
		}
		if err := c.validateContract(contract, readyInData); err != nil {
			return ModelContract{}, err
		}
		return contract, nil
	}
	return ModelContract{}, fmt.Errorf("model %q is not configured at %s", c.Model, c.Endpoint)
}

func (c ControlClient) validateContract(contract ModelContract, readyInData bool) error {
	if !contract.Ready || !readyInData {
		return fmt.Errorf("model %q is configured but unavailable at %s", c.Model, c.Endpoint)
	}
	if contract.OwnedBy != c.ExpectedOwner {
		return fmt.Errorf("model %q owner = %q, want %q", c.Model, contract.OwnedBy, c.ExpectedOwner)
	}
	if contract.Workload != "chat" {
		return fmt.Errorf("model %q workload = %q, want chat", c.Model, contract.Workload)
	}
	if contract.ContractVersion != c.ContractVersion {
		return fmt.Errorf("model %q contract_version = %d, want %d", c.Model, contract.ContractVersion, c.ContractVersion)
	}
	if !contains(contract.Capabilities.ReasoningEffort.Supported, c.reasoningEffort()) {
		return fmt.Errorf("model contract does not support reasoning_effort %q", c.reasoningEffort())
	}
	if !contains(contract.Capabilities.ResponseFormat.Supported, "json_schema") {
		return errors.New("model contract does not support JSON Schema output")
	}
	if required := contract.Capabilities.ResponseFormat.RequiresReasoningEffort; required != "" && required != c.reasoningEffort() {
		return fmt.Errorf("JSON Schema requires reasoning_effort %q, selected %q", required, c.reasoningEffort())
	}
	return nil
}

func (c ControlClient) Complete(ctx context.Context, messages []Message) (Completion, error) {
	endpoint, err := c.endpointURL("/v1/chat/completions")
	if err != nil {
		return Completion{}, err
	}
	requestBody := struct {
		Model           string         `json:"model"`
		Messages        []Message      `json:"messages"`
		ReasoningEffort string         `json:"reasoning_effort"`
		ResponseFormat  responseFormat `json:"response_format"`
		Temperature     float64        `json:"temperature"`
		Seed            int            `json:"seed"`
		MaxTokens       int            `json:"max_tokens"`
	}{
		Model: c.Model, Messages: messages, ReasoningEffort: c.reasoningEffort(),
		ResponseFormat: responseFormat{
			Type: "json_schema",
			JSONSchema: jsonSchemaDefinition{
				Name: "atomic_judgment", Strict: true, Schema: AtomicJudgmentJSONSchema,
			},
		},
		Temperature: 0, Seed: 0, MaxTokens: c.maxTokens(),
	}
	body, err := json.Marshal(requestBody)
	if err != nil {
		return Completion{}, fmt.Errorf("encode completion request: %w", err)
	}
	req, err := http.NewRequestWithContext(ctx, http.MethodPost, endpoint, bytes.NewReader(body))
	if err != nil {
		return Completion{}, fmt.Errorf("create completion request: %w", err)
	}
	req.Header.Set("Content-Type", "application/json")
	req.Header.Set("Accept", "application/json")
	req.Header.Set("User-Agent", "spin-cycle-evaluation/1")

	started := time.Now()
	resp, err := c.client().Do(req)
	duration := time.Since(started)
	if err != nil {
		return Completion{}, fmt.Errorf("call Control completion: %w", err)
	}
	defer resp.Body.Close()
	responseBody, err := readLimited(resp.Body)
	if err != nil {
		return Completion{}, fmt.Errorf("read Control completion: %w", err)
	}
	if resp.StatusCode < 200 || resp.StatusCode >= 300 {
		return Completion{}, parseGatewayError(resp, responseBody)
	}

	var envelope struct {
		Model   string `json:"model"`
		Choices []struct {
			Message struct {
				Content          string `json:"content"`
				ReasoningContent string `json:"reasoning_content"`
			} `json:"message"`
		} `json:"choices"`
		Usage Usage `json:"usage"`
	}
	if err := json.Unmarshal(responseBody, &envelope); err != nil {
		return Completion{}, fmt.Errorf("decode Control completion: %w", err)
	}
	completion := Completion{
		Model: envelope.Model, Usage: envelope.Usage, Duration: duration,
	}
	if len(envelope.Choices) != 1 {
		return completion, fmt.Errorf("completion returned %d choices, want 1", len(envelope.Choices))
	}
	completion.Content = strings.TrimSpace(envelope.Choices[0].Message.Content)
	completion.ReasoningContent = envelope.Choices[0].Message.ReasoningContent
	if envelope.Model != c.Model {
		return completion, fmt.Errorf("completion model = %q, want %q", envelope.Model, c.Model)
	}
	completion.RequestID = resp.Header.Get("X-Request-ID")
	if completion.RequestID == "" {
		return completion, errors.New("completion response has no X-Request-ID")
	}
	if envelope.Usage.PromptTokens < 1 || envelope.Usage.CompletionTokens < 1 ||
		envelope.Usage.TotalTokens != envelope.Usage.PromptTokens+envelope.Usage.CompletionTokens {
		return completion, fmt.Errorf("completion returned invalid token usage: %#v", envelope.Usage)
	}
	if completion.Content == "" {
		return completion, errors.New("completion returned empty content")
	}
	return completion, nil
}

func (c ControlClient) reasoningEffort() string {
	if c.ReasoningEffort == "" {
		return "none"
	}
	return c.ReasoningEffort
}

func (c ControlClient) maxTokens() int {
	if c.MaxTokens == 0 {
		return 800
	}
	return c.MaxTokens
}

type responseFormat struct {
	Type       string               `json:"type"`
	JSONSchema jsonSchemaDefinition `json:"json_schema"`
}

type jsonSchemaDefinition struct {
	Name   string          `json:"name"`
	Strict bool            `json:"strict"`
	Schema json.RawMessage `json:"schema"`
}

func (c ControlClient) endpointURL(path string) (string, error) {
	base := strings.TrimRight(strings.TrimSpace(c.Endpoint), "/")
	parsed, err := url.Parse(base)
	if err != nil {
		return "", fmt.Errorf("parse Control endpoint: %w", err)
	}
	if parsed.Scheme != "http" && parsed.Scheme != "https" {
		return "", errors.New("Control endpoint must use http or https")
	}
	if parsed.Host == "" || parsed.Path != "" {
		return "", errors.New("Control endpoint must be an origin without a path")
	}
	return base + path, nil
}

func (c ControlClient) client() *http.Client {
	if c.HTTPClient != nil {
		return c.HTTPClient
	}
	return http.DefaultClient
}

func readLimited(reader io.Reader) ([]byte, error) {
	limited := io.LimitReader(reader, maxResponseBytes+1)
	body, err := io.ReadAll(limited)
	if err != nil {
		return nil, err
	}
	if len(body) > maxResponseBytes {
		return nil, errors.New("response exceeds 4 MiB limit")
	}
	return body, nil
}

func parseGatewayError(resp *http.Response, body []byte) error {
	result := &GatewayError{
		StatusCode: resp.StatusCode,
		RequestID:  resp.Header.Get("X-Request-ID"),
		RetryAfter: resp.Header.Get("Retry-After"),
	}
	var envelope struct {
		Error struct {
			Message string  `json:"message"`
			Type    string  `json:"type"`
			Param   *string `json:"param"`
			Code    string  `json:"code"`
		} `json:"error"`
		RequestID string `json:"request_id"`
	}
	if json.Unmarshal(body, &envelope) == nil {
		result.Type = envelope.Error.Type
		result.Code = envelope.Error.Code
		result.Message = envelope.Error.Message
		if envelope.Error.Param != nil {
			result.Param = *envelope.Error.Param
		}
		if envelope.RequestID != "" {
			result.RequestID = envelope.RequestID
		}
	}
	return result
}
