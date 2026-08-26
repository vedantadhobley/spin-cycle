package main

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"strings"
	"sync"
	"time"

	"spin-cycle/internal/evaluation"
)

const defaultCorpus = "testdata/scenarios/atomic-judge/v1/corpus.json"

type options struct {
	corpus      string
	endpoint    string
	model       string
	split       string
	output      string
	parallel    int
	timeout     time.Duration
	check       bool
	expectedOwn string
	contract    int
	reasoning   string
	maxTokens   int
}

type runReport struct {
	SchemaVersion int                      `json:"schema_version"`
	CorpusID      string                   `json:"corpus_id"`
	CorpusVersion string                   `json:"corpus_version"`
	PromptVersion string                   `json:"prompt_version"`
	Endpoint      string                   `json:"endpoint"`
	Model         string                   `json:"model"`
	Profile       requestProfile           `json:"profile"`
	StartedAt     time.Time                `json:"started_at"`
	FinishedAt    time.Time                `json:"finished_at"`
	Passed        int                      `json:"passed"`
	Failed        int                      `json:"failed"`
	Results       []scenarioResult         `json:"results"`
	Contract      evaluation.ModelContract `json:"contract"`
}

type requestProfile struct {
	ReasoningEffort string  `json:"reasoning_effort"`
	ResponseFormat  string  `json:"response_format"`
	Temperature     float64 `json:"temperature"`
	Seed            int     `json:"seed"`
	MaxTokens       int     `json:"max_tokens"`
}

type scenarioResult struct {
	ID               string               `json:"id"`
	Split            string               `json:"split"`
	Passed           bool                 `json:"passed"`
	Error            string               `json:"error,omitempty"`
	Issues           []string             `json:"issues,omitempty"`
	Judgment         *evaluation.Judgment `json:"judgment,omitempty"`
	RawContent       string               `json:"raw_content,omitempty"`
	ReasoningContent string               `json:"reasoning_content,omitempty"`
	RequestID        string               `json:"request_id,omitempty"`
	ResponseModel    string               `json:"response_model,omitempty"`
	Usage            evaluation.Usage     `json:"usage"`
	DurationMS       int64                `json:"duration_ms"`
}

func main() {
	os.Exit(run())
}

func run() int {
	opts := parseFlags()
	corpus, err := evaluation.LoadCorpus(opts.corpus)
	if err != nil {
		fmt.Fprintln(os.Stderr, "corpus:", err)
		return 2
	}
	scenarios, err := selectScenarios(corpus.Scenarios, opts.split)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		return 2
	}
	if opts.check {
		fmt.Printf("validated %d %s scenarios from %s %s\n", len(scenarios), corpus.Stage, corpus.ID, corpus.Version)
		return 0
	}
	if opts.parallel < 1 || opts.parallel > 8 {
		fmt.Fprintln(os.Stderr, "parallel must be between 1 and 8")
		return 2
	}
	if opts.maxTokens < 1 || opts.maxTokens > 8192 {
		fmt.Fprintln(os.Stderr, "max-tokens must be between 1 and 8192")
		return 2
	}

	client := evaluation.ControlClient{
		Endpoint: opts.endpoint, Model: opts.model, ExpectedOwner: opts.expectedOwn,
		ContractVersion: opts.contract, ReasoningEffort: opts.reasoning, MaxTokens: opts.maxTokens,
	}
	discoveryContext, cancel := context.WithTimeout(context.Background(), opts.timeout)
	contract, err := client.ValidateModel(discoveryContext)
	cancel()
	if err != nil {
		fmt.Fprintln(os.Stderr, "model contract:", err)
		return 2
	}

	report := runReport{
		SchemaVersion: 1, CorpusID: corpus.ID, CorpusVersion: corpus.Version,
		PromptVersion: corpus.PromptVersion, Endpoint: opts.endpoint, Model: opts.model,
		Profile: requestProfile{
			ReasoningEffort: opts.reasoning, ResponseFormat: "json_schema",
			Temperature: 0, Seed: 0, MaxTokens: opts.maxTokens,
		},
		StartedAt: time.Now().UTC(), Contract: contract,
		Results: make([]scenarioResult, len(scenarios)),
	}
	runScenarios(client, scenarios, opts.parallel, opts.timeout, report.Results)
	report.FinishedAt = time.Now().UTC()
	for _, result := range report.Results {
		if result.Passed {
			report.Passed++
			fmt.Printf("PASS %-38s verdict=%-12s %5dms tokens=%d request=%s\n",
				result.ID, result.Judgment.Verdict, result.DurationMS, result.Usage.TotalTokens, result.RequestID)
		} else {
			report.Failed++
			fmt.Printf("FAIL %-38s %s\n", result.ID, failureSummary(result))
		}
	}
	fmt.Printf("\n%d/%d passed in %s\n", report.Passed, len(report.Results), report.FinishedAt.Sub(report.StartedAt).Round(time.Millisecond))

	if opts.output != "" {
		if err := writeReport(opts.output, report); err != nil {
			fmt.Fprintln(os.Stderr, "write report:", err)
			return 2
		}
		fmt.Println("report:", opts.output)
	}
	if report.Failed > 0 {
		return 1
	}
	return 0
}

func parseFlags() options {
	defaultEndpoint := os.Getenv("LLM_ENDPOINT")
	if defaultEndpoint == "" {
		defaultEndpoint = "http://control-joi.luv"
	}
	var opts options
	flag.StringVar(&opts.corpus, "corpus", defaultCorpus, "path to a scenario corpus")
	flag.StringVar(&opts.endpoint, "endpoint", defaultEndpoint, "Control gateway origin")
	flag.StringVar(&opts.model, "model", "gemma-4-12b", "model ID")
	flag.StringVar(&opts.split, "split", "all", "scenario split: all, smoke, regression, or heldout")
	flag.StringVar(&opts.output, "output", "", "write a new JSON run report to this path")
	flag.IntVar(&opts.parallel, "parallel", 1, "concurrent model calls, from 1 through 8")
	flag.DurationVar(&opts.timeout, "timeout", 90*time.Second, "timeout for discovery and each call")
	flag.BoolVar(&opts.check, "check", false, "validate the corpus without making network calls")
	flag.StringVar(&opts.expectedOwn, "owner", "nexus", "required model owner")
	flag.IntVar(&opts.contract, "contract-version", 5, "required Control contract version")
	flag.StringVar(&opts.reasoning, "reasoning", "none", "required reasoning effort")
	flag.IntVar(&opts.maxTokens, "max-tokens", 800, "maximum completion tokens")
	flag.Parse()
	return opts
}

func selectScenarios(all []evaluation.Scenario, split string) ([]evaluation.Scenario, error) {
	if split == "all" {
		return all, nil
	}
	if split != "smoke" && split != "regression" && split != "heldout" {
		return nil, fmt.Errorf("unknown split %q", split)
	}
	selected := make([]evaluation.Scenario, 0, len(all))
	for _, scenario := range all {
		if scenario.Split == split {
			selected = append(selected, scenario)
		}
	}
	if len(selected) == 0 {
		return nil, fmt.Errorf("corpus has no %s scenarios", split)
	}
	return selected, nil
}

func runScenarios(client evaluation.ControlClient, scenarios []evaluation.Scenario, parallel int, timeout time.Duration, results []scenarioResult) {
	type job struct {
		index    int
		scenario evaluation.Scenario
	}
	jobs := make(chan job)
	var workers sync.WaitGroup
	for range parallel {
		workers.Add(1)
		go func() {
			defer workers.Done()
			for job := range jobs {
				results[job.index] = runScenario(client, job.scenario, timeout)
			}
		}()
	}
	for index, scenario := range scenarios {
		jobs <- job{index: index, scenario: scenario}
	}
	close(jobs)
	workers.Wait()
}

func runScenario(client evaluation.ControlClient, scenario evaluation.Scenario, timeout time.Duration) scenarioResult {
	result := scenarioResult{ID: scenario.ID, Split: scenario.Split}
	messages, err := evaluation.BuildJudgeMessages(scenario.Input)
	if err != nil {
		result.Error = err.Error()
		return result
	}
	ctx, cancel := context.WithTimeout(context.Background(), timeout)
	started := time.Now()
	completion, err := client.Complete(ctx, messages)
	cancel()
	result.RawContent = completion.Content
	result.ReasoningContent = completion.ReasoningContent
	result.RequestID = completion.RequestID
	result.ResponseModel = completion.Model
	result.Usage = completion.Usage
	if completion.Duration > 0 {
		result.DurationMS = completion.Duration.Milliseconds()
	} else {
		result.DurationMS = time.Since(started).Milliseconds()
	}
	if err != nil {
		result.Error = err.Error()
		return result
	}
	judgment, err := evaluation.ParseJudgment([]byte(completion.Content))
	if err != nil {
		result.Error = "decode judgment: " + err.Error()
		return result
	}
	result.Judgment = &judgment
	result.Issues = evaluation.ValidateJudgment(scenario, judgment)
	result.Passed = len(result.Issues) == 0
	return result
}

func failureSummary(result scenarioResult) string {
	if result.Error != "" {
		return result.Error
	}
	if len(result.Issues) > 0 {
		return strings.Join(result.Issues, "; ")
	}
	return "unknown failure"
}

func writeReport(path string, report runReport) error {
	file, err := os.OpenFile(path, os.O_WRONLY|os.O_CREATE|os.O_EXCL, 0o644)
	if err != nil {
		return err
	}
	encoder := json.NewEncoder(file)
	encoder.SetIndent("", "  ")
	encodeErr := encoder.Encode(report)
	closeErr := file.Close()
	return errors.Join(encodeErr, closeErr)
}
