package evaluation

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"sort"
	"strings"
	"time"
)

const ScenarioSchemaVersion = 1
const AtomicJudgePromptVersion = "atomic-judge/v1"

var (
	claimRoles = stringSet("empirical", "attribution", "forecast", "opinion", "definition", "counterfactual")
	verdicts   = stringSet("true", "mostly_true", "mixed", "mostly_false", "false", "unverifiable")
	relations  = stringSet("supports", "refutes", "attribution_only", "context", "wrong_event", "irrelevant")
	coverage   = stringSet("complete", "incomplete", "conflicting")
	missing    = stringSet("direct_evidence", "independent_corroboration", "temporal_match", "event_identity", "source_authority", "quantitative_scope", "definition", "future_outcome")
)

type Corpus struct {
	SchemaVersion int        `json:"schema_version"`
	ID            string     `json:"id"`
	Version       string     `json:"version"`
	Stage         string     `json:"stage"`
	PromptVersion string     `json:"prompt_version"`
	Scenarios     []Scenario `json:"scenarios"`
}

type Scenario struct {
	ID          string      `json:"id"`
	Split       string      `json:"split"`
	Description string      `json:"description"`
	Input       JudgeInput  `json:"input"`
	Expect      Expectation `json:"expect"`
}

type JudgeInput struct {
	Claim         string     `json:"claim"`
	OriginalClaim string     `json:"original_claim,omitempty"`
	ClaimDate     string     `json:"claim_date,omitempty"`
	AsOfDate      string     `json:"as_of_date"`
	Evidence      []Evidence `json:"evidence"`
}

type Evidence struct {
	ID          string `json:"id"`
	Title       string `json:"title"`
	Publisher   string `json:"publisher"`
	PublishedAt string `json:"published_at,omitempty"`
	EventDate   string `json:"event_date,omitempty"`
	SourceKind  string `json:"source_kind"`
	Text        string `json:"text"`
}

type Expectation struct {
	AllowedVerdicts  []string            `json:"allowed_verdicts"`
	ClaimRole        string              `json:"claim_role"`
	CoverageState    string              `json:"coverage_state"`
	RequiredMissing  []string            `json:"required_missing,omitempty"`
	EvidenceBindings map[string][]string `json:"evidence_bindings"`
}

type Judgment struct {
	ClaimRole        string            `json:"claim_role"`
	Verdict          string            `json:"verdict"`
	Confidence       float64           `json:"confidence"`
	EvidenceBindings []EvidenceBinding `json:"evidence_bindings"`
	Coverage         Coverage          `json:"coverage"`
	Explanation      string            `json:"explanation"`
}

type EvidenceBinding struct {
	EvidenceID string `json:"evidence_id"`
	Relation   string `json:"relation"`
	Rationale  string `json:"rationale"`
}

type Coverage struct {
	State   string   `json:"state"`
	Missing []string `json:"missing"`
}

func LoadCorpus(path string) (Corpus, error) {
	data, err := os.ReadFile(path)
	if err != nil {
		return Corpus{}, fmt.Errorf("read corpus: %w", err)
	}
	var corpus Corpus
	if err := decodeStrict(data, &corpus); err != nil {
		return Corpus{}, fmt.Errorf("decode corpus: %w", err)
	}
	if err := corpus.Validate(); err != nil {
		return Corpus{}, err
	}
	return corpus, nil
}

func (c Corpus) Validate() error {
	var issues []string
	if c.SchemaVersion != ScenarioSchemaVersion {
		issues = append(issues, fmt.Sprintf("schema_version must be %d", ScenarioSchemaVersion))
	}
	if strings.TrimSpace(c.ID) == "" {
		issues = append(issues, "id is required")
	}
	if strings.TrimSpace(c.Version) == "" {
		issues = append(issues, "version is required")
	}
	if c.Stage != "atomic_judge" {
		issues = append(issues, "stage must be atomic_judge")
	}
	if c.PromptVersion != AtomicJudgePromptVersion {
		issues = append(issues, "prompt_version must be "+AtomicJudgePromptVersion)
	}
	if len(c.Scenarios) == 0 {
		issues = append(issues, "at least one scenario is required")
	}

	seen := make(map[string]struct{}, len(c.Scenarios))
	for index, scenario := range c.Scenarios {
		prefix := fmt.Sprintf("scenarios[%d]", index)
		if scenario.ID == "" {
			issues = append(issues, prefix+": id is required")
		} else if _, exists := seen[scenario.ID]; exists {
			issues = append(issues, prefix+": duplicate id "+scenario.ID)
		} else {
			seen[scenario.ID] = struct{}{}
		}
		issues = append(issues, validateScenario(prefix, scenario)...)
	}
	if len(issues) > 0 {
		sort.Strings(issues)
		return errors.New(strings.Join(issues, "; "))
	}
	return nil
}

func validateScenario(prefix string, scenario Scenario) []string {
	var issues []string
	if scenario.Split != "smoke" && scenario.Split != "regression" && scenario.Split != "heldout" {
		issues = append(issues, prefix+": split must be smoke, regression, or heldout")
	}
	if strings.TrimSpace(scenario.Description) == "" {
		issues = append(issues, prefix+": description is required")
	}
	if strings.TrimSpace(scenario.Input.Claim) == "" {
		issues = append(issues, prefix+": claim is required")
	}
	if _, err := time.Parse("2006-01-02", scenario.Input.AsOfDate); err != nil {
		issues = append(issues, prefix+": as_of_date must use YYYY-MM-DD")
	}
	if scenario.Input.ClaimDate != "" {
		if _, err := time.Parse("2006-01-02", scenario.Input.ClaimDate); err != nil {
			issues = append(issues, prefix+": claim_date must use YYYY-MM-DD")
		}
	}
	if len(scenario.Input.Evidence) == 0 {
		issues = append(issues, prefix+": evidence is required")
	}

	evidenceIDs := make(map[string]struct{}, len(scenario.Input.Evidence))
	for index, evidence := range scenario.Input.Evidence {
		evidencePrefix := fmt.Sprintf("%s.evidence[%d]", prefix, index)
		if evidence.ID == "" {
			issues = append(issues, evidencePrefix+": id is required")
		} else if _, exists := evidenceIDs[evidence.ID]; exists {
			issues = append(issues, evidencePrefix+": duplicate id "+evidence.ID)
		} else {
			evidenceIDs[evidence.ID] = struct{}{}
		}
		if strings.TrimSpace(evidence.Title) == "" || strings.TrimSpace(evidence.Publisher) == "" ||
			strings.TrimSpace(evidence.SourceKind) == "" || strings.TrimSpace(evidence.Text) == "" {
			issues = append(issues, evidencePrefix+": title, publisher, source_kind, and text are required")
		}
	}

	if !claimRoles[scenario.Expect.ClaimRole] {
		issues = append(issues, prefix+": invalid expected claim_role "+scenario.Expect.ClaimRole)
	}
	if !coverage[scenario.Expect.CoverageState] {
		issues = append(issues, prefix+": invalid expected coverage_state "+scenario.Expect.CoverageState)
	}
	if len(scenario.Expect.AllowedVerdicts) == 0 {
		issues = append(issues, prefix+": allowed_verdicts is required")
	}
	for _, verdict := range scenario.Expect.AllowedVerdicts {
		if !verdicts[verdict] {
			issues = append(issues, prefix+": invalid allowed verdict "+verdict)
		}
	}
	for _, requirement := range scenario.Expect.RequiredMissing {
		if !missing[requirement] {
			issues = append(issues, prefix+": invalid required_missing value "+requirement)
		}
	}
	for evidenceID, allowed := range scenario.Expect.EvidenceBindings {
		if _, exists := evidenceIDs[evidenceID]; !exists {
			issues = append(issues, prefix+": expectation refers to unknown evidence "+evidenceID)
		}
		if len(allowed) == 0 {
			issues = append(issues, prefix+": no allowed relation for "+evidenceID)
		}
		for _, relation := range allowed {
			if !relations[relation] {
				issues = append(issues, prefix+": invalid relation "+relation+" for "+evidenceID)
			}
		}
	}
	for evidenceID := range evidenceIDs {
		if _, exists := scenario.Expect.EvidenceBindings[evidenceID]; !exists {
			issues = append(issues, prefix+": missing evidence expectation for "+evidenceID)
		}
	}
	return issues
}

func ParseJudgment(data []byte) (Judgment, error) {
	var judgment Judgment
	if err := decodeStrict(data, &judgment); err != nil {
		return Judgment{}, err
	}
	return judgment, nil
}

func ValidateJudgment(scenario Scenario, judgment Judgment) []string {
	var issues []string
	if !claimRoles[judgment.ClaimRole] {
		issues = append(issues, "invalid claim_role "+judgment.ClaimRole)
	}
	if !verdicts[judgment.Verdict] {
		issues = append(issues, "invalid verdict "+judgment.Verdict)
	}
	if judgment.Confidence < 0 || judgment.Confidence > 1 {
		issues = append(issues, fmt.Sprintf("confidence %.4f is outside 0..1", judgment.Confidence))
	}
	if !coverage[judgment.Coverage.State] {
		issues = append(issues, "invalid coverage state "+judgment.Coverage.State)
	}
	if strings.TrimSpace(judgment.Explanation) == "" {
		issues = append(issues, "explanation is required")
	}

	evidenceIDs := make(map[string]struct{}, len(scenario.Input.Evidence))
	for _, evidence := range scenario.Input.Evidence {
		evidenceIDs[evidence.ID] = struct{}{}
	}
	actualBindings := make(map[string]string, len(judgment.EvidenceBindings))
	for _, binding := range judgment.EvidenceBindings {
		if _, exists := evidenceIDs[binding.EvidenceID]; !exists {
			issues = append(issues, "binding refers to unknown evidence "+binding.EvidenceID)
		}
		if _, duplicate := actualBindings[binding.EvidenceID]; duplicate {
			issues = append(issues, "duplicate binding for "+binding.EvidenceID)
		}
		actualBindings[binding.EvidenceID] = binding.Relation
		if !relations[binding.Relation] {
			issues = append(issues, "invalid relation "+binding.Relation+" for "+binding.EvidenceID)
		}
		if strings.TrimSpace(binding.Rationale) == "" {
			issues = append(issues, "binding rationale is required for "+binding.EvidenceID)
		}
	}
	for evidenceID := range evidenceIDs {
		if _, exists := actualBindings[evidenceID]; !exists {
			issues = append(issues, "missing binding for "+evidenceID)
		}
	}

	actualMissing := make(map[string]struct{}, len(judgment.Coverage.Missing))
	for _, requirement := range judgment.Coverage.Missing {
		if !missing[requirement] {
			issues = append(issues, "invalid missing requirement "+requirement)
		}
		if _, duplicate := actualMissing[requirement]; duplicate {
			issues = append(issues, "duplicate missing requirement "+requirement)
		}
		actualMissing[requirement] = struct{}{}
	}
	if judgment.Coverage.State == "complete" && len(judgment.Coverage.Missing) != 0 {
		issues = append(issues, "complete coverage cannot contain missing requirements")
	}
	if judgment.Coverage.State == "incomplete" && len(judgment.Coverage.Missing) == 0 {
		issues = append(issues, "incomplete coverage must name a missing requirement")
	}

	if judgment.ClaimRole != scenario.Expect.ClaimRole {
		issues = append(issues, fmt.Sprintf("claim_role = %s, want %s", judgment.ClaimRole, scenario.Expect.ClaimRole))
	}
	if !contains(scenario.Expect.AllowedVerdicts, judgment.Verdict) {
		issues = append(issues, fmt.Sprintf("verdict = %s, allowed %s", judgment.Verdict, strings.Join(scenario.Expect.AllowedVerdicts, ",")))
	}
	if judgment.Coverage.State != scenario.Expect.CoverageState {
		issues = append(issues, fmt.Sprintf("coverage state = %s, want %s", judgment.Coverage.State, scenario.Expect.CoverageState))
	}
	for _, requirement := range scenario.Expect.RequiredMissing {
		if _, exists := actualMissing[requirement]; !exists {
			issues = append(issues, "missing required coverage gap "+requirement)
		}
	}
	for evidenceID, allowed := range scenario.Expect.EvidenceBindings {
		if relation, exists := actualBindings[evidenceID]; exists && !contains(allowed, relation) {
			issues = append(issues, fmt.Sprintf("binding %s = %s, allowed %s", evidenceID, relation, strings.Join(allowed, ",")))
		}
	}

	sort.Strings(issues)
	return issues
}

func decodeStrict(data []byte, target any) error {
	decoder := json.NewDecoder(bytes.NewReader(data))
	decoder.DisallowUnknownFields()
	if err := decoder.Decode(target); err != nil {
		return err
	}
	var trailing any
	if err := decoder.Decode(&trailing); err == nil {
		return errors.New("unexpected trailing JSON value")
	} else if !errors.Is(err, io.EOF) {
		return fmt.Errorf("decode trailing JSON: %w", err)
	}
	return nil
}

func stringSet(values ...string) map[string]bool {
	result := make(map[string]bool, len(values))
	for _, value := range values {
		result[value] = true
	}
	return result
}

func contains(values []string, wanted string) bool {
	for _, value := range values {
		if value == wanted {
			return true
		}
	}
	return false
}
