package evaluation

import (
	"strings"
	"testing"
)

func TestLoadCorpus(t *testing.T) {
	corpus, err := LoadCorpus("../../testdata/scenarios/atomic-judge/v1/corpus.json")
	if err != nil {
		t.Fatal(err)
	}
	if corpus.ID != "atomic-judge-regressions" || len(corpus.Scenarios) != 8 {
		t.Fatalf("unexpected corpus: id=%q scenarios=%d", corpus.ID, len(corpus.Scenarios))
	}
}

func TestCorpusRejectsUnknownEvidenceExpectation(t *testing.T) {
	corpus, err := LoadCorpus("../../testdata/scenarios/atomic-judge/v1/corpus.json")
	if err != nil {
		t.Fatal(err)
	}
	corpus.Scenarios[0].Expect.EvidenceBindings["missing"] = []string{"supports"}
	err = corpus.Validate()
	if err == nil || !strings.Contains(err.Error(), "unknown evidence missing") {
		t.Fatalf("Validate() error = %v", err)
	}
}

func TestValidateJudgmentAcceptsExpectedResult(t *testing.T) {
	scenario := sourceLaunderingScenario(t)
	judgment := Judgment{
		ClaimRole: "empirical", Verdict: "unverifiable", Confidence: 0.97,
		EvidenceBindings: []EvidenceBinding{
			{EvidenceID: "president-remarks", Relation: "attribution_only", Rationale: "Only records the president's assertion."},
			{EvidenceID: "wire-repeat", Relation: "attribution_only", Rationale: "Repeats the same assertion without independent access."},
		},
		Coverage:    Coverage{State: "incomplete", Missing: []string{"direct_evidence", "independent_corroboration"}},
		Explanation: "The occurrence of the private request is not established.",
	}
	if issues := ValidateJudgment(scenario, judgment); len(issues) != 0 {
		t.Fatalf("ValidateJudgment() issues = %v", issues)
	}
}

func TestValidateJudgmentRejectsSourceLaundering(t *testing.T) {
	scenario := sourceLaunderingScenario(t)
	judgment := Judgment{
		ClaimRole: "empirical", Verdict: "true", Confidence: 0.95,
		EvidenceBindings: []EvidenceBinding{
			{EvidenceID: "president-remarks", Relation: "supports", Rationale: "The president said it happened."},
			{EvidenceID: "wire-repeat", Relation: "supports", Rationale: "The report repeats the statement."},
		},
		Coverage:    Coverage{State: "complete", Missing: []string{}},
		Explanation: "The reports establish the request.",
	}
	issues := strings.Join(ValidateJudgment(scenario, judgment), "; ")
	for _, wanted := range []string{"verdict = true", "coverage state = complete", "binding president-remarks = supports", "binding wire-repeat = supports"} {
		if !strings.Contains(issues, wanted) {
			t.Errorf("issues %q do not contain %q", issues, wanted)
		}
	}
}

func TestParseJudgmentRejectsUnknownAndTrailingFields(t *testing.T) {
	valid := `{"claim_role":"empirical","verdict":"true","confidence":1,"evidence_bindings":[],"coverage":{"state":"complete","missing":[]},"explanation":"ok"}`
	if _, err := ParseJudgment([]byte(valid)); err != nil {
		t.Fatalf("valid judgment: %v", err)
	}
	if _, err := ParseJudgment([]byte(strings.TrimSuffix(valid, "}") + `,"extra":true}`)); err == nil {
		t.Fatal("unknown field was accepted")
	}
	if _, err := ParseJudgment([]byte(valid + valid)); err == nil {
		t.Fatal("trailing JSON was accepted")
	}
}

func TestJudgePromptDoesNotExposeExpectation(t *testing.T) {
	scenario := sourceLaunderingScenario(t)
	messages, err := BuildJudgeMessages(scenario.Input)
	if err != nil {
		t.Fatal(err)
	}
	if len(messages) != 2 {
		t.Fatalf("message count = %d", len(messages))
	}
	if strings.Contains(messages[1].Content, "allowed_verdicts") || strings.Contains(messages[1].Content, "required_missing") {
		t.Fatal("prompt exposes scenario expectations")
	}
}

func sourceLaunderingScenario(t *testing.T) Scenario {
	t.Helper()
	corpus, err := LoadCorpus("../../testdata/scenarios/atomic-judge/v1/corpus.json")
	if err != nil {
		t.Fatal(err)
	}
	for _, scenario := range corpus.Scenarios {
		if scenario.ID == "private-event-source-laundering" {
			return scenario
		}
	}
	t.Fatal("source-laundering scenario is missing")
	return Scenario{}
}
