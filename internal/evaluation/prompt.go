package evaluation

import (
	"encoding/json"
	"fmt"
)

const AtomicJudgeSystemPrompt = `You are an evidence-bound atomic claim judge.

Judge the exact claim using only the supplied evidence. Do not add facts from memory. Treat as_of_date as the present date for the evaluation; do not substitute your training date or runtime assumptions. Assess every evidence item exactly once.

Classify the claim role before judging it:
- empirical: asserts that an event, state, cause, or purpose is real;
- attribution: asserts only that a named source made a statement;
- forecast: asserts a future outcome;
- opinion: expresses a value judgment without an agreed factual test;
- definition: depends on a stated technical or legal definition;
- counterfactual: asserts what would have happened under unreal conditions.

Bind evidence to the exact proposition:
- supports: directly establishes the proposition;
- refutes: directly contradicts the proposition;
- attribution_only: establishes that someone asserted the proposition but not that the proposition is true;
- context: relevant background that does not establish or contradict the proposition;
- wrong_event: concerns a different event, actor, or time and cannot establish this proposition;
- irrelevant: has no material bearing on the proposition.

Source interest alone does not decide the evidence relation. A primary operational record can support an ordinary observable fact within the source's direct access, including its own dated action. Do not downgrade such a record merely because the publisher participated in the event. By contrast, repeated reports of an interested party's assertion about a private event remain attribution_only unless they add independent access or corroboration. Evidence about a later or different event is wrong_event. Do not infer an earlier motive from later rhetoric. A forecast is not a completed fact.

Use unverifiable when the admissible evidence cannot resolve the exact proposition. Mark coverage incomplete and name every missing requirement once; never duplicate a missing value. Complete coverage has an empty missing list. Confidence is a number from 0 through 1 and measures confidence in the selected verdict, including an unverifiable verdict; it does not replace evidence coverage.

Return only the required JSON object.`

type Message struct {
	Role    string `json:"role"`
	Content string `json:"content"`
}

func BuildJudgeMessages(input JudgeInput) ([]Message, error) {
	payload, err := json.MarshalIndent(input, "", "  ")
	if err != nil {
		return nil, fmt.Errorf("encode judge input: %w", err)
	}
	return []Message{
		{Role: "system", Content: AtomicJudgeSystemPrompt},
		{Role: "user", Content: "Evaluate this evidence packet:\n" + string(payload)},
	}, nil
}

var AtomicJudgmentJSONSchema = json.RawMessage(`{
  "type": "object",
  "additionalProperties": false,
  "required": ["claim_role", "verdict", "confidence", "evidence_bindings", "coverage", "explanation"],
  "properties": {
    "claim_role": {
      "type": "string",
      "enum": ["empirical", "attribution", "forecast", "opinion", "definition", "counterfactual"]
    },
    "verdict": {
      "type": "string",
      "enum": ["true", "mostly_true", "mixed", "mostly_false", "false", "unverifiable"]
    },
    "confidence": {
      "type": "number",
      "minimum": 0,
      "maximum": 1
    },
    "evidence_bindings": {
      "type": "array",
      "items": {
        "type": "object",
        "additionalProperties": false,
        "required": ["evidence_id", "relation", "rationale"],
        "properties": {
          "evidence_id": {"type": "string"},
          "relation": {
            "type": "string",
            "enum": ["supports", "refutes", "attribution_only", "context", "wrong_event", "irrelevant"]
          },
          "rationale": {"type": "string"}
        }
      }
    },
    "coverage": {
      "type": "object",
      "additionalProperties": false,
      "required": ["state", "missing"],
      "properties": {
        "state": {"type": "string", "enum": ["complete", "incomplete", "conflicting"]},
        "missing": {
          "type": "array",
          "items": {
            "type": "string",
            "enum": ["direct_evidence", "independent_corroboration", "temporal_match", "event_identity", "source_authority", "quantitative_scope", "definition", "future_outcome"]
          },
          "uniqueItems": true
        }
      }
    },
    "explanation": {"type": "string"}
  }
}`)
