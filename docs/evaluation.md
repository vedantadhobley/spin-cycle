# Evaluation harness

The repository contains an executable, versioned model-quality gate before it
contains production Go application code. The first corpus covers bounded atomic
judgment because that stage already has measured failures and a defined
4K-input/800-output envelope.

## Boundary

The harness tests two independent contracts:

1. protocol: Control discovery, exact model ownership and version, supported
   reasoning and response format, request shape, JSON decoding, schema ranges,
   evidence IDs, and token accounting;
2. semantics: claim role, verdict family, evidence relation, coverage state,
   and required coverage gaps.

A scenario passes only when both contracts pass. Valid JSON is not a semantic
pass. The runner makes one attempt per scenario and does not hide retries.
Rejected completions retain any response metadata that Control supplied,
including request ID, usage, reasoning, and duration.

The v1 evidence packets are minimized regression fixtures. They are
self-contained test inputs, not source snapshots or claims that the fixture
publishers and events are real. Expectations never enter the model prompt.

## Layout

- [`testdata/scenarios/atomic-judge/v1/corpus.json`](../testdata/scenarios/atomic-judge/v1/corpus.json)
  contains the versioned fixtures and expected semantic relations.
- [`internal/evaluation`](../internal/evaluation/) owns strict loading,
  prompting, Control discovery, response decoding, and assertions.
- [`cmd/spin-eval`](../cmd/spin-eval/) is the CLI runner.

Each input includes an explicit `as_of_date`. This prevents the model's
training or runtime date from silently replacing the scenario's temporal
frame. Evidence is assessed exactly once using one of `supports`, `refutes`,
`attribution_only`, `context`, `wrong_event`, or `irrelevant`.

## Commands

Validate fixtures without network access:

```bash
go run ./cmd/spin-eval -check
```

Run deterministic tests, including a fake Control gateway:

```bash
go test ./...
```

Run the complete corpus through Joi:

```bash
go run ./cmd/spin-eval
```

`LLM_ENDPOINT` overrides the default `http://control-joi.luv`. `-split` selects
`smoke`, `regression`, or `heldout`. `-parallel` may range from one through
eight, but it controls client-side outstanding calls only; Control still owns
physical admission. `-output <new-file>` writes a complete JSON report and
refuses to overwrite an existing file.

The baseline v1 request profile is:

- model `gemma-4-12b` owned by `nexus` under current Control contract version 5;
- strict JSON Schema output;
- temperature zero and seed zero; and
- no cache hints or backend-private controls.

The default Gemma atomic-judge profile uses `reasoning_effort: none` and 800
output tokens. The runner accepts `-model`, `-owner`, `-reasoning`, and
`-max-tokens`, validates the selected profile against live discovery, and
records the complete generation profile in each report. For example, a matched
gpt-oss medium run is:

```bash
go run ./cmd/spin-eval -model gpt-oss-120b -owner joi \
  -reasoning medium -max-tokens 2048
```

Changing the prompt, schema, or fixture meaning requires a new version.
Generation profiles are explicit comparison dimensions and do not alter the
fixture contract.

## Initial Joi baseline

The 2026-08-25 single-run baseline passed one of eight complete scenarios. All
eight responses were valid, strictly decoded JSON. The run produced 6,037
prompt tokens and 2,132 completion tokens; individual requests took 8.7–12.3
seconds through `control-joi.luv`.

The model correctly assigned 11 of 14 evidence relations, but often failed to
propagate those relations into the verdict or coverage state. It passed the
private-event source-laundering case. It failed the positive primary-source
control, two directly refuted claims, a universal claim with a counterexample,
the explicit conflict state, and two coverage-gap details. See the
[Gemma gate](audit/gemma-judge-gate.md#control-v1-executable-regression--2026-08-25)
for the case-level result.

This is development evidence, not a release estimate. Add new held-out cases
before accepting a prompt or deterministic reconciliation rule derived from
these failures, and run repeated trials before drawing calibration or failure-
rate conclusions.

### High-thinking comparison

A matched schema-v5 run on 2026-08-26 gave both `none` and `high` the same
2,048-token ceiling. Both passed one of eight complete scenarios and 11 of 14
evidence relations. High emitted no visible reasoning channel, used 13.6% more
completion tokens, and took 12.6% more request time. It improved one coverage-
gap detail and regressed one coverage state. Keep `none` as the atomic-judge
baseline; evaluate high separately for other stages rather than enabling it
globally.

### gpt-oss comparison

A matched 2026-08-26 run of `gpt-oss-120b` at medium reasoning passed five of
eight complete scenarios. It matched seven of eight claim roles, verdict
families, and coverage states, while matching the same 11 of 14 evidence
relations as Gemma. All eight responses included visible reasoning and were
protocol-complete.

Medium used 5,345 completion tokens and 126.6 seconds of summed request time,
versus Gemma `none` at 2,141 tokens and 83.0 seconds. That cost bought a material
quality gain, but not sole-judge reliability.

gpt-oss high reasoning passed two of eight at 2,048 tokens and produced one
empty-content failure. Raising only its ceiling to 4,096 tokens recovered two
cases, but a different response consumed the full budget and ended as truncated
JSON. The 4K run passed four of eight while using 151% more completion tokens
and 114% more request time than medium. Keep medium as the gpt-oss judgment
profile and use its 2,048-token allowance because visible reasoning consumes
completion budget. See the [matched model comparison](audit/atomic-judge-model-comparison.md)
for the case-level analysis and routing decision.
