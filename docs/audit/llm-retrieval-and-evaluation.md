# LLM, retrieval, and evaluation audit

## Current call inventory

The Python system has these distinct model tasks:

| Stage | Input shape | Output | Audit disposition |
|---|---|---|---|
| Unknown-speaker attribution | Transcript turns and nearby speakers | Speaker mapping | Keep as optional bounded task; deterministic cues first. |
| Decontextualization | Transcript chunk plus context | Standalone candidate claims | Keep, but require exact source-span linkage and referent tests. |
| Candidate synthesis | Semantically grouped candidates | Canonical claim candidates | Benchmark against deterministic representative selection. |
| Classification | Candidate claim batch | Type and verify decision | Merge with extraction or decomposition if evaluation supports it. |
| Duplicate synthesis | Similar claims | One canonical claim | Prefer occurrence-to-canonical data modeling over destructive merge. |
| Normalization | Parent claim | Normalized claim and date context | Benchmark merging into decomposition. Current prompt export is broken. |
| Decomposition | Claim and context | Atomic facts and roles | Keep as a structured stage. |
| Research agent | Fact, prefetched evidence, tool history | More queries and evidence | Replace default open-ended ReAct with bounded planning and execution. |
| Atomic judge | Fact and evidence | Verdict, confidence, citations | Keep, redesign context and schema. |
| Parent synthesis | Atomic judgments and claim structure | Final verdict and explanation | Split deterministic aggregation from optional public explanation. |
| Embedding | Claims and sentences | Vectors | Keep with explicit `bge-m3` model and versioned profile. |

Every task currently shares one generic maximum output budget of 16,384 tokens.
Outputs should instead be stage-specific. Most structured stages need hundreds
of tokens; explanations need low thousands, not 16K.

## Prompt and context pressure

Approximate static prompt sizes, using four characters per token, are:

| Call | Static system prompt | Approximate tokens before data |
|---|---:|---:|
| Decompose | 7,367 characters | 1,842 |
| Research agent | 9,070 characters | 2,268 |
| Atomic judge | 18,062 characters | 4,516 |
| Final synthesis | 5,052 characters | 1,263 |

The judge can receive up to 20 evidence items with about 8,000 characters each.
That alone can approach 40K tokens. Research can start with ten 5,000-character
pages, then append seed messages, searches, fetches, and tool history. Existing
worst cases do not fit a useful bounded inference contract.

## Rewrite context contract

Design to these application limits:

| Limit | Budget | Purpose |
|---|---:|---|
| Typical call | under 8K input tokens | Maintains useful parallel throughput. |
| Required maximum | 12K input tokens | Every normal stage must fit. |
| Hard application maximum | 16K input tokens | Exceptional bounded calls only. |
| Nexus deployment context | 24,576 usable tokens | Headroom for templates and variance, not a target payload. |

Judge contexts should contain the claim, its semantic role, and roughly 8–12
deduplicated passages with provenance. Full pages remain in source snapshots,
not the prompt. A coverage analysis may request one bounded follow-up round.

The live atomic-judge gate used ten passages capped at 1,200 characters and
measured 974–2,150 input tokens. Give that stage a 4K input budget and 800-token
output budget. The wider 8K/12K/16K contract remains for decomposition,
research planning, extraction, and explanation until their own corpora establish
smaller limits.

This contract answers the initial capacity question: 12K usable tokens per call
is sufficient for the redesigned pipeline, and 16K is the preferred service
allowance. Nexus's present 24,576-token context is ample. Larger prompts should
not be used merely because they fit; long prefills reduce cluster throughput.

## Nexus and Joi contract

Live `/v1/models` inspection on the audit date returned:

- Joi: `gemma-4-12b`, `gpt-oss-120b`, and `bge-m3`;
- Nexus: `gemma-4-12b` from the model catalog.

The model catalog is compatibility information, not Nexus readiness. Nexus's
accepted rack profile is one 24,576-token Gemma slot on each of four workers,
for four concurrent calls, alongside embedding capacity. Gemma explicitly uses
`--cache-ram 0 --ctx-checkpoints 0`; exact and append-only active-slot reuse
still works, while independent judgment calls receive no reuse. Multi-slot
profiles had memory or scheduling failures. Eight calls are not an application
contract.

Small Joi probes showed that Gemma can return strict JSON Schema output and can
make a forced native tool call. The Go adapter should use those protocol
features directly. Joi is slower and must not be treated as a throughput twin
for Nexus; it is useful for compatibility, stage evaluation, and possible
heavy-model escalation.

The [atomic-judge gate](gemma-judge-gate.md) shows that Gemma is viable for a
bounded first pass but not as the sole publication authority. Keep
`gpt-oss-120b` as an optional escalation for uncertain, conflicting, or
high-stakes cases, but do not expect it to repair weak retrieval: it repeated
Gemma's two remaining failures when given the same deficient evidence
contract.

## Required inference adapter

Use a small direct OpenAI-compatible HTTP adapter with:

- explicit `gemma-4-12b` and `bge-m3` model IDs;
- startup or diagnostic `/v1/models` compatibility validation;
- JSON Schema response format for structured stages;
- native tools only for deliberately agentic stages;
- model-neutral profiles, including supported `reasoning_effort`, without Qwen
  chat-template fields;
- per-stage input, output, timeout, and capacity limits;
- client-side validation of JSON Schema constraints and citation indices;
- typed permanent and retryable errors;
- `Retry-After` support for throttling and overload; and
- recorded request ID, model, endpoint profile, prompt/schema versions,
  parameters, token use, latency, retries, and degraded state.

Temporal should own retry scheduling. The adapter should not hide long sleep and
retry loops from workflow history. A single attempt may retry a connection only
when that narrow behavior is explicitly safe and measured.

Embedding requests must name `bge-m3`. The current Python request sends only
`input`, which is ambiguous on a multi-model gateway. Record the embedding
profile because pooling, normalization, dimensions, and model changes affect
stored-vector compatibility.

## Candidate bounded research design

Use this as the fixed staged baseline in the
[methodology bakeoff](methodology-bakeoff.md), not as a predetermined winner:

1. Gemma emits a structured research plan: query variants, source roles,
   entities, event identity, date bounds, and evidence requirements.
2. Go executes searches and safe fetches concurrently under resource limits.
3. Go snapshots sources, extracts passages, deduplicates them, and annotates
   provenance and independence.
4. A deterministic coverage check identifies missing support or contradiction.
5. Gemma may issue one follow-up plan for concrete gaps.
6. The atomic judge receives the bounded evidence packet.

An agentic escalation may remain for a measured class of hard cases, but it
must not be the default path.

The fetcher must:

- accept only HTTP(S) under an explicit source policy;
- canonicalize hostnames and validate exact domain boundaries;
- resolve DNS before connection and reject private, loopback, link-local,
  multicast, and tailnet ranges;
- repeat validation on every redirect;
- cap redirects, body bytes, content types, decompression, and wall time;
- preserve fetch time, final URL, status, content hash, and extraction version;
  and
- isolate browser rendering in a sandboxed, resource-capped worker when needed.

## Evidence semantics

Do not globally discard a source because it is government-operated,
interested, politically rated, or unrated. Store independent fields for:

- source identity and ownership;
- primary versus secondary evidence;
- relationship to the claim subject;
- factual-reliability annotation and its provider/version;
- whether a passage proves attribution or the underlying proposition;
- publication, update, retrieval, and event dates; and
- corroboration or contradiction groups.

Selection can weight these fields for a particular claim type. The raw evidence
and exclusion reason remain auditable.

## Evaluation gates

The rewrite needs three independent gates.

### Protocol gate

Use a deterministic fake OpenAI-compatible server to test schemas, streaming if
retained, native tools, error classification, timeouts, `Retry-After`, model
selection, token budgets, and request recording.

### Engineering gate

Test Temporal replay and retry-after-commit, PostgreSQL migrations and
constraints, concurrency limits, SSRF and redirect handling, partial failures,
and exact source-span preservation without a live model.

### Model-quality gate

Convert manual artifacts into a versioned scenario corpus. Score stages
separately:

- extraction recall and unsupported-claim rate;
- exact quote/span and speaker/referent fidelity;
- decomposition coverage and atomicity;
- query and retrieved-passage relevance;
- citation entailment and contradiction handling;
- atomic verdict accuracy and calibration;
- parent verdict accuracy, coverage behavior, and explanation faithfulness; and
- latency, tokens, and failure rate at accepted concurrency.

Assertions should target structure and judged quality, not exact stochastic
wording. The corpus must include the known Obama/Trump referent error, the Dover
logical-composition error, private conversations, forecasts, opinions,
classified assertions, conflicting evidence, zero-confidence inputs, and
commit-after-ack loss.

Run functional quality tests on Joi with application concurrency capped to the
current Nexus contract. The atomic judge has now been tested on Nexus; run the
remaining stage gates before scaffolding their adapters. Run fleet load tests
at four calls when nexus1–4 are ready. Increase capacity only after Nexus
documents and passes a new profile.
