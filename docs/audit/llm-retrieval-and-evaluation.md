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
| Accepted Nexus worker allocation | 24,576 usable tokens | Headroom for templates and variance, not a target payload. |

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
allowance. The accepted Nexus worker allocation of 24,576 tokens is ample.
Larger prompts should not be used merely because they fit; long prefills reduce
cluster throughput.

## Control gateway contract

As of 2026-08-25, [`~/workspace/control`](../../../../control/) is the serving and
consumer-contract authority for Joi and Nexus. The old `joi.luv`, `nexus.luv`,
`joi-control-plane`, and `nexus-control-plane` identities are retired. Spin
Cycle must use the environment-selected canonical gateway:

- `http://control-joi.luv` for Joi; or
- `http://control-nexus.luv` for Nexus.

`/health` reports the gateway process. `/ready` reports whether every configured
model is ready. In `/v1/models`, `data` contains ready models while
`configured_models` also declares unavailable models and their capabilities.
On 2026-08-25, Joi was ready with `gemma-4-12b`, `gpt-oss-120b`, `bge-m3`, and
Whisper. Nexus was intentionally powered off: its gateway was healthy, readiness
returned 503, and all configured models appeared as `ready: false`.

Control validates a typed request contract before physical admission. Live
schema v5 advertises Gemma `none` and `high` reasoning, with `none` as the
default, and supports JSON Schema at either effort. High enables the thought
channel but does not guarantee observable reasoning. Function tools remain
text-only and do not support parallel calls. Use only advertised request
fields. Backend fields such as `cache_prompt`, `chat_template_kwargs`, and
private sampler or resource controls are not part of the public contract.

Raw backend slots are not application capacity. Control currently admits four
raw Gemma slots on Joi and two on nexus0, but each physical node has one
`cold_long` permit. The current threshold is 128 formatted prompt tokens, so
normal Spin Cycle requests are cold-long and are effectively limited to one
such request per ready node. Additional Nexus workers increase admitted
capacity dynamically; Spin Cycle must not encode the rack or slot count.

A 2026-08-25 Joi probe sent four concurrent 498-token requests through Control.
All succeeded and gateway metrics classified all four as `cold_long`, with
nonzero admission wait. Client launch overhead made that probe unsuitable as a
throughput benchmark. Benchmark application scenarios through Control rather
than inferring throughput from backend slots.

Control may wait up to 60 seconds for admission, then returns 429
`capacity_exceeded` with `Retry-After`. An unavailable model returns 503
`model_unavailable` with `Retry-After`. Temporal owns retry scheduling after
either response. Joi remains useful for model-quality and protocol evaluation,
but it is not a throughput twin for the eventual Nexus fleet.

The [Gemma gate](gemma-judge-gate.md) shows that Gemma is viable for a bounded
first pass but not as the sole publication authority. The matched
[model comparison](atomic-judge-model-comparison.md) makes gpt-oss medium the
current optional escalation profile for uncertain, conflicting, or high-stakes
cases. It passed five of eight complete scenarios versus Gemma's one of eight,
but still failed explicit semantic invariants. Neither model can repair weak
retrieval or replace deterministic result validation.

## Required inference adapter

Use a small direct OpenAI-compatible HTTP adapter with:

- an environment-selected Control gateway URL;
- explicit `gemma-4-12b`, `gpt-oss-120b`, and `bge-m3` model IDs where the stage
  profile permits them;
- startup and diagnostic validation of `contract_version`, ownership,
  workload, readiness, and advertised capabilities from `/v1/models`;
- JSON Schema response format for structured stages;
- an explicit, measured model and reasoning effort for each stage: Gemma
  `none` for the atomic first pass and gpt-oss `medium` for its current
  escalation profile;
- native tools only for deliberately agentic stages;
- model-neutral profiles without Qwen or backend-private request fields;
- per-stage input, output, timeout, and local outstanding-work limits;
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

Run functional quality tests through the Joi Control gateway. The atomic judge
has been tested on Nexus; run the remaining stage gates before scaffolding
their adapters. Run fleet load tests through the Nexus Control gateway as
workers become ready. Let discovery and admission expose live capacity; change
application outstanding-work limits only from measured workload evidence.
