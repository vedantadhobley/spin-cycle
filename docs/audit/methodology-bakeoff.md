# Verification methodology and complexity boundary

## Status

This is an experiment plan, not an accepted architecture. The Python pipeline,
the bounded audit proposal, LangGraph, and newer agentic methods are candidates.
The behavior and model-quality corpus decides which method survives.

The first [executable corpus and runner](../evaluation.md) now covers bounded
atomic judgment. It is method-neutral and separates protocol, evidence-binding,
coverage, and verdict failures. Extraction, decomposition, retrieval planning,
and parent aggregation still need their own fixtures before a full method can
win this bakeoff.

## Product boundary

Spin Cycle must not begin as a continuously reconciled model of the world. The
first Go release is an auditable verification ledger: it records what was
claimed, what evidence was available, how that evidence related to the claim,
what method ran, and why the result was or was not publishable.

Build these concepts first:

- immutable transcript or submitted-claim occurrences with exact spans;
- versioned verification runs;
- a run-local claim structure with logical and dependency relationships;
- immutable source snapshots and extracted passages;
- typed evidence bindings such as `supports`, `refutes`, `attribution_only`,
  `context`, `wrong_event`, and `irrelevant`;
- model calls, judgments, coverage, and publication outcomes; and
- idempotency, retry, and failure records.

Defer until a measured use case requires them:

- a global entity, event, or claim knowledge graph;
- automatic canonicalization of every claim across transcripts and time;
- continuous claim monitoring and truth-state revision;
- inferred relationship maps that no product query consumes;
- heterogeneous multi-agent debate; and
- a generic tool, agent, or graph framework embedded in the domain model.

Run-local structures may initially be versioned JSON artifacts in PostgreSQL.
Promote a field or relationship into normalized tables only when an invariant,
query, index, or migration requires it. Cross-run claim search can begin as a
derived index; it does not need to own canonical truth.

## Candidate methods

Evaluate methods independently of their implementation framework.

### A. Fixed staged baseline

Decompose once, plan retrieval, fetch in parallel, check coverage, allow one
follow-up, judge, and aggregate. This is the current audit proposal and the
control for quality, cost, and recoverability.

### B. Adaptive verify-or-search

At each iteration, the model either returns a supported result or one targeted
query for the remaining gap. The controller stops under an explicit budget and
cannot publish without valid evidence bindings. This is based on the
[FIRE method](https://arxiv.org/abs/2411.00784), but Spin Cycle must not treat
model confidence or parametric memory as evidence.

### C. Dynamic claim graph

Build and refine atomic claims, entities, event identity, temporal constraints,
and dependencies as evidence arrives. Verify ready nodes in parallel and expand
only unresolved nodes. This tests the dynamic-decomposition direction described
by [AFEV](https://arxiv.org/abs/2506.07446) without committing to a global
knowledge graph.

### D. Adversarial verification

Run independent support and refutation analyses, then reconcile them. Test this
only after simpler candidates because four Nexus workers serving the same Gemma
model provide throughput, not heterogeneous model diversity. Role prompts alone
do not remove correlated model errors.

## Framework boundary

[LangGraph](https://docs.langchain.com/oss/python/langgraph/overview) is a valid
Python or TypeScript experiment harness for cycles, conditional routing,
fan-out, and evaluator loops. It is not itself a verification method and has no
accepted production role here.

Do not run two durable authorities for the same state. If a LangGraph prototype
wins, choose one of these outcomes explicitly:

1. translate the accepted graph into Go and Temporal;
2. run a narrow stateless Python graph inside a Temporal-owned activity; or
3. replace Temporal for that workflow boundary and accept the polyglot runtime.

Do not checkpoint the same workflow independently in LangGraph and Temporal.

## Acceptance dimensions

Use the same training and held-out scenarios for every candidate. Record:

- extraction recall and unsupported-claim rate;
- exact span, speaker, referent, event, and date fidelity;
- logical equivalence and dependency preservation after decomposition;
- retrieved-passage relevance, contradiction discovery, and evidence coverage;
- citation entailment and evidence-role correctness;
- atomic and parent verdict accuracy, calibration, and abstention;
- high-confidence semantic failures as a separate release-blocking metric;
- LLM calls, input and output tokens, searches, fetches, and bytes;
- serial and four-slot wall time, queue delay, and tail latency; and
- retry, cancellation, replay, and partial-failure behavior.

Reject a candidate that another candidate dominates on quality and cost. Accept
additional graph, agent, storage, or runtime complexity only when it produces a
clear held-out quality gain, removes an observed failure class, or enforces a
required recovery invariant. A more elaborate explanation or trace is not a
quality gain by itself.

## Deprecated Joi gateway feasibility probe — 2026-08-24

This probe used `joi.luv`, which was retired on 2026-08-25. Preserve the result
as point-in-time model and methodology evidence. It does not establish the
current gateway or capacity contract.

The declared consumer endpoint `http://joi.luv` returned model IDs
`gemma-4-12b`, `gpt-oss-120b`, and `bge-m3`. A strict JSON-Schema smoke judgment
through `gemma-4-12b` completed successfully in 2.33 seconds with 64 input and
54 output tokens.

Four adaptive-controller calls then ran concurrently through the gateway:

| Controller | Scenario | Decision | Time |
|---|---|---|---:|
| generic | inaccessible private request | search | 8.98 s |
| explicit provenance rules | inaccessible private request | search | 10.85 s |
| generic | wrong-event temporal contamination | final: unverifiable | 9.98 s |
| explicit event-time rules | wrong-event temporal contamination | final: unverifiable | 9.59 s |

The four-call batch completed in about 10.85 seconds, confirming the current
Joi gateway can exercise all four Gemma slots. All responses were valid JSON
and avoided the prior high-level semantic errors when the evidence packet made
its limitations explicit.

The evidence accounting still failed the stronger contract. Both temporal
responses included the unrelated 2026 passage in `used_evidence` rather than
rejecting it, even under the explicit event-time instruction. The private-event
responses also counted reports repeating the interested assertion as used
evidence, although they correctly identified the corroboration gap.

This proves feasibility, not quality. Adaptive routing can work with Gemma and
can reduce unnecessary retrieval, but typed evidence bindings and validation
remain necessary regardless of orchestration method. Convert these cases into
executable scenarios before comparing full candidates.

## Canonical Control gateway verification — 2026-08-25

The replacement [`Control`](../../../../control/) gateways are
`http://control-joi.luv` and `http://control-nexus.luv`. Live verification found
Joi healthy and ready with all four configured models. Nexus remained powered
off: the gateway stayed healthy, `/ready` returned 503, and `/v1/models`
declared its configured models as unavailable. This is the expected discovery
contract and lets a client distinguish the gateway process from model
readiness.

A Spin-shaped strict JSON Schema judgment through Joi used explicit
`reasoning_effort: none`. It completed successfully in 2.10 seconds with 66
input and 51 output tokens. Four concurrent 498-token Gemma requests also all
succeeded. Control metrics classified the requests as `cold_long` and recorded
admission wait. Client-launch overhead prevents using the batch wall time as a
throughput measurement.

Typical Spin Cycle requests exceed Control's current 128-formatted-token
`cold_long` threshold. They therefore consume the one cold-long permit on a
physical node, even when that node advertises several raw backend slots. The
application must benchmark through Control, discover model readiness, and
avoid compiling a node or slot count. Control now owns capability validation,
request normalization, readiness, and physical admission; Spin Cycle owns
domain budgets, fair outstanding work, and Temporal retries after gateway
responses.
