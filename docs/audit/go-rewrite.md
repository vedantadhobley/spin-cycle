# Proposed Go rewrite boundaries

This is the audit's initial recommended design. It becomes authoritative only
after the decisions in
[the findings](2026-08-24-findings.md#decisions-required-before-scaffolding)
are accepted and the
[methodology bakeoff](methodology-bakeoff.md) selects the verification method.

## Preserve, redesign, and retire

| Disposition | Element | Reason |
|---|---|---|
| Preserve | Transcript-to-claim-to-atomic-fact product model | It matches the domain and supports explainable verification. |
| Preserve | Temporal | Durable orchestration and replay fit long, failure-prone work. |
| Preserve | PostgreSQL | Relational constraints suit identity, provenance, and run history. |
| Preserve | Exact transcript quotes and source provenance | They are the audit foundation for every transformation. |
| Preserve temporarily | Running Python deployment and selected source commits | They provide behavior and rollback evidence during replacement. |
| Redesign | Extraction, canonicalization, and deduplication | Separate source occurrences from canonical claims; never erase provenance. |
| Redesign | Research | Use a bounded plan, deterministic execution, coverage check, and one follow-up. |
| Redesign | Verdict synthesis | Domain rules aggregate explicit roles; LLM explains but does not hide coverage loss. |
| Redesign | Capacity | Isolate chat, embedding, fetch, browser, database, and CPU budgets. |
| Redesign | Persistence | Immutable, versioned runs with database-enforced idempotency. |
| Evaluate | LangGraph | It may accelerate cyclic and multi-agent experiments, but it is not a method and its production/runtime cost must beat direct orchestration. |
| Retire by default | LangChain integration wrappers | Keep the inference and domain contracts independent of framework message and tool types. |
| Retire | Regex as the normal structured-output parser | The active servers support JSON Schema. |
| Retire | Qwen-specific request fields and implicit model selection | Nexus and Joi expose explicit model IDs and shared protocols. |
| Retire | Blanket source blocklists as truth policy | Source role and reliability are claim-specific metadata. |
| Retire | One global claim queue and one concurrency knob | They prevent fair use of distributed inference and unrelated resources. |

SpaCy, Wikidata, MBFC, and every search provider remain experiments. Keep one
only where a corpus shows measurable value after latency and failure costs.

## Domain invariants

The Go design must enforce these invariants:

1. Every derived claim points to one or more immutable source occurrences and
   exact transcript spans.
2. A transformation never overwrites its input; it creates a versioned artifact.
3. Every workflow and activity effect has a stable idempotency key.
4. Retrying after a committed write returns the same logical result without
   duplicate side effects.
5. Every model result records the exact model and prompt/schema/profile version.
6. Every evidence passage points to an immutable source snapshot and offsets.
7. Attribution evidence and proposition evidence are distinct.
8. A verdict records required coverage, achieved coverage, failed stages, and
   degraded state.
9. A transcript cannot be `complete` while required claims are failed or
   silently absent.
10. Workflow commands are deterministic; unordered values are sorted before use.
11. Inference capacity is configuration and runtime state, never a compiled
    assumption.
12. No model call exceeds the stage context contract.

## Candidate package shape

Keep binaries thin and domain packages independent of transport and storage.

```text
cmd/
  api/                 HTTP composition root
  worker/              Temporal worker composition root
  migrate/             explicit schema migration command
  repair/              explicit, idempotent recovery operations

internal/
  domain/              claim, occurrence, fact, evidence, judgment, verdict
  application/         use cases and transaction boundaries
  inference/           model-neutral ports, schemas, budgets, typed errors
  retrieval/           plans, search/fetch ports, passages, coverage
  persistence/         PostgreSQL repositories and migration adapters
  activity/            idempotent Temporal activity implementations
  workflow/            deterministic ID-only orchestration
  api/                  HTTP handlers and boundary validation
  observability/       metrics and shared event vocabulary
  config/              validated environment configuration

migrations/            sole ordered schema authority
testdata/scenarios/    versioned deterministic and model-quality corpus
```

Do not create interfaces for every package. Define a port where a domain or
application test needs to replace an external effect: inference, search, fetch,
clock, event publication, and persistence transaction boundaries are concrete
examples.

## Durable data shape

Use immutable run records rather than overwriting one verdict per claim. Exact
table names can change, but these identities are required:

| Record | Purpose |
|---|---|
| Transcript and turn | Original input plus provider identity and normalized timing. |
| Claim occurrence | Exact span, quote, speaker, and local context in one transcript. |
| Canonical claim | Stable proposition linked to all supporting occurrences. |
| Transformation run | Versioned extraction, normalization, grouping, or decomposition invocation. |
| Atomic fact | Verifiable proposition with semantic role in its parent claim. |
| Research run and query | Bounded plan, execution state, and coverage requirements. |
| Source snapshot | Canonical/final URL, fetch metadata, bytes or object reference, and hash. |
| Evidence passage | Snapshot offsets, extracted text, relevance, role, and provenance. |
| Atomic judgment | Verdict, confidence, citations, model run, and failure state. |
| Verdict run | Parent aggregation, coverage, explanation, versions, and publication state. |
| Model call | Endpoint profile, model, prompt/schema/profile, parameters, usage, and timing. |

Database constraints should enforce confidence ranges, nonempty IDs, unique
idempotency keys, immutable run identity, required foreign keys, and allowed
state transitions where practical. Use transactions for local state changes.
Publish cross-project events through an outbox if a real subscriber exists.

## Reference workflow boundaries

This is the fixed staged baseline for the methodology bakeoff, not an accepted
workflow topology.

Workflows pass IDs, small plans, and summaries. Activities load and store large
artifacts. Suggested orchestration:

```text
IngestTranscript
  -> ExtractClaims
  -> CanonicalizeClaims
  -> VerifyClaim children under fair per-transcript limits
  -> FinalizeTranscript from explicit child outcomes

VerifyClaim
  -> DecomposeClaim
  -> ResearchFact children under inference/fetch limits
  -> JudgeFact children under inference limits
  -> AggregateVerdict
  -> ExplainVerdict when required
```

Use separate task queues or worker deployments where independent scaling or
resource isolation is concrete: browser fetch and inference are strong
candidates. A local limiter can protect a process, but Control admission owns
physical model capacity. Chat, embedding, browser, ordinary HTTP, database, and
CPU work need separate controls.

Each long activity heartbeats progress and obeys cancellation. Persist source
snapshots and passages incrementally so retries resume. Continue as new before
history size becomes a concern, especially for large transcript orchestration.

## Verdict behavior

Model the parent claim's logical structure explicitly: conjunction,
disjunction, temporal sequence, attribution, comparison, causal statement, and
supporting versus core facts. Aggregate atomic judgments with versioned domain
rules. Missing a core fact produces a coverage state; it does not become an
ordinary weighted average.

The optional LLM explanation receives the claim structure, atomic judgments,
citations, and deterministic aggregate. It may explain the result but cannot
change citations, coverage, or the aggregate without producing a separately
validated conflict that routes to escalation.

Use typed outcomes such as `complete`, `degraded`, `unverifiable`, `failed`, and
`cancelled`. `Unverifiable` is an epistemic result; `failed` is an execution
result. Do not conflate them.

## API and events

The API owns request validation and durable submission identity. A repeated
request with the same idempotency key returns the same resource. Temporal
workflow IDs derive from durable run IDs, so database and workflow recovery can
reconcile safely.

Inference remains HTTP RPC through the environment-selected Joi or Nexus
Control gateway. Do not place request/response model calls on NATS. If
vedanta-systems or another service subscribes to status updates, publish
versioned lifecycle events through workspace NATS. Otherwise, retain HTTP
polling and avoid introducing an unused broker dependency.

## Observability

Emit structured logs and Prometheus metrics with bounded labels for:

- workflow and activity outcomes and retries;
- queue delay and active work per resource class;
- model latency, input/output tokens, context rejection, schema failure, and
  overload;
- search/fetch latency, bytes, rejection reason, and evidence yield;
- stage coverage, degraded results, and escalation rate; and
- database transaction and idempotency-conflict outcomes.

Store high-cardinality request, source, claim, and run IDs in logs and database
records, not metric labels. Add tracing only after metrics and durable run
records leave a concrete cross-service question unanswered.

## Test architecture

Adopt the useful parts of Found Footy's rebuild approach:

- containerized Go checks with pinned tools;
- Testcontainers PostgreSQL for repository and migration tests;
- Temporal's Go test suite plus replay tests;
- direct adapter contract tests against deterministic fakes;
- YAML scenarios for workflow and domain behavior; and
- side-by-side replay against archived Python inputs and outputs.

Do not copy Found Footy mechanically. Its historical plan differs from its
landed architecture, and Spin Cycle needs stronger epistemic, provenance, and
model-quality tests than a media pipeline.

## Migration sequence

1. Freeze the repository's Python behavior baseline under `archive/`, retain the
   live deployment for rollback, and document each WIP feature as keep, change,
   or reject.
2. Convert existing transcripts, claims, audits, and failure cases into a
   versioned scenario corpus.
3. Convert the completed Nexus atomic-judge gate into executable scenarios and
   benchmark the remaining Gemma stages under the 12K/16K application context
   contract through Control discovery and admission.
4. Accept the initial model routing and verdict semantics.
5. Scaffold the Go module, migrations, domain types, inference contract, and
   deterministic test fakes.
6. Implement ingestion and extraction with exact provenance.
7. Implement bounded retrieval, atomic judging, and deterministic aggregation.
8. Replay the corpus side by side; classify every material divergence.
9. Shadow production inputs without publishing Go results.
10. Cut over behind a reversible routing change while retaining the Python
    deployment and database backup path.
11. Retire and operationally archive the live Python deployment only after
    parity, quality, retry, migration, and operations gates pass.

## Not part of the initial scaffold

- assuming any raw backend slot or worker count as application capacity;
- autonomous open-ended web agents;
- a generic workflow or LLM framework;
- NATS as an inference transport;
- a public authentication system unless the service boundary requires one;
- automatic migration of production data before the new schema is exercised on
  a copy; or
- deletion of Python history, audit artifacts, or the live rollback deployment.
