# Product and complexity boundary

## Product outcome

Spin Cycle turns a transcript passage or submitted statement into an auditable
verification record. A reader must be able to answer:

- What exact words were claimed, by whom, where, and when?
- How did Spin Cycle turn those words into a context-complete proposition?
- Which atomic propositions and logical relationships determine the result?
- What evidence was sought, found, rejected, or still missing?
- Does each cited passage support, refute, attribute, contextualize, or concern
  a different event from the exact proposition?
- Which deterministic rules and model calls contributed to the result?
- Why was the result published, withheld, degraded, or marked unverifiable?

The trace is the product. The verdict is one terminal artifact in that trace.

## Preserve from the Python system

The Python implementation had a sound methodological core:

- preserve transcript context and identify verifiable claims;
- distinguish a parent claim from its atomic propositions;
- research each proposition against external evidence;
- check whether evidence coverage is sufficient;
- allow targeted follow-up when a concrete gap remains; and
- synthesize a source-backed parent result.

The rebuild preserves those ideas. It does not preserve the existing source
shape, prompt ownership, persistence shortcuts, or open-ended agent loop.

## Replace

| Python behavior | Replacement |
|---|---|
| A transformed claim can become the durable identity. | Immutable occurrence plus versioned interpretation. |
| Embedding deduplication can destructively merge claims. | Versioned grouping assertion with every occurrence retained. |
| Normalization and decomposition are opaque LLM handoffs. | Typed derived artifacts with source links and validated structure. |
| Research accumulates pages in a long ReAct history. | Explicit evidence obligations, bounded query plans, and immutable source snapshots. |
| Coverage is mostly prompt reasoning. | Persisted requirement states derived from evidence bindings. |
| One model judgment owns evidence interpretation and verdict. | Separate binding proposals, coverage rules, judgment, and publication validation. |
| Parent synthesis averages or asks an LLM to reconcile facts. | Versioned logical aggregation with an optional constrained explanation. |
| One current verdict overwrites history. | Immutable verification and publication runs with supersession links. |
| One concurrency limit covers unrelated resources. | Independent budgets for inference, search, fetch, browser, database, and CPU work. |

## Initial release boundary

The first Go release supports:

- transcript ingestion and direct claim submission;
- exact source spans, speaker identity, local context, and timestamps;
- versioned claim interpretation and conservative grouping;
- bounded decomposition into a run-local claim structure;
- empirical, attribution, forecast, comparison, evaluative, and quantified
  proposition policies;
- evidence planning, search, safe fetch, snapshotting, passage extraction, and
  relation assessment;
- deterministic coverage and parent aggregation;
- optional model escalation and explanation;
- immutable run history and a complete trace API; and
- retry-safe Temporal execution and PostgreSQL persistence.

The release may return `unverifiable`, `degraded`, or `failed`. It must never
invent ordinary completion when evidence or execution is incomplete.

## Complexity boundary

The hard line is an audit graph for one verification, not a general knowledge
graph.

Build now:

- source-to-occurrence-to-proposition provenance;
- run-local decomposition and logical dependencies;
- evidence requirements and typed evidence bindings;
- versioned judgments, aggregates, and publication decisions;
- explicit supersession between runs; and
- derived cross-run similarity search.

Do not build now:

- global entity resolution;
- a single canonical identity for every proposition ever observed;
- automatic truth maintenance as the world changes;
- recursive verification of every new claim found in evidence;
- inferred relationship maps without a product query;
- an ontology editor or general graph query language;
- unbounded plan/search/fetch cycles;
- default multi-agent debate or voting; or
- a second durable workflow engine.

An evidence source may introduce a related claim. The initial system records it
as a suggestion linked to the current run. It does not automatically expand the
verification graph or spend another research budget.

## Complexity admission rule

Add a record type, edge, loop, model call, service, or framework only when it
does at least one of these:

1. enforces a provenance, correctness, security, or recovery invariant;
2. answers a concrete user or operator query;
3. removes a measured failure class on held-out scenarios; or
4. improves measured quality, latency, or cost without violating the first two.

An elaborate trace, explanation, or architecture is not useful by itself. If a
field has no invariant, query, or decision attached to it, keep it inside the
versioned raw artifact until a real need promotes it.

## Bounded defaults

Defaults are policy profiles and may change from measured evidence. Every run
records the selected profile.

| Boundary | Initial default | Exhaustion behavior |
|---|---:|---|
| Atomic propositions per parent claim | 16 | Require an explicit split or return degraded decomposition. |
| Evidence requirements per atomic proposition | 8 | Reject the plan and request a smaller policy-valid set. |
| Research rounds | 2 | Initial round plus one gap-specific follow-up. |
| Selected passages per atomic judgment | 12 | Rank and retain exclusions; do not expand the prompt. |
| Normal model input | 12K tokens | Compact from durable artifacts or fail the stage. |
| Exceptional model input | 16K tokens | No automatic overflow beyond this limit. |
| Graph expansion from discovered claims | 0 | Record suggestions without automatic verification. |

These are circuit breakers, not targets. Most claims should use materially less
work.

## Success criteria

The rebuild is better only if it improves all required dimensions:

- provenance: every conclusion reaches exact source and evidence spans;
- correctness: no silent claim mutation, coverage loss, or unsupported merge;
- recoverability: retries cannot duplicate effects or falsely complete work;
- auditability: every transformation and policy version is reproducible;
- efficiency: bounded prompts, fetches, rounds, and independent concurrency;
- portability: domain behavior does not depend on one model or serving engine;
  and
- comprehensibility: an operator can explain the state without reconstructing
  an agent conversation.

Model benchmark scores are supporting evidence for these criteria. They are not
the product specification and do not choose the architecture alone.
