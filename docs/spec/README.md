# Go rebuild specification

## Status

This is the working specification for review before production scaffolding.
It converts the Python audit into a coherent replacement design. The audit
documents remain evidence; this package defines the intended new behavior.

The central design decision is:

> Build a bounded claim-trace ledger, not an autonomous research agent and not
> a continuously reconciled model of the world.

Spin Cycle records what a source said, how that statement was interpreted,
which smaller propositions it depends on, what evidence was gathered, how the
evidence relates, which obligations remain open, and why a result can or cannot
be published. Every transformation is versioned and reversible by creating a
new run.

## Reading order

1. [Product and complexity boundary](product.md) — intended outcome, retained
   ideas, rejected behavior, release scope, and the line against unbounded
   complexity.
2. [Claim-trace model](claim-trace.md) — durable records, typed edges,
   identity, provenance, and graph boundary.
3. [Verification workflow](verification.md) — evidence obligations, bounded
   research, judgment, deterministic aggregation, LLM roles, Temporal, and
   resource limits.

## Design summary

- Immutable source occurrences are the roots of the trace.
- A claim interpretation never replaces its source wording.
- Grouping and canonicalization are versioned assertions, not destructive
  identity merges.
- A verification run owns a bounded directed acyclic claim graph.
- Evidence requirements are first-class records with explicit completion
  states.
- Retrieval targets requirements rather than accumulating pages for an agent.
- Model outputs are typed proposals. Go validates identities, relationships,
  coverage, state transitions, and publication eligibility.
- Parent verdicts follow explicit claim structure and coverage rules. An LLM
  may explain the result but may not silently change it.
- PostgreSQL is the artifact and state authority. Temporal is the durable
  execution authority. Control is the inference-capacity authority.

## Decisions this draft makes

- Preserve Go, Temporal, PostgreSQL, and direct HTTP inference through Control.
- Start with a bounded adaptive workflow: one initial research round and at
  most one requirement-specific follow-up round.
- Store a run-scoped audit DAG in PostgreSQL. Do not add a graph database.
- Keep cross-run claim similarity as a derived search facility. Do not create
  one mutable global canonical claim.
- Keep LangGraph out of the production runtime. It remains available only for
  a measured experiment that cannot be expressed cleanly in the bounded state
  machine.
- Use Gemma for parallel bounded proposals and gpt-oss medium as an optional
  escalation profile. Model routing never changes the publication invariants.

## Decisions still requiring review

- Which parent-claim logical forms must ship in the first release beyond
  conjunction, disjunction, attribution, comparison, and quantification.
- Whether the first release permits user-confirmed cross-run proposition
  equivalence or exposes similarity only as a search suggestion.
- Who or what may initiate a superseding verification run, and whether the API
  presents the latest publication or the complete history by default.
- Which lifecycle event, if any, has a real external NATS subscriber.

These choices do not block the domain model. They change policy profiles and
API behavior, not the provenance foundation.
