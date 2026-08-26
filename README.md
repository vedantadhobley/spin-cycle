# Spin Cycle

Spin Cycle turns transcripts and submitted claims into auditable verification
records. It preserves the source wording, decomposes each claim into explicit
facts, gathers bounded evidence, and publishes a verdict only when coverage and
provenance requirements are satisfied.

## Rebuild status

The project is beginning a ground-up Go rebuild. The audited Python
implementation is frozen under [`archive/`](./archive/) as behavior and failure
evidence; it is not the architecture template for the replacement. The existing
Python deployment and its data are unchanged by this repository move.

`main` remains the pre-rebuild line. Rewrite work started from the more recent
`fix/verification-audit-iran-war` source line on `rebuild/go`, so the unfinished
work and audit evidence remain available without presenting them as a stable
release.

There is no production Go runtime at the repository root yet. The first Go
artifact is a method-neutral [evaluation harness](./docs/evaluation.md) with a
versioned atomic-judge corpus. Production scaffolding follows acceptance of the
working [Go rebuild specification](./docs/spec/README.md). Each stage gains its
own behavior and model-quality cases before that stage becomes production
eligible; completing every corpus is not a prerequisite for the domain
scaffold.

## Initial design direction

- Go for the application and workers.
- Temporal for durable orchestration, retry, cancellation, and recovery.
- PostgreSQL as the durable authority for provenance, run history, and
  idempotency.
- Direct OpenAI-compatible inference through the shared Control gateways, with
  capability discovery, explicit model IDs, JSON Schema outputs, and per-stage
  budgets.
- Gemma 4 12B as the parallel first-pass model and gpt-oss 120B medium as the
  current escalation candidate, without embedding model-specific prompt or
  transport behavior into domain code.
- A bounded evidence-obligation workflow and run-scoped claim trace as the
  working design. The earlier methodology bakeoff remains the alternative
  record; LangGraph is not part of the proposed production runtime.

These are proposed boundaries until recorded in the project decision log.

## Start here

- [`docs/README.md`](./docs/README.md) routes all current and historical
  documentation.
- [`docs/spec/README.md`](./docs/spec/README.md) defines the working rebuild
  behavior and complexity boundary.
- [`docs/audit/README.md`](./docs/audit/README.md) contains the codebase audit,
  model judgment gates, and proposed Go boundaries.
- [`archive/README.md`](./archive/README.md) explains the frozen Python
  reference.
