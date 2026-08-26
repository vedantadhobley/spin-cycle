# spin-cycle — Agent Context

Spin Cycle is an auditable transcript and claim-verification pipeline. A
ground-up Go rebuild is underway. Check `git status` before assuming the active
branch.

## Start here

1. Read [`docs/README.md`](./docs/README.md).
2. Read the [working rebuild specification](./docs/spec/README.md) before
   design or code work, then use the [rewrite audit](./docs/audit/README.md) as
   its evidence base.
3. Treat [`archive/`](./archive/) as Python behavior evidence, not a source
   template.
4. For Nexus, Joi, network, or cross-project work, read the workspace
   [homelab topology](../../vedanta-dhobley/docs/topology.md) and verify live
   state.

## Current rebuild boundary

- `main` remains the pre-rebuild line.
- `rebuild/go` starts from the audited `fix/verification-audit-iran-war` line.
- The Python source and build/runtime files are frozen in [`archive/`](./archive/).
- The live Python deployment and databases are not retired by the repository
  archive.
- No production Go scaffold exists yet. The Go evaluation runner and versioned
  atomic-judge corpus are the only new runtime code. Accept the working
  specification before the domain scaffold; add each stage's executable gate
  before that stage becomes production eligible.

The working specification selects Temporal, PostgreSQL, and a bounded
evidence-obligation workflow for review. It keeps LangGraph out of the
production runtime and limits the claim graph to one verification run. The
[methodology bakeoff](./docs/audit/methodology-bakeoff.md) remains the evidence
and alternative-method record. Do not scaffold production behavior until the
working specification is accepted.

## Required invariants

- Preserve exact transcript spans and immutable source provenance through every
  transformation.
- Persist versioned runs; never overwrite an input artifact with a derived
  result.
- Make every workflow and activity effect idempotent after commit and lost
  acknowledgement.
- Pass IDs and small summaries through Temporal. Activities load and store
  large artifacts.
- Keep workflow code deterministic and add replay tests.
- Record the endpoint profile, exact model ID, prompt/schema/profile versions,
  parameters, token use, latency, and retry outcome for every model call.
- Use JSON Schema for structured model output and validate it again in the
  client.
- Keep prompts and domain contracts model-neutral. Model profiles are
  configuration.
- Enforce stage context limits: normal stages fit within 12K input tokens;
  exceptional bounded calls may use 16K. The atomic judge targets 4K input.
  Its measured completion caps are 800 tokens for Gemma `none` and 2,048 for
  gpt-oss `medium`, whose visible reasoning shares the completion budget.
- Treat `unverifiable` as an epistemic result and `failed` as an execution
  result. Never publish partial coverage as ordinary completion.

## Infrastructure and project ownership

Workspace-wide operating rules live in
[`vedanta-dhobley`](../../vedanta-dhobley/AGENTS.md). This repo owns Spin Cycle
domain behavior, architecture, decisions, migrations, tests, and deployment
configuration.

- Inference is HTTP RPC through an environment-selected Control gateway:
  `http://control-joi.luv` or `http://control-nexus.luv`. Do not use the retired
  Joi/Nexus gateway identities or direct backend ports.
- Query `/v1/models`; `data` contains ready models and `configured_models`
  declares the complete contract. Validate the model ID, contract version,
  workload, readiness, and capabilities. Current evaluated IDs are
  `gemma-4-12b`, `gpt-oss-120b`, and `bge-m3`.
- Gemma structured output supports explicit `reasoning_effort: none` and
  `high` under the current Control contract. Select it by measured stage
  profile. The measured gpt-oss atomic-judge profile is `medium`; `high`
  remained less accurate and more than doubled cost at both 2K and 4K
  completion ceilings. Do not send backend-private fields or cache hints
  through Control.
- Control owns physical admission. The application must not compile a node or
  slot count; it handles 429 and 503 responses according to `Retry-After`.
- Use NATS only when another service consumes a lifecycle event. Do not use it
  as inference transport.
- Docker Compose remains the service source of truth. Declare container and
  internal cache limits before deployment.
- Never read, move, stage, or print `.env` or backup environment files.

## Documentation

Route current documentation through [`docs/README.md`](./docs/README.md). Put
accepted project decisions in a project decision log, deferred work in
`docs/todo.md`, and behavioral scenarios under `testdata/scenarios/`. Repair
inbound links whenever archive or documentation paths move.
