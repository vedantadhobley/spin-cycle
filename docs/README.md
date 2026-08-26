# Spin Cycle documentation

This index routes project documentation. Code and deployed systems remain the
authority for current behavior. The working specification owns intended rebuild
behavior; the 2026 audit remains its point-in-time evidence base.

## Current

- [Go rebuild specification](spec/README.md) — working product boundary,
  claim-trace model, bounded verification method, and runtime responsibilities.
- [Rewrite audit](audit/README.md) — 2026-08-24 codebase, deployment, LLM,
  retrieval, and Go-rewrite assessment.
- [Methodology and complexity bakeoff](audit/methodology-bakeoff.md) — candidate
  verification methods, scope boundary, evaluation criteria, and Control
  gateway probes.
- [Evaluation harness](evaluation.md) — executable scenario format, Control
  runner, fixed request profiles, and measured model baselines.
- [Atomic-judge model comparison](audit/atomic-judge-model-comparison.md) —
  matched Gemma and gpt-oss quality, cost, latency, and routing evidence.
- [LLM call inventory](llm-calls.md) — detailed Python-era call flows and
  prompts; useful as behavior evidence, but partly predates the extraction WIP.
- [Extraction refactor notes](extraction-refactor-notes.md) — intent behind the
  unfinished extraction refactor on the current branch.
- [Joi LLM server](joi-llm-server.md) — archived 2026-04 direct-server notes;
  current integration uses the shared Control gateway contract.
- [Seed relevance filtering](seed-relevance-filtering.md) — historical search
  filtering design and measurements.
- [Deferred work](todo.md) — remaining stage corpora, held-out evaluation, and
  future Nexus load tests.

## Point-in-time evidence

- [Iran-war pipeline audit](audit-iran-war-progress.md) — manual assessment of
  one 33-claim run, including judge and synthesis failures. It is an evaluation
  artifact, not the current architecture specification.

## Repository-level documents

- [Project README](../README.md) — rebuild status and initial design direction.
- [Archived Python implementation](../archive/README.md) — frozen source and
  runtime reference retained for behavior evidence.
- [Architecture](../ARCHITECTURE.md) — detailed Python-era architecture. It is
  stale in several operational and extraction details; use the working
  specification for intended behavior and the rewrite audit for findings.
- [Roadmap](../ROADMAP.md) — historical roadmap and implementation notes, not a
  current commitment ledger.

## Archived plans

- [Rubric restructure plan](archived/rubric-restructure-plan.md) — completed or
  superseded rubric work.
- [Transcript pipeline plan](archived/transcript-pipeline-plan.md) — historical
  transcript pipeline implementation plan.
