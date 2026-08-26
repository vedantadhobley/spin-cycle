# 2026 Go-rewrite audit

This package records the as-built audit completed on 2026-08-24 before the Go
rewrite. It distinguishes observed behavior from proposed design. The current
design candidate is the [Go rebuild specification](../spec/README.md); this
package remains its evidence base.

- [Findings and priorities](2026-08-24-findings.md) — scope, baseline, critical
  defects, risk register, and immediate decisions.
- [As-built system](as-built.md) — workflows, data flow, persistence, runtime,
  and operational behavior of the Python system.
- [LLM, retrieval, and evaluation](llm-retrieval-and-evaluation.md) — call
  inventory, context budget, Control gateway contract, retrieval risks, and
  model gates.
- [Gemma atomic-judge gate](gemma-judge-gate.md) — Nexus and Control quality,
  protocol, context, latency, cache, and failure evidence.
- [Atomic-judge model comparison](atomic-judge-model-comparison.md) — matched
  Gemma and gpt-oss quality, cost, latency, and provisional routing evidence.
- [Methodology and complexity bakeoff](methodology-bakeoff.md) — initial product
  boundary, competing verification methods, acceptance metrics, and gateway
  probes.
- [Go rewrite boundaries](go-rewrite.md) — proposed invariants, package
  boundaries, durable data model, migration sequence, and explicit non-goals.

## Status

The codebase audit is complete. Gemma and gpt-oss atomic-judge profiles are
measured; the remaining model stages still need versioned corpora. The rewrite
proposal is a recommendation, not a landed decision record. Before
implementation, accept or revise the decisions listed in
[the findings](2026-08-24-findings.md#decisions-required-before-scaffolding).

The current Python branch and running production deployment must remain
available as behavior references until the Go service passes replay and quality
gates.
