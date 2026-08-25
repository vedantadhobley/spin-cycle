# Deferred work

## Evaluation corpus

- Add extraction fixtures for exact spans, speaker and referent preservation,
  unsupported claims, and filler suppression.
- Add decomposition fixtures for logical composition, temporal identity,
  attribution, universal quantifiers, forecasts, and counterfactuals.
- Add retrieval-plan, passage-selection, coverage, and parent-aggregation
  fixtures before comparing complete verification methods.
- Create new held-out atomic-judge cases before evaluating rules derived from
  the v1 failures.
- Run repeated fixed-profile trials to measure stochastic semantic and numeric-
  schema failure rates.
- Compare explicit aggregation instructions with deterministic reconciliation;
  do not silently coerce inconsistent model fields.
- Run parallel and tail-latency tests through `control-nexus.luv` when the fleet
  is ready.
