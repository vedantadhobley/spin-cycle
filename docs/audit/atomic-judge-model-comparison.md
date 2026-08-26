# Atomic-judge model comparison — 2026-08-26

## Outcome

`gpt-oss-120b` at medium reasoning is the strongest atomic-judge profile
measured on the locked v1 corpus, but it does not pass as a sole publication
authority. It passed five of eight complete scenarios, compared with one of
eight for both measured Gemma profiles. Its advantage came from better
consistency between evidence bindings, coverage, and verdicts rather than
better raw evidence-relation accuracy.

High reasoning is not the accepted gpt-oss atomic-judge profile. At a
2,048-token ceiling it passed two of eight scenarios and returned empty content
once. A repeat with a 4,096-token ceiling passed four of eight, but used 2.5
times medium's completion tokens and 2.1 times its request time. Use medium for
further gpt-oss judgment evaluation.

No measured profile can publish a final verdict alone. The application still
needs deterministic validation of claim role, evidence relation, coverage,
and verdict consistency.

## Matched contract

The initial four runs used the same versioned corpus, prompt, JSON Schema,
temperature zero, seed zero, and 2,048-token completion ceiling through
`http://control-joi.luv`. The follow-up changed only the gpt-oss high ceiling to
4,096 tokens. Control contract version 5 advertised and accepted each selected
reasoning effort. Expected answers were never included in the prompt.

The compared profiles were:

- `gemma-4-12b` owned by `nexus`, at `none` and `high`;
- `gpt-oss-120b` owned by `joi`, at `medium` and `high`.

These are one-run development measurements. Add held-out cases and repeat the
fixed profiles before treating the scores as calibrated failure rates.

## Quality results

| Measure | Gemma `none` 2K | Gemma `high` 2K | gpt-oss `medium` 2K | gpt-oss `high` 2K | gpt-oss `high` 4K |
|---|---:|---:|---:|---:|---:|
| Complete scenarios | 1/8 | 1/8 | **5/8** | 2/8 | 4/8 |
| Claim roles | 6/8 | 6/8 | **7/8** | 5/8 | 6/8 |
| Verdict families | 4/8 | 4/8 | **7/8** | 7/8 | 7/8 |
| Coverage states | 5/8 | 4/8 | **7/8** | 6/8 | 6/8 |
| Evidence relations | 11/14 | 11/14 | 11/14 | **12/14** | **12/14** |
| Protocol-complete responses | 8/8 | 8/8 | 8/8 | 7/8 | 7/8 |

The gpt-oss medium failures were narrow in two cases:

- it labeled evidence about a later event as `context` instead of the prompt's
  required `wrong_event`, while correctly explaining that the evidence could
  not establish the earlier rationale;
- it correctly bound equal-authority evidence as one support and one
  refutation, but labeled coverage `incomplete` instead of `conflicting`.

The undefined-superlative case remained a broad semantic failure. Medium
treated an unevaluable opinion as an empirical claim, treated two
metric-specific rankings as global refutations, duplicated a missing
requirement, omitted `quantitative_scope`, and returned `false` instead of
`unverifiable`.

At both ceilings, high corrected all evidence relations in its seven decoded
responses, but regressed claim roles and required coverage gaps. At 4K it
recovered the private-event and universal-claim cases. It retained the wrong
role for the later-rationale case, omitted `future_outcome`, and mislabeled
equal-authority conflict coverage. The superlative response consumed exactly
4,096 completion tokens and ended as truncated JSON. More visible deliberation
did not improve complete contract compliance beyond medium.

## Cost and latency

| Measure | Gemma `none` 2K | Gemma `high` 2K | gpt-oss `medium` 2K | gpt-oss `high` 2K | gpt-oss `high` 4K |
|---|---:|---:|---:|---:|---:|
| Prompt tokens reported | 6,037 | 6,021 | 5,830 | 5,098\* | 5,830 |
| Completion tokens reported | 2,141 | 2,432 | 5,345 | 10,074\* | 13,425 |
| Sum of recorded request times | 83.0 s | 93.5 s | 126.6 s | 256.2 s\* | 271.5 s |
| Recorded request-time range | 8.7–12.4 s | 9.1–17.3 s | 10.5–27.2 s | 25.2–49.6 s\* | 20.1–82.7 s |
| Visible reasoning responses | 0/8 | 0/8 | 8/8 | 7/8 | 8/8 |

\* The gpt-oss high totals cover seven completed responses. The empty-content
failure was captured before the evaluator preserved metadata from rejected
completions, so that report lacks its usage and duration. Across those same
seven scenarios, medium used 4,597 completion tokens and 109.6 seconds of
recorded request time; high used 119% more completion tokens and 134% more
request time.

The 4K high repeat preserved metadata for its truncated response. Against
medium on all eight cases, it used 151% more completion tokens and 114% more
request time while passing one fewer scenario.

Token counts are backend reports from different tokenizers. Compare them as
serving cost within a profile, not as identical prompt length across models.
The medium gpt-oss profile needs a 2,048-token completion allowance because
visible reasoning shares the completion budget. Gemma `none` retains the
smaller 800-token atomic-judge target.

## Routing decision

- Keep Gemma `none` as the inexpensive, parallel Nexus profile for bounded
  passage relations and first-pass judgments.
- Use gpt-oss `medium` as the current escalation candidate for ambiguous,
  conflicting, or high-stakes atomic judgments.
- Do not use gpt-oss `high` for atomic judgment at either measured completion
  ceiling.
- Reject any model result whose bindings, coverage, role, and verdict violate
  deterministic domain rules; do not silently rewrite it.
- Re-run the same corpus for future hardware and serving engines. Hardware may
  change latency and concurrency, but it does not change the semantic gate.

This is a provisional model route, not the final verification methodology.
The [methodology bakeoff](methodology-bakeoff.md) still decides whether the
production flow uses a fixed staged path, adaptive follow-up, a dynamic claim
graph, or a measured escalation combination.
