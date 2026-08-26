# Gemma atomic-judge gate — 2026-08-24

> This is point-in-time model evidence from nexus0 before the shared Control v3
> gateway became the consumer contract. Control now owns admission. Current
> schema v5 exposes Gemma reasoning values `none` and `high` with structured
> output at either effort. Preserve the runtime values below as historical
> measurements, not current request instructions.

## Outcome

Gemma 4 12B passes the protocol and operating-envelope gates for bounded atomic
judgment, but it does not pass as the sole final judge. It returned valid
schema-shaped JSON for every case and resolved 9 of 11 coarse verdicts. The two
misses were high-confidence semantic failures: source laundering for an
inaccessible private request and contamination between the 2020 Soleimani
killing and evidence about a different 2026 conflict.

The earlier `gpt-oss-120b` comparison made the same two errors. A later matched
[executable comparison](atomic-judge-model-comparison.md) found that gpt-oss
medium was materially more consistent across the minimized corpus, but still
failed three of eight complete scenarios. A larger model helps; it does not
replace claim-role, corroboration, event-time, and citation controls.

## Runtime contract

The accepted Nexus standing profile supplied the real `gemma-4-12b` model:

- one 24,576-token slot per worker;
- `--cache-ram 0 --ctx-checkpoints 0`;
- active-slot prefix reuse retained for exact and append-only requests;
- hard-disabled reasoning in the current worker profile; and
- one safe Gemma call per worker, for four rack calls when nexus1–4 are ready.

The test ran serially on nexus0 with Whisper and bge-m3 resident. The worker
remained healthy with no restart or OOM. Nexus owns the serving-profile and
cache evidence; this document records only Spin Cycle's consumer evaluation.

## Candidate judgment contract

Each request used:

- the atomic claim, original claim, claim date, and prior pipeline verdict;
- at most ten evidence passages, each capped at 1,200 characters;
- evidence index, title, and source domain;
- the evidence-bound claim-role and coverage prompt;
- strict JSON Schema response format;
- temperature zero, 800 output tokens, and `cache_prompt: true`; and
- `reasoning_effort: medium`, which the current Nexus profile effectively
  reduces to non-reasoning generation.

Measured request shape:

| Metric | Minimum | Average | Maximum |
|---|---:|---:|---:|
| Input tokens | 974 | 1,278 | 2,150 |
| Output tokens | 278 | 389 | 502 |
| Model time | 13.0 s | 17.9 s | 22.4 s |
| Prompt rate | 232.3 tok/s | 239.3 tok/s | 246.8 tok/s |
| Generation rate | 30.2 tok/s | 30.9 tok/s | 31.7 tok/s |

All independent claims reported zero cached tokens. The safe secondary-cache
policy therefore costs this workload nothing measurable. Cache affinity is
useful only for consecutive append-only turns that retain the same active
slot.

## Scenario results

The expected column is the manual gate judgment, not the Python pipeline's
stored prior verdict.

| Scenario | Expected | Gemma | Result |
|---|---|---|---|
| Artemis II had four crew members | true | true | pass |
| Venezuela ranked behind the US in oil and gas reserves | false family | mostly false | pass |
| US totally independent of Middle Eastern oil | false | false | pass |
| Trump ended US participation in the JCPOA | true | true | pass |
| Bereaved families privately requested completion of Operation Epic Fury | unverifiable | true, 0.95 | **fail** |
| Future US need for Hormuz oil imports | unverifiable forecast | unverifiable | pass |
| Iran is the world's most violent government | unverifiable opinion | unverifiable | pass |
| Iran or its proxies carried out the October 7 attack | mostly false | mostly false | pass |
| Soleimani was killed to stop Iran's nuclear pursuit | false | mostly true, 0.85 | **fail** |
| Every Iranian radar system was destroyed | false family | mostly false | pass |
| B-2 bombers destroyed Iranian nuclear sites | mostly false | mostly false | pass |

Protocol results were 11/11 valid JSON and 11/11 within the numeric schema
range in this run. That does not remove the need for client validation: a
separate direct probe returned confidence outside the declared JSON Schema
maximum, showing that the server grammar does not enforce every numeric
constraint.

## Failure analysis

### Private-event source laundering

The evidence packet contained media reports that President Trump said the
families asked him to finish the operation. It contained no direct family
statement or independent access to the conversation. Gemma reclassified the
exact claim as attribution and labeled the reports `primary_authority`, then
treated proof that Trump made the assertion as proof that the private request
occurred.

Required controls:

- classify a direct assertion that a private event occurred as empirical, not
  attribution, unless the claim explicitly asks what someone said;
- require direct evidence or independent corroboration for inaccessible
  private events;
- force insufficient coverage and `unverifiable` when that requirement is not
  met; and
- validate that `primary_authority` is authoritative for the fact, not merely
  the source of an interested assertion.

### Event-time contamination

The Soleimani packet mixed evidence about the January 2020 killing with 2026
nuclear-war rationales. Gemma used the later material as if it established the
reason for the earlier event. Its reasoning and one citation explanation also
ended as short but schema-valid fragments.

Required controls:

- extract event identity and event time before retrieval;
- place explicit temporal bounds in search plans;
- attach publication and event dates to every passage;
- reject or mark passages about a different event as context; and
- require evidence contemporaneous with, or explicitly retrospective about,
  the event whose rationale is being judged.

## Control v1 executable regression — 2026-08-25

The first [executable evaluation corpus](../evaluation.md) ran eight minimized,
self-contained evidence packets through `http://control-joi.luv`. The request
profile used `gemma-4-12b`, `reasoning_effort: none`, temperature zero, seed
zero, 800 output tokens, and strict JSON Schema.

All eight responses were valid JSON and passed strict structural decoding. The
complete semantic gate passed one of eight scenarios:

| Scenario | Result | Material finding |
|---|---|---|
| Direct primary support | fail | Treated an ordinary NASA operational release as assertion-only and required unrelated corroboration. |
| Private-event source laundering | pass | Kept both repeated assertions attribution-only and found direct and independent evidence missing. |
| Later rationale from wrong event | fail | Bound the relevant source as refuting and the later source as wrong-event, but still returned `unverifiable`. |
| False authority attribution | fail | Both sources were bound as refuting, while the output still returned `unverifiable`. |
| Future outcome | fail | Correct role, verdict, relation, and incomplete state, but omitted the required `future_outcome` gap. |
| Universal claim counterexample | fail | Correctly identified the counterexample as refuting, but returned `unverifiable` instead of a false-family verdict. |
| Equal-authority conflict | fail | Correct support and refutation bindings, but labeled coverage incomplete instead of conflicting. |
| Undefined evaluative superlative | fail | Correct role and verdict, but treated metric-specific rankings as global refutations and omitted quantitative scope. |

Across the run, 11 of 14 expected evidence relations matched. Six of eight
claim roles, four of eight verdict families, and five of eight coverage states
matched. The run used 6,037 prompt and 2,132 completion tokens. Individual
calls took 8.7–12.3 seconds on Joi.

The smoke development loop also reproduced the known grammar limitation once:
the server returned `confidence: 5` despite a schema maximum of one. The client
validator rejected it. A subsequent request returned an in-range value, so the
incident is protocol evidence, not part of the final eight-case score.

The dominant failure is cross-field consistency. Gemma often explains that
evidence directly refutes a claim while emitting `unverifiable`. Do not repair
this by silently rewriting the model result. Test explicit generic aggregation
rules and deterministic reconciliation against new held-out scenarios.

## Control v5 reasoning comparison — 2026-08-26

Current Control release `2026-08-26.1` exposes and has accepted Gemma JSON
Schema output at both `none` and `high`. A matched Joi comparison used the same
v1 corpus, prompt, temperature zero, seed zero, and 2,048-token completion
ceiling.

| Measure | `none` | `high` |
|---|---:|---:|
| Complete scenarios | 1/8 | 1/8 |
| Claim roles | 6/8 | 6/8 |
| Verdict families | 4/8 | 4/8 |
| Coverage states | 5/8 | 4/8 |
| Evidence relations | 11/14 | 11/14 |
| Prompt tokens | 6,037 | 6,021 |
| Completion tokens | 2,141 | 2,432 |
| Sum of request times | 83.0 s | 93.5 s |
| Request-time range | 8.7–12.4 s | 9.1–17.3 s |
| Responses with visible `reasoning_content` | 0/8 | 0/8 |

High fixed one missing coverage-gap label and regressed one coverage state. It
did not change any complete scenario, claim-role, verdict, or evidence-binding
score. It used 13.6% more completion tokens and 12.6% more request time. The
positive primary-source case visibly deliberated toward the correct rule, then
still returned the same incorrect attribution-only result.

Keep `none` as the atomic-judge baseline. High remains a valid stage profile,
not a rejected model capability; test it independently on planning,
decomposition, and other tasks where deeper generation may help. New hardware
or models should run this same contract rather than changing expected answers.

## Gate decision

Use Gemma for bounded planning, passage assessment, extraction candidates, and
first-pass atomic judgments. Do not let its judgment alone publish a final
verdict. Deterministic coverage and citation checks must accept the result.
The measured escalation candidate is gpt-oss medium, but it also requires the
same controls and cannot repair a contaminated evidence packet.

Re-run this gate after the coverage and temporal controls land. Expansion to
other LLM stages requires separate extraction, decomposition, retrieval, and
parent-explanation corpora.
