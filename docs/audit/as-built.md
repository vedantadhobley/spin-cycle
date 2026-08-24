# As-built Python system

This document describes the audited Python branch and live deployment. It is a
reference for behavioral parity, not a recommendation to preserve every
mechanism.

## Product flow

Spin Cycle accepts either a transcript source or a manual claim.

```text
transcript source
  -> fetch and parse turns
  -> infer unknown speakers
  -> enrich and sentence/chunk turns
  -> decontextualize candidate claims per chunk
  -> embed and group candidates
  -> synthesize and classify claims
  -> deduplicate claims by embedding
  -> verify claims sequentially

manual claim
  -> database queue
  -> verify one claim

claim verification
  -> normalize
  -> decompose into atomic facts
  -> identify interested parties
  -> search, prefetch, and run research agent per fact
  -> judge each fact
  -> synthesize a parent verdict
  -> store result and advance queue
```

The product model is sound: preserve exact transcript evidence, distinguish a
parent claim from verifiable atomic facts, collect source-backed passages, and
publish a reasoned result. The implementation permits silent loss and weak
provenance at several boundaries.

## Temporal topology

Seven workflows and 30 registered activities share one task queue. The worker's
ready log reports 26 activities, so even its runtime inventory has drifted:

| Workflow | Responsibility | Main risk |
|---|---|---|
| `FetchTranscriptWorkflow` | Fetch, parse, store, and enrich transcript turns. | Provider work and persistence share one retry domain. |
| `ExtractClaimsWorkflow` | Chunk turns and perform LLM extraction. | Large payloads and extraction model dependence. |
| `ClassifyAndDedupWorkflow` | Classify and embedding-deduplicate candidates. | Retry and model capacity share one limiter. |
| `SynthesizeClaimsWorkflow` | Merge multi-member candidate groups. | Stochastic output changes durable identity. |
| `VerifyClaimsWorkflow` | Run claim children in sequence. | Serial bottleneck; failures are caught and skipped. |
| `VerifyClaimWorkflow` | Normalize, decompose, research, judge, synthesize, store. | Partial failures become ordinary results. |
| `TranscriptPipelineWorkflow` | Orchestrate the transcript stages. | Marks complete after child failures. |

The worker's `MAX_CONCURRENT=2` controls global activity concurrency and LLM
semaphores. Raising it to eight would also raise database, Playwright, search,
and embedding pressure. It is not an inference-only control.

Long research, browser, and LLM activities do not heartbeat. Cancellation and
lost-worker recovery therefore wait for coarse timeouts. Workflows pass large
objects rather than persistent IDs, increasing history size and coupling replay
to evolving schemas.

## Transcript ingestion

Supported inputs include C-SPAN, Rev, Singju Post, and raw text. The API first
creates a transcript skeleton, then Temporal populates it. Unknown-speaker
attribution is an LLM call. Transcript turns are stored before extraction.

Problems to preserve as test cases:

- URL validators are inconsistent; some accept a hostname containing a provider
  substring instead of an exact host or subdomain.
- Input size and batch limits are not enforced at the API boundary.
- `stop_after` diagnostic paths can leave a stored transcript in `extracting`.
- production's unique URL constraint conflicts with documented resubmission.
- startup and activity retries can duplicate or orphan transcript-linked claims.

## Extraction

The current WIP intends this pipeline:

1. sentence/chunk transcript turns;
2. decontextualize claims with nearby context;
3. embed candidates and form semantic groups;
4. synthesize each group in batches;
5. classify outputs;
6. merge multi-member duplicate groups; and
7. write `Claim` records linked to transcript occurrences.

This is not a coherent executable baseline because the WIP removed normalization
prompt exports still required by verification. Earlier docs describe different
grouping and context injection. Both forms must become cases in the behavior
ledger rather than assumptions in Go code.

Exact quote preservation is a hard invariant. The decontextualized claim is a
derived artifact and must retain its source span, speaker, timestamp, context,
model profile, and transformation version. The Iran-war run demonstrates why:
a historical reference to Obama was rewritten as Trump, and the verifier then
correctly evaluated the wrong proposition.

## Verification and research

Normalization and decomposition produce a normalized parent claim, structure,
atomic facts, and interested parties. Named-entity and Wikidata enrichment add
parties. Research then combines seed search, source ratings, prefetching, and a
LangGraph ReAct agent with web tools. A judge assigns an atomic verdict. A final
LLM combines multiple atomic judgments.

The research graph can run about 47 steps and roughly 15 tool calls for one
fact, with a 420-second activity timeout. It starts with prefetched pages, then
adds search and fetch messages. This is hard to budget, reproduce, or schedule
fairly across claims.

The deterministic synthesis fallback averages confidence-weighted verdict
scores. It does not reliably encode claim structure or thesis roles, can fail
when scoreable confidence totals zero, and can turn missing facts into a
misleading aggregate. A deterministic aggregator is still desirable, but its
rules must operate on explicit semantic roles and coverage states.

## Retrieval and source policy

Search can use Serper/Google, DuckDuckGo fallback, Brave, Wikipedia, and domain-
specific tools. A SearXNG module exists but has no static caller and no Compose
service. Page fetching uses HTTP and optional Playwright.

The pipeline assigns source tiers from MBFC, domain lists, interested-party
rules, and government heuristics. Some sources are globally discarded before
the judge sees them. This conflates four questions:

- Did the source make the asserted statement?
- Does the source provide primary evidence?
- Is the source independent of the subject?
- How reliable is the source for this claim type?

The rewrite must store those dimensions separately. A government or interested
source may be authoritative evidence for what that organization said while
remaining weak independent evidence that its claim is true.

## Persistence model

The application database contains transcripts and turns, extracted claims,
atomic subclaims, evidence, interested parties, and one verdict per claim. It
stores useful outputs but not enough information to reproduce a run.

Missing durable identity includes:

- idempotency keys for requests and activity effects;
- verification and retrieval run IDs;
- model ID, endpoint profile, prompt version, schema version, and parameters;
- source content hash or immutable snapshot identity;
- normalized evidence passage offsets;
- explicit stage failure, degraded, and coverage states; and
- durable links between a transformed claim and every source occurrence.

Most business invariants are application conventions rather than constraints.
Confidence bounds, state transitions, and write-once run identity are not
enforced by PostgreSQL.

## API and startup behavior

The API exposes transcript submission/status and claim queue/status surfaces.
No explicit authentication boundary, rate contract, or payload cap was found.
This may be acceptable on a trusted tailnet only if documented and enforced at
ingress; it is unsafe as an implicit assumption.

Application startup currently performs:

- schema creation and raw schema alterations;
- MBFC data bootstrap;
- Temporal connection and search-attribute registration;
- queue recovery; and
- API serving.

The dev API demonstrates the failure mode. PostgreSQL was still starting when
the server child ran its lifespan. That child exited, while the reloader parent
kept the container alive. Compose reported the container as up, but Caddy
returned 502. The constant `{"status":"ok"}` endpoint cannot help because no
serving child remained and, when reachable, it does not check dependencies.

Migrations, one-time bootstrap, and repair must be explicit commands. The API
needs liveness and readiness endpoints with different contracts and bounded
dependency retry on startup.

## Live deployment on the audit date

Development and production each run seven containers: API, worker, application
PostgreSQL, Temporal, Temporal PostgreSQL, Temporal UI, and Adminer. All 14 had
been up for about four weeks. Production health responded; development API
routing returned 502.

The deployment has these systemic issues:

- application and database containers have no declared memory, swap, or CPU
  limits;
- application processes run as root;
- PostgreSQL internal memory is not explicitly capped;
- application, Temporal, UI, and Adminer images use mutable tags;
- database passwords are hardcoded in Compose;
- state uses project-local named volumes rather than the workspace durable-data
  convention;
- production Adminer is routed through Caddy;
- the Python image installs mutable dependencies and build-time model/browser
  downloads; and
- Chromium is launched `--no-sandbox` from a root container.

The Go deployment should use pinned multi-stage images, non-root processes,
read-only filesystems where feasible, explicit memory caps and database settings,
service `.env` secrets, durable bind mounts, and no default production Adminer.

## Current data observations

Read-only aggregate checks found no currently stranded claim status rows and no
orphan source-URL claims in production. Production also had no duplicate
interested-party groups, verified claims without a verdict, or verdicts attached
to non-verified claims in the sampled aggregate checks.

These observations show that the live dataset is usable as migration evidence.
They do not make the write paths retry-safe; the hazardous commit boundaries
remain present in code.
