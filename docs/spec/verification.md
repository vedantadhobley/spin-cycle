# Verification workflow

## Method

The initial method is a bounded evidence-obligation state machine. It preserves
the useful plan, fetch, coverage, follow-up, and judgment concepts without
making their prompts or agent history the architecture.

```text
interpret claim
  -> build proposition structure
  -> create evidence requirements
  -> plan and execute requirement-targeted retrieval
  -> bind passages to propositions
  -> resolve requirement states
  -> one targeted follow-up for remaining resolvable gaps
  -> atomic judgment
  -> deterministic parent aggregate
  -> constrained explanation and publication decision
```

The controller advances from persisted artifacts. It never asks an LLM to
remember the state of the research process.

## Stage contracts

### 1. Ingest and extract occurrences

Persist the source snapshot before derived work. Extraction emits exact spans,
speaker, timing, local context, and candidate occurrence text. A candidate with
no valid source span cannot advance.

Deterministic parsing and speaker metadata run first. An LLM may propose unknown
speaker attribution or claim boundaries. It cannot alter source text.

### 2. Interpret and group

Create a context-complete interpretation while retaining the original
occurrence. Validate named entities, pronouns, speaker, event, time, quantity,
and modality against the available context. Record unresolved ambiguity rather
than guessing.

Grouping is conservative. Deterministic exact and normalized matches run first;
embeddings propose candidates; an LLM may assess equivalence. Accepted groups
remain versioned assertions with all occurrences attached.

### 3. Build proposition structure

Represent the parent claim, atomic propositions, logical edge roles, semantic
roles, temporal bounds, quantifiers, and attribution boundaries. Every child
must be traceable to the parent wording or a declared interpretation rule.

Reject decomposition that inserts a new factual premise, drops a required
qualifier, changes modality, or exceeds the configured node budget. An
unresolved structure becomes degraded or requires explicit review; it does not
silently simplify itself.

### 4. Create evidence requirements

Versioned policy creates the minimum obligations for each proposition. Examples:

- an ordinary empirical observation needs direct support or admissible
  independent support and a bounded contradiction search;
- an inaccessible private event needs direct access or independent
  corroboration, not repetitions of an interested assertion;
- an attribution needs an authoritative record of what the named source said;
- a universal claim can be refuted by one valid counterexample, while support
  requires evidence covering its declared scope;
- a future claim remains a forecast until the as-of date permits observation;
- an undefined evaluative superlative needs a definition and quantitative
  scope before ranking evidence can resolve it; and
- event identity and temporal match are requirements whenever nearby events
  could contaminate the proposition.

The model may propose additional requirements. Go validates their types and
scope. It may not remove policy-required obligations.

### 5. Retrieve and snapshot

A research plan maps each query to one or more open requirement IDs. Go executes
search and fetch concurrently under separate limits, applies SSRF and content
controls, snapshots accepted sources, extracts passages, and records every
exclusion.

The planner cannot issue arbitrary tools. Its schema contains bounded queries,
target requirements, desired source roles, entities, event identity, and date
bounds. Duplicate queries and sources are collapsed deterministically.

### 6. Bind evidence

Assess each selected passage once against each proposition for which it was
selected. Store relation, rationale, event and date applicability, source role,
and independence separately.

An LLM may propose the relation. Go rejects unknown evidence IDs, duplicate
bindings, missing passages, impossible dates, and schema violations. Rules may
resolve obvious cases such as exact authoritative attribution or a verified
counterexample; model output is not required when a deterministic rule fully
decides the relationship.

### 7. Resolve coverage and follow up

Go derives requirement states from accepted bindings and policy. If all
required obligations are terminal, advance. If concrete, resolvable gaps remain
after the first round, permit one follow-up plan containing only those
requirement IDs.

After the follow-up, unresolved requirements become `exhausted` with a reason.
They produce `unverifiable` or degraded coverage according to policy. They do
not trigger an open-ended search loop.

### 8. Judge atomic propositions

The judge receives the exact proposition, role, requirements, accepted
bindings, and achieved coverage. It does not receive entire pages or research
chat history.

Where bindings and policy determine the result, Go computes it. Where judgment
remains necessary, an LLM proposes verdict, confidence, and rationale. Go then
checks cross-field consistency. A proposal that contradicts its own bindings or
coverage is rejected or escalated, never silently published.

### 9. Aggregate and publish

Versioned Go rules aggregate child results according to structure edges. A
missing required child creates incomplete coverage. An alternative group uses
its declared satisfaction rule. A qualifier constrains the result rather than
contributing an arbitrary score. Attribution content remains separate from the
truth of the embedded proposition.

An optional LLM renders a reader-facing explanation from the frozen aggregate
and citations. The renderer cannot change the verdict, coverage, or evidence
set. Publication validation requires a terminal run, valid provenance paths,
policy-compliant coverage, and no unresolved execution failure.

## Responsibility split

| Concern | Go owns | LLM may propose |
|---|---|---|
| Identity and provenance | IDs, hashes, spans, references, immutability | Nothing |
| Claim extraction | Boundary and source-span validation | Candidate spans and speaker resolution |
| Interpretation | Preservation checks and ambiguity state | Context-complete wording and referents |
| Grouping | Non-destructive membership and thresholds | Semantic equivalence assessment |
| Structure | Allowed roles, edges, budgets, and parent coverage | Atomic propositions and logical structure |
| Requirements | Mandatory policy obligations and state transitions | Additional claim-specific obligations |
| Retrieval | Execution, safety, deduplication, snapshots, limits | Queries and desired source roles |
| Evidence | Passage identity, dates, source dimensions, validation | Relevance and relation assessment |
| Coverage | Requirement state and exhaustion | Gap explanation |
| Verdict | Deterministic cases, consistency, publication eligibility | Ambiguous atomic judgment and rationale |
| Parent result | Logical aggregation | Reader-facing explanation |

This boundary uses models for semantic interpretation and Go for authority.

## Model routing

Prompts and domain schemas remain model-neutral. A stage profile selects model,
reasoning effort, context and output limits, timeout, and escalation policy.

- Gemma `none` is the current parallel Nexus candidate for bounded extraction,
  planning, passage assessment, and first-pass judgments.
- gpt-oss `medium` is the current optional escalation profile for ambiguous,
  conflicting, or high-stakes atomic work when Joi or future hardware provides
  it.
- No stage assumes a model is always available. Unavailable escalation cannot
  turn incomplete work into an ordinary result.
- High reasoning has no accepted production stage until a stage-specific corpus
  demonstrates enough gain to pay its latency and token cost.

The routing table is configuration discovered and validated through Control.
It is not encoded in workflow topology or domain types.

## Temporal and persistence

Temporal owns durable orchestration. PostgreSQL owns artifacts and domain
state. Workflows pass stable IDs and small summaries; activities load and store
large artifacts.

Suggested workflow boundaries are:

```text
ProcessSubmission
  -> IngestSource
  -> ExtractOccurrences
  -> CreateVerificationRuns
  -> VerifyClaim children
  -> FinalizeSubmission

VerifyClaim
  -> InterpretAndStructure
  -> VerifyAtomic children
  -> AggregateAndPublish

VerifyAtomic
  -> CreateRequirements
  -> ResearchRound
  -> ResolveCoverage
  -> optional ResearchRound
  -> JudgeAtomic
```

Each activity writes under a stable idempotency key. A retry after commit reads
and returns the existing result. Long fetch, browser, and inference activities
heartbeat and obey cancellation. Workflow code never branches on unordered
maps, current wall time, or live capacity outside recorded activity results.

Control owns physical inference admission. Temporal schedules retry after 429
or 503 according to typed error and `Retry-After`. Separate application limits
protect chat, embedding, search, ordinary fetch, browser, database, and CPU
resources.

## Outcomes

- `complete`: all required stages and obligations reached valid terminal state;
- `unverifiable`: execution succeeded, but evidence policy could not resolve
  the proposition;
- `degraded`: a permitted optional capability failed or a bounded result lost
  non-core completeness;
- `failed`: a required execution stage did not complete validly;
- `cancelled`: the run stopped by an explicit cancellation; and
- `superseded`: a newer run or publication replaced this result without
  mutating it.

These states apply at atomic, parent, verification-run, and submission levels
with explicit aggregation rules. A transcript cannot become complete while a
required claim is merely skipped.

## Evaluation strategy

Evaluation follows the stage boundaries instead of treating one end-to-end
score as model quality:

- exact extraction and source-span fidelity;
- interpretation preservation and referent accuracy;
- decomposition equivalence, atomicity, and logical coverage;
- requirement completeness;
- query and passage yield per requirement;
- evidence relation accuracy;
- coverage-state accuracy;
- verdict accuracy and abstention;
- parent aggregation and explanation faithfulness;
- retry, replay, partial-failure, and idempotency behavior; and
- latency and resource use at accepted concurrency.

Reports distinguish protocol completion, core semantic correctness, policy
taxonomy, strict contract compliance, and cost. A single binary scenario score
is useful for release gating but is not a complete diagnosis.
