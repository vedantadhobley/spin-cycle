# Claim-trace model

## Shape

The trace is a directed acyclic graph scoped to one verification run. Durable
records form a path from observed source material to a publication decision:

```text
source snapshot -> source span -> claim occurrence
       |                          |
       |                          v
       |                 claim interpretation
       |                          |
       |                          v
       |              proposition structure
       |                          |
       v                          v
evidence passage ----------> binding -> requirement -> atomic judgment
                                                    |
                                                    v
                                        aggregate -> publication
```

Execution records such as transformation runs, model calls, searches, fetches,
and activity attempts attach to the artifact they produced. They are not the
domain graph itself.

## Record classes

### Observed records

Observed records describe input without asking a model what it means.

| Record | Identity and purpose |
|---|---|
| Source | Logical external item such as a video, transcript URL, submitted text, or web document. |
| Source snapshot | Immutable bytes or object reference, content hash, retrieval metadata, and parser version. |
| Transcript turn | Speaker, timing, and exact text derived from one transcript snapshot. |
| Source span | Exact offsets into a snapshot or turn. It is the smallest provenance anchor. |
| Claim occurrence | A statement occurrence anchored to one or more spans, with speaker and local context. |

A claim occurrence always preserves the wording actually observed. Correcting
a speaker, boundary, or quote creates a new extraction run and occurrence; it
does not mutate history.

### Interpretive records

Interpretive records say what the system believes an occurrence means.

| Record | Identity and purpose |
|---|---|
| Claim interpretation | Context-complete proposition derived from one or more occurrences. |
| Grouping assertion | Versioned assertion that several occurrences express an equivalent proposition. |
| Proposition node | Parent or atomic proposition inside one verification run. |
| Structure edge | Typed logical relationship between proposition nodes. |
| Interpretation issue | Ambiguity, unresolved referent, unsupported insertion, or span disagreement. |

There is no mutable `canonical_claim` row that absorbs occurrences. A grouping
assertion may be superseded. Every occurrence remains independently reachable.

Initial structure-edge roles are:

- `required`: the child must be resolved for the parent;
- `alternative`: one of a declared group can satisfy the parent;
- `qualifier`: the child constrains scope, time, quantity, or definition;
- `attribution_content`: separates whether a statement was made from whether
  its embedded proposition is true; and
- `context`: useful explanatory structure that does not determine the verdict.

The graph is acyclic. Cyclic argument or dependency structures remain raw
artifacts until a concrete product requirement justifies a different model.

### Evidential records

| Record | Identity and purpose |
|---|---|
| Evidence requirement | A proposition-specific obligation that must be satisfied, exhausted, or declared inapplicable. |
| Research attempt | One bounded effort to satisfy named requirements. |
| Query | Search expression, provider, target requirement, and result metadata. |
| Evidence passage | Exact offsets and extracted text from one source snapshot. |
| Evidence binding | Versioned assessment of one passage against one proposition. |
| Exclusion | Recorded reason a candidate source or passage was not selected. |

Retrieved evidence uses the same `Source` and `Source snapshot` records as
submitted inputs. Evidence is a role that a snapshot or passage plays in a
verification run, not a second content identity.

Evidence binding relations begin with `supports`, `refutes`,
`attribution_only`, `context`, `wrong_event`, and `irrelevant`. A binding also
records event identity, temporal applicability, source access, independence,
and assessor version. Source quality is not collapsed into one global tier.

### Decision records

| Record | Identity and purpose |
|---|---|
| Atomic judgment | Verdict proposal over one proposition, its bindings, and achieved coverage. |
| Aggregate | Deterministic application of versioned logical and coverage rules to child outcomes. |
| Explanation | Optional constrained rendering of the frozen aggregate and citations. |
| Publication decision | Whether a result is publishable, withheld, degraded, or superseded, with reasons. |

A publication points to one frozen verification run. A later run may supersede
it, but never rewrites what the earlier run saw or concluded.

## Evidence requirements

Requirements turn “coverage” from a feeling in a prompt into durable state.
Each requirement has:

- a stable ID within the verification run;
- the exact proposition and policy rule that created it;
- a requirement type and source-role constraints;
- status `open`, `satisfied`, `exhausted`, or `not_applicable`;
- bindings that justify the current status; and
- attempts, budgets, and the terminal reason when unresolved.

Initial requirement types include direct evidence, independent corroboration,
authoritative attribution, event identity, temporal match, definition,
quantitative scope, and counterexample search. Policy can introduce a narrower
type without changing the storage model.

Requirement state says whether the obligation was handled. Support or
contradiction belongs to the evidence binding and judgment; it is not a second
meaning hidden inside requirement status.

## Identity and cross-run reuse

Three identities remain separate:

1. occurrence identity: where and when words appeared;
2. interpretation identity: one versioned reading of those words; and
3. proposition identity: one node inside a verification run.

A normalized text hash or embedding is a search key, not proof of identity.
Cross-run equivalence is an explicit versioned assertion linking two
interpretations. The initial release may suggest equivalence but must not merge
runs, evidence, or verdicts automatically.

This permits evidence reuse without truth reuse. A new run may select a prior
snapshot or passage after rechecking dates and applicability. It creates new
requirements, bindings, and judgments under the new policy versions.

## Required trace queries

The PostgreSQL model must answer these without parsing model prose:

- show the exact source spans for a published claim;
- show every transformation from occurrence to proposition;
- show why two occurrences were grouped or kept separate;
- show the logical children that determined a parent verdict;
- show every evidence requirement and its terminal status;
- show included and excluded passages with reasons;
- show which binding and rule affected each atomic verdict;
- show incomplete, degraded, failed, and superseded branches; and
- reproduce the model, prompt, schema, parameters, and source snapshots for a
  run.

## Storage boundary

PostgreSQL stores durable identities, states, edges, and indexed query fields.
Large source bodies may live in an object store or durable bind-mounted content
store, but PostgreSQL owns their hashes and references.

Use ordinary relational tables plus typed edge tables. Recursive CTEs are
sufficient for the bounded run-local DAG. JSONB may preserve raw provider and
model artifacts; it must not hide identities, state transitions, or fields
needed by an invariant or query.

Every write uses a stable idempotency key. Database constraints enforce unique
artifact identity, foreign keys, allowed enums, confidence ranges, DAG scope,
and publication references to terminal runs. Application transactions enforce
multi-record transitions that cannot be expressed cleanly as constraints.
