# ADR-0009: Bound the shared harness by workstream

- Status: accepted
- Date: 2026-12-28
- Supersedes the record layout in [ADR-0001](ADR-0001-separate-code-and-harness-history.md).

## Context

Finding the next step for one calculation required reading across two
repositories' history. The shared ledger exceeded 5,800 lines. Four old
event IDs each refer to two different records, so an ID alone cannot
always identify the intended entry.

## Decision

Keep one harness. Generate [STATUS](../STATUS.md) and a short current
page per workstream from plans, gates and append-only event and evidence
streams. Split streams by writer and rotate before an append exceeds
32 KiB. Cite a record by workstream and ID, not by a mutable filename.
Preserve legacy IDs and source order, including multi-workstream updates.

Keep [gate definitions](../gates.md) with their workstream. Split complex
plans into linked subtasks, with an 800-line limit on each file. Preserve
the accepted v0.2 ISDF/THC plan unchanged as the single historical exception.

## Consequences

Writers append independently and regenerate the views after merges. Root
`ledger.md` and `gates.md` remain entry points for existing references.
The branch boundary, numerical acceptance rules, provenance requirements
and ownership of logs in ADR-0001 do not change.
