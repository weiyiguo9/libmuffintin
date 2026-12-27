# Ledger

[STATUS](STATUS.md) links to the current page for each workstream.
Each page shows the latest state, note, and six most recent entries of
each kind. Open a linked line for the stored record, or use `show` to
read its full text, command, and log path in the terminal:

```sh
python3 update-status.py show fra-lapw/evt-0161
python3 update-status.py show evt-0161
```

The first command selects one record. The second prints **all** matches:
four historical IDs (`evt-0011`, `evt-0051`, `evt-0059`, `evt-0161`) were
each used twice. Cite the workstream as well as the ID. See the
[append instructions](README.md#record-a-change) to write a new entry.

## Storage

| Under `ledgers/<workstream>/` | Contents |
|---|---|
| `ledger.md` | Generated current view, never hand-edited |
| `events.jsonl` and `events.msi.jsonl` | Task events, decisions, state changes |
| `evidence.jsonl` and `evidence.msi.jsonl` | Gate runs and their provenance |
| `*.0001.jsonl`, `*.0002.jsonl`, … | Sealed parts of the corresponding stream |

Each UTF-8 line is one record. The writer seals the active file before an
append would take it over 32 KiB. IDs stay stable across rotations; file
and line numbers do not. New IDs count separately per workstream, kind
and writer, for example `harness/evt-mac-0001`. A correction is another
record naming the earlier one. Link large reports rather than inlining them.

## Historical records

The single-file ledger through `a710ce1` remains available with
`git show a710ce1:ledger.md`. Its original IDs, titles, dates, bodies and
file positions are retained. The migration start event `evt-0174` was
the last entry written in the old format. A record affecting several
workstreams is stored once and contributes to each affected page.

Views apply records by date and then `order`: original position for legacy
records, UTC microseconds for new ones. The latest state and note are
selected independently. Neither ID counters nor shard names imply time.
