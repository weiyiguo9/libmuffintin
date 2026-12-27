# Shared libmuffintin / pymuffintin harness

Start at [STATUS](STATUS.md). Open the workstream to see the last state,
note, plan, acceptance gates, and recent events and runs. Inspect the live
source before acting: the dashboard is navigation, not proof of code state.

This orphan `harness` branch belongs to both repositories. Do not start a
second harness for pymuffintin. The displayed code baseline is libmuffintin
`main` only. Name the repository and revision in each record; for a paired
run, give both revisions. A user observation without run provenance belongs
in an event, not a passed gate.

## Where to look

| Question | Source |
|---|---|
| What does the implementation do? | Live `main`, tests, and fresh output in the relevant repository |
| What work was authorized? | The accepted `plans/<workstream>/plan.vN.md` and its linked subtasks |
| What happened, and what is next? | [Workstream pages](ledgers/) and the [append-only records](ledger.md) behind them |
| What was fixed before the run? | [Gate index](gates.md) → `gates/<workstream>.md` |
| Why was a choice made? | [Decisions](decisions/), including the [record layout](decisions/ADR-0009-workstream-ledgers.md) |

## Record a change

Use the workstream slug from STATUS. For a new workstream, the first
append creates its directory. Write an event at task start, close, or a
change in state. Supply only fields that changed: `--state` and `--note`
persist independently. Keep both short and put the explanation in `--body`.

```sh
python3 update-status.py append "$workstream" evt "$title" \
  --state "$state" --note "$next_step" --body "$context"
```

For each gate run, record the gate ID, quantity and unit, class, reference,
fixed bound, measured difference, verdict, and scope in the body. Include
the exact source revision, command, and original log path:

```sh
python3 update-status.py append "$workstream" evd "$title" \
  --body "$stamp" --revision "$revision" --command "$command" --log "$log"
```

Use the printed `workstream/ID` in references. Correct an error by appending
a record that names it. [Look up earlier entries](ledger.md) with `show`.
The append command refreshes the views. After a plan or gate change or a
merge, run `python3 update-status.py`; `python3 update-status.py --check`
reports stale pages without writing them. Commit the generated views with
their inputs. Never edit the generated Markdown or JSONL by hand.

## Plans and evidence

- Keep scope, approval, dependencies and links in the parent plan. Split
  complex work by subtask, not by line number. Each plan and subtask may
  have at most 800 lines. The accepted [v0.2 plan](plans/v0.2-isdf-thc/plan.v1.md)
  is the only historical exception.
- Edit drafts and proposals in place. Once accepted, freeze the plan and
  all linked subtasks. A change of direction needs the next `plan.vN.md`
  and new files for any changed subtasks; do not overwrite old targets.
- Follow [Stop That Digit](gates.md) for numerical acceptance. Fix bounds
  before the first run. A different bound needs a new gate ID and event.
  A pass is closed; a failure gets only the agreed diagnostics, then handoff.
- Keep source, tests, fixtures, numbered derivations and example logs on
  `main`. Link long reports or studies with no source-owned home under
  [evidence/](evidence/). Do not copy fixtures or logs into the ledger.
  Keep bulky external material in git-excluded `scratch/` on `main` and cite
  it by URL or arXiv identifier.

## Branches and writers

Never merge or rebase `main` and `harness` onto each other. From the
libmuffintin code checkout, use `git worktree add ../libmuffintin-harness harness`.
Use Conventional Commits with scope `harness` and the repo-local Git identity.

The Mac writes `harness`. MSI writes only `harness-msi` and merges
`github/harness` before appending. The writers have separate streams and
counters. Regenerate the shared Markdown views after merging; a union
merge is not a valid rendering.

On MSI, run Windows Git from Cygwin. Pass `--msi` to append from WSL,
where Windows Git's worktree metadata is not visible:

```sh
cd /cygdrive/d/projects/libmuffintin-harness
export HOME=/cygdrive/c/Users/xylxp
git fetch github harness && git merge --no-edit github/harness
wsl -d Ubuntu-26.04 -- bash -lc 'cd /mnt/d/projects/libmuffintin-harness && python3 update-status.py append "$0" evt "$1" --msi --body "$2"' "$workstream" "$title" "$context"
git add ledgers STATUS.md
git commit
git push github harness-msi
```

On the Mac, integrate the MSI branch into `harness` and regenerate both
levels of views before committing the merge:

```sh
git fetch origin harness-msi
git merge --no-ff --no-commit origin/harness-msi
python3 update-status.py
git add ledgers STATUS.md
git commit
```
