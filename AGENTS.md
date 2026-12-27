# Harness branch guidance

- This is the orphan `harness` branch of libmuffintin, shared by libmuffintin
  and pymuffintin: tracker, ledger, plans, gates, decisions, evidence. Do not
  create a separate pymuffintin harness. Code lives in each repository's
  `main` worktree. Never merge or rebase code and harness branches.
- Name the affected repository and revision in records; paired runs need both
  revisions. The generated status baseline refers only to libmuffintin.
  Keep user-reported observations distinct from provenance-backed gate runs.
- Start at `STATUS.md`, open `ledgers/<workstream>/ledger.md` and the active
  plan, then inspect the live `main` worktree. Records are not code state.
- Use `python3 update-status.py append <workstream> evt "title"` at task
  start, close, and state changes; use `evd` for each gate run. See README
  for the evidence fields and `--state` / `--note`. Cite the printed scoped ID.
  Supersede errors with a new record naming the old one; never rewrite
  JSONL history or assign IDs manually. Root `ledger.md` is a lookup guide.
- Append refreshes `STATUS.md` and the workstream pages. After a plan or
  gate change or merge, run `python3 update-status.py`. Commit the streams
  and generated views together. Never edit views by hand. Use `--check` to
  detect stale views without writing.
- An accepted plan is immutable; write `plan.v(N+1).md` for a change of
  direction. This includes linked subtasks. Edit drafts and proposals in
  place. Split complex work into linked subtasks. Limit each plan and each
  subtask to 800 lines; only the accepted `v0.2-isdf-thc/plan.v1.md` is exempt.
- Numerical acceptance follows Stop That Digit
  (`~/.codex/skills/stop-that-digit/SKILL.md`): fix quantity, reference,
  bound, and budget in `gates/<workstream>.md` before the first run; link it
  from `gates.md`. A pass is closed; a fail gets its listed diagnostics and
  then a handoff. Do not sweep, tighten, or explain accepted digits.
- Link long reports under `evidence/`. Point to logs and fixtures on `main`;
  do not duplicate them. The append command rotates streams at 32 KiB.
- Commits: Conventional Commits 1.0.0, scope `harness`, no attribution
  trailers, repo-local Git identity. Scale the body to how much the commit
  records, not to a fixed word count: one or two sentences for a single
  ledger entry or status refresh; one bullet per item when a commit
  records several events, evidence entries, or plan changes, naming the
  ledger IDs, workstreams, and revisions involved. Never pad a small
  record or compress a large one into a summary that hides a state
  change. Hard-wrap the body at 72 columns.
- On MSI (`D:/projects/libmuffintin-harness`): commit only on `harness-msi`,
  merge `github/harness` before writing, and use `append ... --msi` through
  WSL Python. Push `harness-msi` to the `github` remote. Never commit to or
  push `harness`; the Mac merges.
- Markdown mathematics and en-dash conventions of `main`'s `AGENTS.md` apply
  to every file here.
