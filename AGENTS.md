# Repository guidance

## Local only reference
@AGENTS.local.md


## Rust MSRV

- Keep the workspace `rust-version` at 1.89 (the floor set by
  `libmuffintin-symmetry`'s moyo dependency, which pins `nalgebra` 0.35).
- Do not raise it for an optional backend.
- `tenferro-einsum` 0.3.0 needs rustc 1.96. Document that in `README.md`.
  Anyone enabling `backend-tenferro` raises `rust-version` locally to 1.96;
  the default RSTSR+TBLIS path stays 1.89.

## Test scope

- Default to focused tests for the affected crate, module, or execution path.
- Do not run `cargo test --workspace` after ordinary feature work, localized
  fixes, documentation changes, or routine API edits.
- Run the full workspace test suite only for a major cross-crate refactor or
  another change whose blast radius genuinely spans most of the workspace.

## Commit messages

Follow Conventional Commits 1.0.0.

Format:

    <type>[optional scope]: <description>

    <body: explain the motivation, mechanism, and relevant validation>

    [optional footer(s)]

Rules:

- Write commit messages in English.
- type: feat | fix | refactor | perf | docs | test | build | ci | chore
- description: imperative mood, lowercase, no trailing period, ≤72 chars total
- Body is required for feat, fix, refactor, perf; optional for docs/chore.
- Scale the body to how much the commit does, not to a fixed word count:
  - Small (a typo, a rename, a one-line fix, a single option): one or
    two sentences.
  - Focused (one mechanism changed in one place): one or two short
    paragraphs.
  - Large (several coordinated parts, such as a new option, a changed
    default, a fallback path, and their tests): one bullet per part,
    each as long as that part needs. Name the identifiers, defaults,
    thresholds, and fallback conditions, and close with a `Tests:`
    bullet listing what the tests cover and any measured numbers.
  - Never pad a small change, and never compress a large one into a
    summary that hides a new default, fallback, or threshold.
- Make the body understandable without opening the diff:
  - Explain the previous behavior and why it was wrong or insufficient.
  - Describe the key change and how it addresses the problem.
  - Include relevant validation and its result, when performed.
- For bug fixes, explain the root cause and, when known, why existing
  tests missed it. Describe how a regression test distinguishes the
  old behavior from the corrected behavior.
- Include concrete identifiers, conventions, or numerical evidence
  when they clarify the mechanism. Do not narrate every changed file.
- Report only validation actually performed. Do not invent results,
  root causes, or claims that a test failed before the fix.
- Separate paragraphs with a blank line. Hard-wrap body prose and
  bullets at 72 columns using actual newline characters, not UI soft
  wrapping; indent bullet continuation lines by two spaces.
  Keep URLs, long identifiers, and trailers intact.
- These body-detail requirements apply to commit messages, not to
  the final chat response.
- Breaking changes: append `!` after type/scope and add a
  `BREAKING CHANGE:` footer describing migration.
- scope: use module/crate/package name when the change is localized,
  e.g. `feat(solver): ...`
- One logical change per commit; do not mix refactor with behavior changes.
- Do not add "Co-Authored-By" or tool attribution lines.

## Crate naming

- Name workspace directories `crates/mt-<suffix>`.
- Name Cargo packages and dependency keys `libmuffintin-<suffix>`.
- Give every library target an explicit underscore name:

  ```toml
  [lib]
  name = "muffintin_<suffix>"
  ```

- Use `muffintin_<suffix>` in Rust imports and paths. Do not use
  `libmuffintin_<suffix>` as a Rust target or import name; POSIX toolchains add
  the filesystem `lib` prefix, and a target beginning with `lib` produces the
  unwanted `liblibmuffintin_*` artifact name.
- Keep Unix artifacts single-prefixed, for example `libmuffintin_core.rlib`.
  If a system-facing aggregate library is added, name its target `muffintin`
  so Linux produces `libmuffintin.so` or `libmuffintin.a`.
- The product-basis crate is `crates/mt-prodbasis`, Cargo package and
  dependency key `libmuffintin-prodbasis`, Rust library target and import
  `muffintin_prodbasis`. Its root holds the method-neutral product-space IR;
  the mixed-product and THC producers live under `mpb::` and `thc::`.
  Coulomb assembly consumes only the root IR types; `mpb::`/`thc::` types
  must not become `libmuffintin-coulomb` public inputs (a documented
  convention, no longer compiler-enforced).

## Repository documentation mathematics

- The rules in this section apply only when writing Markdown documentation in
  this repository, including `README.md`, `CONVENTIONS.md`, and files under
  `doc/`. They do not apply to an agent's user-facing conversation output.
- In conversation, write mathematics using Codex-native delimiters: `\(...\)`
  for inline mathematics and `\[...\]` for display mathematics.

- Keep each inline expression on one source line. Use `$...$` for simple
  expressions such as `$V_q$`. Use GitHub's math-aware `` $`...`$ `` form
  for parenthesized tuples, adjacent scripts that can trigger emphasis,
  and TeX escapes of Markdown punctuation (`\,`, `\|`, `\{`, `\}`, `\%`).
  Examples: `` $`(\mathrm{rank},n_{\mathrm{aux}})`$ ``, `` $`C^{q,AB}_{kij}`$ ``,
  `` $`\|Vc\|`$ ``, and `` $`n\,V`$ ``. Without protection, GitHub can leave
  TeX visible, italicize an entire passage, or silently change a norm
  into an absolute value.
- In table cells, avoid literal pipes even inside math. Use `\lvert` and
  `\rvert` for absolute values or `\lVert` and `\rVert` for norms.
- Write display mathematics with a GitHub-compatible `math` fence:

  ````text
  ```math
  ...
  ```
  ````

- Do not use `\(...\)`, `\[...\]`, or `$$...$$` delimiters in Markdown.
- Do not use GitHub-disallowed MathJax macros such as `\operatorname`. Use
  supported upright text instead, for example `\mathrm{Re}`, `\mathrm{Im}`,
  and `\mathrm{sgn}`; add explicit `\,` spacing or parentheses where the
  operator needs separation from its operand.
- Do not wrap mathematical variables or expressions in ordinary backticks.
  Reserve ordinary backticks and code fences for identifiers, paths, commands,
  source literals, and actual code.
- Keep a blank line before and after each display-math fence so both local
  MathJax-aware Markdown previews and GitHub parse it as a separate block.
- Do not attach prose hyphens, slashes, or letters to math delimiters.
  Write `finite $q$`, `dependent on $q$`, and `spin, $k$ point, or band`
  instead of `finite-$q$`, `$q$-dependent`, and `spin/$k$/band`. Keep
  mathematical prefixes inside the expression: `$\Delta E_{xc}$`, not `Δ$E_{xc}$`.
- When changing math or its surrounding text, check the affected paragraphs
  and tables once in GitHub's preview before reporting success. For a file
  that may be sent to GitHub, use `gh api /markdown -f mode=gfm -F text=@"$file"`.
  Compare each intended expression with its `math-renderer` content, not
  just the count. Check for literal TeX, unintended emphasis, and missing
  backslashes in commands or punctuation escapes. A local MathJax preview
  alone is insufficient. If GitHub is unavailable, report that limitation.
- Do not use TeX-style `--` punctuation in prose; GitHub renders both hyphens
  literally. Use a Unicode en dash (`–`) for paired names, relationships, and
  numeric ranges. Preserve literal `--` only in code, command-line options,
  and Markdown table separators.

## Diagrams and tables

- Prefer a GitHub-rendered ` ```mermaid ` fence over prose for a branching
  control-flow pipeline or a crate dependency/data-flow DAG. Use
  `flowchart TD` for sequential procedures and `graph LR` for dependency
  DAGs.
- Prefer a plain fenced code block with Unicode box-drawing characters
  (`│ ├ └ ─ →`) over mermaid for a compact linear flow or a layout/ordering
  diagram: a small pipeline with no branching, memory or column ordering,
  or a tree-shaped file/module listing. Mermaid is heavyweight there and
  box-drawing keeps alignment exact.
- GitHub does not render `$...$` math inside mermaid node labels or inside a
  box-drawing fence. Label both with code identifiers (`ScalarProductInput`,
  `PairBlock`), not formulas; formulas stay in the formula layer as prose or
  math fences.
- Quote a mermaid node label that contains parentheses, commas, or other
  mermaid-significant characters, for example `A["fit zeta (weighted L2)"]`.
- Prefer a GitHub table over prose for an enumerable contract: inputs and
  outputs, engine or format comparisons, gate values, schema fields.
- A diagram or table must condense the prose it replaces, not sit alongside
  it unchanged. Skip a diagram where the prose it would replace is already
  tight; do not add decorative diagrams.

## Numbered documentation

- Keep the canonical derivations in `doc/` and name them
  `NN_lowercase_snake_case.md`, using a zero-padded two-digit sequence.
- Add a new document only for a distinct topic, using the next unused number.
  Extend or revise the existing numbered document when the topic already has
  one.
- Preserve the existing numbering and keep cross-document notation and
  conventions consistent; update earlier numbered documents when needed.
- Do not add unnumbered one-off files to `doc/`.
- Separate three layers instead of interleaving them: formulas (mathematical
  contracts, conventions, derivations — math fences), algorithms
  (method-neutral procedures — where mermaid flowcharts belong), and
  implementation (concrete crate/type/function bindings, gate values,
  fixture pointers — where tables and code identifiers belong).
  [18](doc/18_lapw_mpb_thc_integration.md) is the reference layout.

## Plans, tracker, and ledger

- Plans, the workstream tracker, the append-only ledger, the acceptance gate
  registry, and decisions live on the orphan `harness` branch (worktree
  `../libmuffintin-harness`), never under `doc/` or `scratch/`. `scratch/`
  is git-excluded and holds bulky external material only.
- When a task starts, closes, or changes the state of a workstream, append
  an event to the harness ledger. When a gate is run, append an evidence
  entry with the `main` revision, the exact command, and the log path; keep
  logs next to the example that produced them.
- Numerical acceptance follows Stop That Digit
  (`~/.codex/skills/stop-that-digit/SKILL.md`): fix quantity, reference,
  and bound before the first run; a pass is closed; do not sweep, tighten,
  or add checks after a pass.
