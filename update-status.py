#!/usr/bin/env python3
"""Append scoped records, look up history, and render the harness dashboards."""

import argparse
from collections import defaultdict
from datetime import date
import fcntl
import json
import pathlib
import re
import subprocess
import time

ROOT = pathlib.Path(__file__).resolve().parent
STREAMS = {"evt": "events", "evd": "evidence"}
MAX_BYTES = 32 * 1024
MAX_PLAN_LINES = 800
HISTORICAL_PLAN = "plans/v0.2-isdf-thc/plan.v1.md"
UPDATE = re.compile(r"^- (state|note): (\S+) = (.+?)\s*$")


def records(root):
    seen = set()
    for path in sorted((root / "ledgers").glob("*/*.jsonl")):
        if path.stat().st_size > MAX_BYTES:
            raise ValueError(f"{path} exceeds {MAX_BYTES} bytes")
        for line_no, line in enumerate(path.read_text(encoding="utf-8").split("\n"), 1):
            if not line:
                continue
            row = json.loads(line)
            key = f"{path.parent.name}/{row['id']}"
            if key in seen:
                raise ValueError(f"{path}:{line_no}: duplicate {key}")
            seen.add(key)
            yield path, line_no, row


def append_record(directory, writer, row):
    data = (json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode()
    if len(data) > MAX_BYTES:
        raise ValueError("record exceeds 32 KiB; link a separate report under evidence/")
    directory.mkdir(parents=True, exist_ok=True)
    stem = STREAMS[row["id"].split("-")[0]] + (".msi" if writer == "msi" else "")
    active = directory / f"{stem}.jsonl"
    if active.exists() and active.stat().st_size + len(data) > MAX_BYTES:
        part = 1
        while (archive := directory / f"{stem}.{part:04d}.jsonl").exists():
            part += 1
        active.rename(archive)
    with active.open("ab") as stream:
        stream.write(data)


def append(args, parser):
    if not re.fullmatch(r"[a-z0-9][a-z0-9.-]*", args.workstream):
        parser.error("use a workstream slug, e.g. fra-lapw")
    if any("\n" in value or "\r" in value
           for value in (args.title, args.state, args.note) if value):
        parser.error("keep title, state and note on one line; use --body for details")
    if args.msi:
        # WSL cannot resolve the Windows Git worktree's absolute gitdir.
        writer = "msi"
    else:
        branch = subprocess.check_output(
            ["git", "branch", "--show-current"], cwd=ROOT, text=True
        ).strip()
        writer = {"harness": "mac", "harness-msi": "msi"}.get(branch)
        if not writer:
            parser.error("append from harness or harness-msi")
    directory = ROOT / "ledgers" / args.workstream
    prefix = f"{args.kind}-{writer}-"
    prior = (int(r["id"][len(prefix):]) for p, _, r in records(ROOT)
             if p.parent == directory and r["id"].startswith(prefix))
    entry_id = f"{prefix}{max(prior, default=0) + 1:04d}"
    row = dict(id=entry_id, date=date.today().isoformat(),
               order=time.time_ns() // 1000, title=args.title, body=args.body)
    if args.kind == "evd":
        if not all((args.body, args.revision, args.command, args.log)):
            parser.error("evd requires --body, --revision, --command and --log")
        row.update(revision=args.revision, command=args.command, log=args.log)
    elif any((args.revision, args.command, args.log)):
        parser.error("--revision, --command and --log belong to evd")
    for field in ("state", "note"):
        if value := getattr(args, field):
            row[field] = value
    append_record(directory, writer, row)
    print(f"{args.workstream}/{entry_id}")


def show(query):
    found = False
    for path, number, row in records(ROOT):
        key = f"{path.parent.name}/{row['id']}"
        if query in (key, row["id"]):
            found = True
            print(f"## {row['date']} · {key} · {row['title']}")
            print(f"{path.relative_to(ROOT)}:{number}")
            print(row["body"].strip())
            for name in ("revision", "command", "log", "state", "note"):
                if name in row:
                    print(f"{name}: {row[name]}")
    if not found:
        raise SystemExit(f"unknown ledger entry: {query}")


def parse_plans(root):
    plans = {}
    for path in sorted((root / "plans").glob("*/plan.v*.md")):
        workstream = version = approval = None
        for line in path.read_text(encoding="utf-8").splitlines()[:25]:
            if line.startswith("- Workstream ID:"):
                workstream = line.split("`")[1]
            elif line.startswith("- Plan version:"):
                version = int(line.split(":", 1)[1])
            elif line.startswith("- Approval:"):
                approval = line.split(":", 1)[1].strip()
        if workstream is None or version is None:
            continue
        if workstream not in plans or version > plans[workstream][0]:
            plans[workstream] = (version, path.relative_to(root).as_posix(), approval or "unknown")
    return plans


BASELINE_RE = re.compile(r"^- Code baseline: (.+)$")


def main_tip(root):
    """Return the `main` baseline text: live from git when a main ref is visible,
    otherwise carried over from the existing STATUS.md (the MSI mirror sees no
    main ref and its git dir is not visible from WSL Python)."""
    for ref in ("main", "origin/main", "github/main"):
        try:
            sha = subprocess.check_output(
                ["git", "rev-parse", "--verify", "--quiet", ref], cwd=root, text=True,
                stderr=subprocess.DEVNULL).strip()
            date = subprocess.check_output(
                ["git", "log", "-1", "--format=%cs", ref], cwd=root, text=True,
                stderr=subprocess.DEVNULL).strip()
            if sha:
                return f"`main` at `{sha}` ({date})"
        except (OSError, subprocess.CalledProcessError):
            continue
    status = root / "STATUS.md"
    if status.exists():
        for line in status.read_text(encoding="utf-8").splitlines():
            match = BASELINE_RE.match(line)
            if match:
                return match.group(1)
    return "`main` tip not available in this checkout"


def render(root):
    plans = parse_plans(root)
    gates = {p.stem for p in (root / "gates").glob("*.md")}
    current = defaultdict(dict)
    recent = defaultdict(list)
    # Legacy order is the original file position; new order is UTC microseconds.
    # A writer's number range must never determine the current state.
    for path, number, row in sorted(
        records(root), key=lambda x: (x[2]["date"], x[2]["order"], x[0])
    ):
        owner = path.parent.name
        affected = {owner}
        if row["id"].count("-") == 1:
            # One historical entry may have updated several workstreams.
            for line in row["body"].splitlines():
                if match := UPDATE.match(line):
                    field, name, value = match.groups()
                    current[name][field] = value
                    affected.add(name)
        else:
            for field in ("state", "note"):
                if field in row:
                    current[owner][field] = row[field]
        for name in affected:
            recent[name].append((path, number, row))

    lines = [
        "# Workstreams",
        "",
        "Generated by `update-status.py`. Open a workstream for its latest records.",
        "See [ledger instructions](ledger.md) and [acceptance gates](gates.md).",
        "",
        f"- Code baseline: {main_tip(root)}",
        "",
        "| Workstream | State | Plan | Gates |",
        "|---|---|---|---|",
    ]
    for name in sorted(set(recent) | set(plans) | gates):
        state = current[name].get("state", "No state recorded")
        directory = root / "ledgers" / name
        page = directory / "ledger.md"
        detail = [
            f"# {name}", "",
            "Generated by `update-status.py` · [All workstreams](../../STATUS.md)",
            "", f"**State:** {state}",
        ]
        if note := current[name].get("note"):
            detail.extend(["", note])
        plan = gate = "—"
        if name in plans:
            version, path, approval = plans[name]
            plan = f"[v{version}]({path})"
            detail.extend(["", f"[Plan v{version}](../../{path}) · {approval}"])
        if name in gates:
            gate = f"[Gates](gates/{name}.md)"
            detail.extend(["", f"[Acceptance gates](../../gates/{name}.md)"])
        cell = state.replace("|", r"\|").replace("\n", " ")
        lines.append(f"| [{name}]({page.relative_to(root)}) | {cell} | {plan} | {gate} |")
        for kind, label in STREAMS.items():
            rows = [(p, n, r) for p, n, r in recent[name] if r["id"].startswith(kind + "-")]
            if not rows:
                continue
            detail.extend(["", f"## Recent {label}", ""])
            for path, number, row in reversed(rows[-6:]):
                local = path.parent == directory
                link = path.name if local else f"../{path.parent.name}/{path.name}"
                key = row["id"] if local else f"{path.parent.name}/{row['id']}"
                title = row["title"].split(" · actor:")[0].replace("\n", " ")
                detail.append(f"- {row['date']} · [{key}]({link}#L{number}) · {title}")
        detail.extend(["", "[All local records](./) · [Look up an ID](../../ledger.md)"])
        yield page, "\n".join(detail) + "\n"
    yield root / "STATUS.md", "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="check the views without writing")
    commands = parser.add_subparsers(dest="action")
    lookup = commands.add_parser("show", help="print a record by ID or workstream/ID")
    lookup.add_argument("id")
    add = commands.add_parser("append", help="record an event or gate run and refresh views")
    add.add_argument("workstream")
    add.add_argument("kind", choices=STREAMS)
    add.add_argument("title")
    add.add_argument("--msi", action="store_true", help="use the MSI writer from WSL")
    add.add_argument("--body", default="")
    for name in ("state", "note", "revision", "command", "log"):
        add.add_argument("--" + name)
    args = parser.parse_args()
    if args.check and args.action:
        parser.error("--check cannot be combined with a command")
    # Mac and WSL writers use separate streams. Serialize local sessions
    # through the existing script inode, without a tracked lock file.
    with pathlib.Path(__file__).open() as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if args.action == "show":
            return show(args.id)
        for path in (ROOT / "plans").rglob("*.md"):
            if path.relative_to(ROOT).as_posix() != HISTORICAL_PLAN:
                if len(path.read_text(encoding="utf-8").splitlines()) > MAX_PLAN_LINES:
                    parser.error(f"{path} exceeds 800 lines; split the plan into subtasks")
        if args.action == "append":
            append(args, parser)
        for target, text in render(ROOT):
            if target.exists() and target.read_text(encoding="utf-8") == text:
                continue
            if args.check:
                raise SystemExit(f"{target.relative_to(ROOT)} is stale; run update-status.py")
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(text, encoding="utf-8")


if __name__ == "__main__":
    main()
