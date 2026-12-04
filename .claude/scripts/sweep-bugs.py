#!/usr/bin/env python3
"""sweep-bugs.py — move finished bugs out of docs/BUG-REPORT.md into its archive.

WHY THIS EXISTS
---------------
A bug ledger is a list Cenay works from, so it should shrink as bugs are fixed.
Until 2026-12-03 the shared bug guide said the opposite ("When a bug is fixed, do
not delete the entry ... The ledger is a history, not a to-do list"), so every
ledger only grew: fran-dash's held 59 entries, 30 of them already finished, with
the open ones scattered between them.

Cenay ruled the replacement on 2026-12-03 (fran-dash Session Desk Q14; recorded in
the toolkit's docs/DECISIONS.md):

  (a) an entry leaves when BOTH are true: it is marked Fixed, AND its GitHub
      issue is closed;
  (b) it goes to docs/history/BUG-REPORT-archive.md, newest first, word for word;
  (c) in every repo with a bug ledger (the rule lives in the shared guide);
  (d) a script in the same style as sweep-archive.py does the moving, with a
      dry run.

This is that script. History is not lost: the archive keeps every entry
verbatim, and the GitHub issue stays the record of the discussion.

WHAT COUNTS AS "MARKED FIXED"
-----------------------------
The entry's `> **Status:**` line, read from its start, after an optional ✅ and
bold markers, begins with `Fixed` or `Closed` (any case). Every other status
stays: Open, Suspected, Won't fix, Parked ... Each eligible entry is printed with
the first words of its status, so a reader can see what was matched.

"Closed" is matched because the ledgers write a finished bug both ways ("✅
Closed 2026-10-10 — fixed by 2ea3cf9"). It also matches entries closed WITHOUT a
fix ("Closed — not a bug", "not reproducing", the two /file-bug dry runs). Those
leave too: Cenay, 2026-12-03, "archive any that are complete" (fran-dash
Session Desk Q15 (a); the session read a closed-without-fix bug as complete).

An entry marked done that names NO GitHub issue stays by default, because the
rule cannot be checked for it. `--include-no-issue` moves those too, on their
status alone. Added 2026-12-03 when Cenay ruled, for fran-dash's ten pre-GitHub
entries: "move the 10 no-issue entries to the archive too" (Q15 (b)). It is a
per-run choice, never the default: an entry that simply forgot its issue link
would otherwise leave unchecked.

WHAT COUNTS AS "ITS ISSUE IS CLOSED"
------------------------------------
The entry's `> **GitHub issue:**` line names the issue, as a link
(`[#71](https://github.com/OWNER/REPO/issues/71)`, whose URL gives the repo) or a
bare `#3` (the repo is the ledger's own, from `gh repo view`). The state comes
from `gh`, one `gh issue list --state closed` call per repo. An entry with no
GitHub issue line can never satisfy the rule, so it stays; the report lists it.

MODES
-----
  sweep   [--dry-run]  move every entry that passes both tests. Relocation only:
                       every non-blank line of both files must survive, or
                       nothing is written. Then relinks the LIVE ledger with
                       link-doc-refs.py, so definitions only the moved entries
                       cited do not stay behind dead.
  check                the archive runs strictly newest-first, holds no ID twice,
                       and shares no ID with the live ledger. Exit 1 on failure.

USAGE
    sweep-bugs.py sweep [--ledger docs/BUG-REPORT.md] [--archive ...] [--dry-run]
    sweep-bugs.py sweep --closed-issues closed.json     # offline: no gh call
    sweep-bugs.py check [--ledger ...] [--archive ...]

  --closed-issues takes a JSON object of repo -> list of closed issue numbers,
  e.g. {"Cenay/trfa-fran-dash": [64, 69]}. Tests use it; it also lets a run be
  repeated exactly.

WHAT IT DOES NOT DO (a checker must name what it did not check)
----------------------------------------------------------------
  - It does not judge whether a "Fixed" status is TRUE. It trusts the ledger
    and GitHub; both have been wrong (fran-dash #69 sat open two months after
    its entry said Closed). The sweep moves what both say is done, no more.
  - It does not stamp either file. Stamp the live ledger with stamp-doc.py.
  - It does not relink the archive: whether a history file carries links is
    still open (see sweep-archive.py, relink_live).
  - It never rewrites an entry's text. Separators (`---`) between entries are
    re-laid in the archive; nothing else changes.

Exit codes: 0 clean · 1 check failed · 2 usage or file error · 3 gh failed or the
link step refused.
"""

import argparse
import collections
import json
import pathlib
import re
import subprocess
import sys

LEDGER = "docs/BUG-REPORT.md"
ARCHIVE = "docs/history/BUG-REPORT-archive.md"

ENTRY_RE = re.compile(r"^(#{2,3}) +((?:BUG|SUSP|SMOKE)-(\d{4}-\d{2}-\d{2})-(\d+))\b")
HEADING_RE = re.compile(r"^(#{1,6}) ")
STATUS_RE = re.compile(r"^> \*\*Status:\*\*\s*(.*)$")
DONE_RE = re.compile(r"^(?:✅\s*)?(?:\*\*)?\s*(fixed|closed)\b", re.IGNORECASE)
ISSUE_LINE_RE = re.compile(r"^> \*\*GitHub issue:\*\*\s*(.*)$")
ISSUE_LINK_RE = re.compile(r"\[#(\d+)\]\(https://github\.com/([^/\s]+/[^/\s]+)/issues/\d+\)")
ISSUE_BARE_RE = re.compile(r"^#(\d+)\b")
# ⛔ A PREFIX, never the full line. link-doc-refs.py writes
# `<!-- link-doc-refs:start (auto-generated — edit the IDs in prose, not this block) -->`;
# matching the short form exactly missed it, so the last entry swallowed the whole
# link block and the sweep carried it into the archive (fran-dash b3fce2e, 34
# definitions). Ruled by Cenay 2026-12-03, toolkit Session Desk Q25.
LINK_BLOCK_START = "<!-- link-doc-refs:start"
MANAGED_BLOCK_RE = re.compile(r"^<!-- (?:link-doc-refs|dec-index):")

ARCHIVE_HEADER = """# Bug Report — Archive (finished bugs)

Entries moved here from `../BUG-REPORT.md` by `sweep-bugs.py` once both were true: the entry was marked Fixed (or Closed), and its GitHub issue was closed. Ruled 2026-12-03 by Cenay (fran-dash Session Desk Q14). An entry with no GitHub issue at all moves only when a run passes `--include-no-issue`, on its status alone. Each entry is moved **word for word**, newest first by its ID. **Nothing here is edited after the move.** The GitHub issue stays the record of the discussion.

---
"""


class Entry:
    def __init__(self, start, end, lines):
        self.start, self.end = start, end          # line indexes in the ledger, end exclusive
        self.lines = lines                          # the entry's own lines, separators trimmed
        m = ENTRY_RE.match(lines[0])
        self.id = m.group(2)
        self.key = (m.group(3), int(m.group(4)), m.group(2))
        self.status = ""
        self.issue = None                           # (repo or None, number)
        for line in lines:
            s = STATUS_RE.match(line)
            if s and not self.status:
                self.status = s.group(1).strip()
            i = ISSUE_LINE_RE.match(line)
            if i and self.issue is None:
                rest = i.group(1)
                link = ISSUE_LINK_RE.search(rest)
                bare = ISSUE_BARE_RE.match(rest)
                if link:
                    self.issue = (link.group(2), int(link.group(1)))
                elif bare:
                    self.issue = (None, int(bare.group(1)))

    @property
    def marked_done(self):
        return bool(DONE_RE.match(self.status))


def read_lines(path):
    try:
        return path.read_text(encoding="utf-8").splitlines(keepends=True)
    except OSError as e:
        raise SystemExit(f"error: cannot read {path}: {e}")


def trim(block):
    """Drop trailing blank lines and `---` separators: they belong between entries, not to one."""
    out = list(block)
    while out and (not out[-1].strip() or out[-1].strip() == "---"):
        out.pop()
    return out


def split_entries(lines):
    """Every entry in the file. An entry runs from its heading to the next heading of
    the same or a higher level, the next entry heading at any level, or the link block."""
    entries = []
    i = 0
    while i < len(lines):
        m = ENTRY_RE.match(lines[i])
        if not m:
            i += 1
            continue
        level = len(m.group(1))
        j = i + 1
        while j < len(lines):
            h = HEADING_RE.match(lines[j])
            if ENTRY_RE.match(lines[j]) or (h and len(h.group(1)) <= level) or lines[j].startswith(LINK_BLOCK_START):
                break
            j += 1
        entries.append(Entry(i, j, trim(lines[i:j])))
        i = j
    return entries


def own_repo(ledger):
    r = subprocess.run(["gh", "repo", "view", "--json", "nameWithOwner", "-q", ".nameWithOwner"],
                       cwd=ledger.resolve().parent, capture_output=True, text=True)
    if r.returncode != 0 or not r.stdout.strip():
        raise SystemExit(f"error: gh could not name the repo holding {ledger}: {r.stderr.strip()}")
    return r.stdout.strip()


def closed_issues(repos, offline):
    if offline is not None:
        return {repo: set(offline.get(repo, [])) for repo in repos}
    out = {}
    for repo in sorted(repos):
        r = subprocess.run(["gh", "issue", "list", "--repo", repo, "--state", "closed",
                            "--limit", "5000", "--json", "number", "-q", ".[].number"],
                           capture_output=True, text=True)
        if r.returncode != 0:
            print(f"error: gh issue list failed for {repo}: {r.stderr.strip()}", file=sys.stderr)
            raise SystemExit(3)
        out[repo] = {int(n) for n in r.stdout.split()}
    return out


archive_entries = split_entries


def build_archive(old_lines, moved):
    """Insert moved entries into the archive, keeping every entry newest-first by ID."""
    if not old_lines:
        head, existing = ARCHIVE_HEADER.splitlines(keepends=True), []
    else:
        found = archive_entries(old_lines)
        cut = found[0].start if found else len(old_lines)
        head, existing = list(old_lines[:cut]), found
        while head and not head[-1].strip():          # keep the header as written, minus trailing blanks
            head.pop()
    every = sorted([e.lines for e in existing] + [e.lines for e in moved],
                   key=lambda ls: Entry(0, 0, ls).key, reverse=True)
    out = list(head)
    if out and out[-1].strip():
        out.append("\n")
    for n, block in enumerate(every):
        if n:
            out += ["\n", "---\n", "\n"]
        out += [l if l.endswith("\n") else l + "\n" for l in block]
    out.append("\n")
    return out


def build_ledger(lines, moved):
    drop = set()
    for e in moved:
        drop.update(range(e.start, e.end))
    out = [l for n, l in enumerate(lines) if n not in drop]
    # Squeeze the seams: never more than one blank line, never two `---` in a row.
    tidy = []
    for l in out:
        if not l.strip() and tidy and not tidy[-1].strip():
            continue
        if l.strip() == "---":
            k = len(tidy) - 1
            while k >= 0 and not tidy[k].strip():
                k -= 1
            if k >= 0 and tidy[k].strip() == "---":
                continue
        tidy.append(l)
    return tidy


def assert_relocation_only(before, after, allowed_adds=()):
    """Every non-blank line of ledger+archive must survive. Only `---` separators may be
    re-laid, because the archive puts exactly one between each pair of entries.
    `allowed_adds` is the archive header, sanctioned only on the run that creates it."""
    def bag(lines):
        return collections.Counter(l.rstrip("\n") for l in lines if l.strip() and l.strip() != "---")
    lost, new = bag(before) - bag(after), bag(after) - bag(before) - bag(allowed_adds)
    if lost or new:
        for l in list(lost)[:5]:
            print(f"  LOST:  {l[:100]}", file=sys.stderr)
        for l in list(new)[:5]:
            print(f"  NEW:   {l[:100]}", file=sys.stderr)
        raise SystemExit("error: content changed -- refusing to write. This must be relocation only.")


def check(ledger_lines, archive_lines, archive_path):
    problems = []
    arch = archive_entries(archive_lines)
    keys = [e.key for e in arch]
    for a, b in zip(keys, keys[1:]):
        if a <= b:
            problems.append(f"{archive_path}: {b[2]} sits below {a[2]} — the archive must run newest first")
    seen = collections.Counter(e.id for e in arch)
    problems += [f"{archive_path}: {i} appears {n} times" for i, n in seen.items() if n > 1]
    live = {e.id for e in split_entries(ledger_lines)}
    problems += [f"{i} is in both the ledger and the archive" for i in sorted(live & set(seen))]
    return problems


def relink_live(ledger):
    """Same contract as sweep-archive.py's relink_live: the live file only; a refusal
    is reported and never unwinds the move."""
    tool = pathlib.Path(__file__).resolve().with_name("link-doc-refs.py")
    docs = None
    for p in [ledger.resolve().parent, *ledger.resolve().parent.parents]:
        if (p / "DECISIONS.md").is_file():
            docs = p
            break
        if (p / ".git").exists():
            break
    if docs is None:
        print("link step skipped: no DECISIONS.md at or above the ledger, so there is nothing to link against")
        return 0
    if not tool.is_file():
        print(f"⚠️  link step NOT run: {tool.name} is not next to this script. The move is done; run "
              f"python3 <scripts>/link-doc-refs.py {docs} --only {ledger}", file=sys.stderr)
        return 1
    r = subprocess.run([sys.executable, str(tool), str(docs), "--only", str(ledger.resolve())],
                       capture_output=True, text=True)
    for line in r.stdout.splitlines():
        if not line.startswith("unresolved in THIS ledger"):
            print(f"  [link] {line}")
    if r.stderr.strip():
        print(r.stderr.rstrip(), file=sys.stderr)
    if r.returncode == 3:
        print("⛔ the entries WERE moved and both files written; the link step then REFUSED the ledger. "
              "The move is not undone.", file=sys.stderr)
    return r.returncode


def cmd_sweep(args):
    ledger, archive = pathlib.Path(args.ledger), pathlib.Path(args.archive)
    lines = read_lines(ledger)
    old_archive = read_lines(archive) if archive.exists() else []
    entries = split_entries(lines)

    offline = None
    if args.closed_issues:
        try:
            offline = json.loads(pathlib.Path(args.closed_issues).read_text(encoding="utf-8"))
        except (OSError, ValueError) as e:
            raise SystemExit(f"error: --closed-issues: {e}")

    done = [e for e in entries if e.marked_done]
    no_issue = [e for e in done if e.issue is None]
    with_issue = [e for e in done if e.issue is not None]
    default_repo = None
    if any(e.issue[0] is None for e in with_issue):
        default_repo = args.repo or (None if offline is not None else own_repo(ledger))
        if default_repo is None:
            raise SystemExit("error: an entry names a bare issue number; pass --repo OWNER/NAME")
    repos = {e.issue[0] or default_repo for e in with_issue}
    closed = closed_issues(repos, offline)

    moved, still_open = [], []
    for e in with_issue:
        repo = e.issue[0] or default_repo
        (moved if e.issue[1] in closed.get(repo, set()) else still_open).append((e, repo))

    print(f"{ledger}: {len(entries)} entries · {len(done)} marked Fixed or Closed · "
          f"{len(moved)} also have a closed issue")
    for e, repo in moved:
        print(f"  MOVE  {e.id}  ({repo}#{e.issue[1]} closed)  status: {e.status[:60]}")
    for e, repo in still_open:
        print(f"  STAY  {e.id}  marked done, but {repo}#{e.issue[1]} is still OPEN")
    for e in no_issue:
        if args.include_no_issue:
            print(f"  MOVE  {e.id}  (no GitHub issue; --include-no-issue)  status: {e.status[:60]}")
        else:
            print(f"  STAY  {e.id}  marked done, but names no GitHub issue, so the rule can't be met"
                  " (--include-no-issue moves it)")
    if args.include_no_issue:
        moved += [(e, None) for e in no_issue]

    if not moved:
        print("nothing to move.")
        return 0

    moved_entries = [e for e, _ in moved]
    # A managed block inside an entry means the block's markers changed again and
    # split_entries no longer sees them. Stop loudly rather than move it.
    for e in moved_entries:
        if any(MANAGED_BLOCK_RE.match(l) for l in e.lines):
            raise SystemExit(f"error: {e.id} contains a generated block (link-doc-refs or dec-index). "
                             "The sweep would carry it into the archive -- refusing to write.")
    new_ledger = build_ledger(lines, moved_entries)
    new_archive = build_archive(old_archive, moved_entries)
    header = ARCHIVE_HEADER.splitlines(keepends=True) if not old_archive else []
    assert_relocation_only(lines + old_archive, new_ledger + new_archive, header)
    problems = check(new_ledger, new_archive, archive)
    if problems:
        print("\n".join(f"  ❌ {p}" for p in problems), file=sys.stderr)
        raise SystemExit("error: the result would fail `check` -- refusing to write.")

    if args.dry_run:
        print(f"dry run: would move {len(moved)} entries; {ledger} would go from {len(lines)} to "
              f"{len(new_ledger)} lines. Nothing written.")
        return 0

    archive.parent.mkdir(parents=True, exist_ok=True)
    archive.write_text("".join(new_archive), encoding="utf-8")
    ledger.write_text("".join(new_ledger), encoding="utf-8")
    print(f"✅ moved {len(moved)} entries to {archive}; {ledger} is now {len(new_ledger)} lines.")
    print("   Next: stamp the ledger with stamp-doc.py.")
    rc = relink_live(ledger)
    return 3 if rc == 3 else 0


def cmd_check(args):
    ledger, archive = pathlib.Path(args.ledger), pathlib.Path(args.archive)
    if not archive.exists():
        print(f"✓ {archive} does not exist yet: nothing to check")
        return 0
    problems = check(read_lines(ledger), read_lines(archive), archive)
    if problems:
        print("\n".join(f"❌ {p}" for p in problems))
        return 1
    print(f"✓ {archive}: newest first, no ID twice, none also in {ledger}")
    print("  NOT CHECKED: whether each archived entry was really fixed (the sweep trusts the ledger and GitHub)")
    return 0


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("sweep", help="move entries marked Fixed whose GitHub issue is closed")
    s.add_argument("--ledger", default=LEDGER)
    s.add_argument("--archive", default=ARCHIVE)
    s.add_argument("--dry-run", action="store_true", help="report what would move; write nothing")
    s.add_argument("--closed-issues", help="JSON {repo: [closed numbers]} instead of asking gh")
    s.add_argument("--repo", help="OWNER/NAME for bare #N issue references (default: gh repo view)")
    s.add_argument("--include-no-issue", action="store_true",
                   help="also move entries marked Fixed/Closed that name no GitHub issue (on status alone)")
    c = sub.add_parser("check", help="verify the archive's order and that no ID is in both files")
    c.add_argument("--ledger", default=LEDGER)
    c.add_argument("--archive", default=ARCHIVE)
    args = p.parse_args()
    return cmd_sweep(args) if args.cmd == "sweep" else cmd_check(args)


if __name__ == "__main__":
    sys.exit(main())
