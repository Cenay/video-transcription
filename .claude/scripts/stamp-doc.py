#!/usr/bin/env python3
"""Prepend a session-traceability stamp to a doc, folding and rolling down the priors.

Spec: fran-dash/plans/stamp-block-format.md

The stamp chain at the top of every long-lived doc used to grow as a single
unbounded line (5,556 chars in the worst measured case) because each session
prepended into the *same paragraph*. This script replaces that prepend with
prepend-then-fold-then-roll:

    _Last updated <current stamp>_        <- stays inline, bare, one line

    <details>
    <summary>...</summary>

    - _Prior: <stamp 1>_                  <- the --keep most recent, one per line
    - _Prior: <stamp 2>_
    - _Prior: <stamp 3>_

    </details>

Everything older moves verbatim, newest-first, to <docs-root>/history/<DOC>-stamp-history.md
(a nested doc mirrors its folder there: docs/history/plans/forms/README-stamp-history.md).
Nothing is ever trimmed or deleted -- the chain is the only way back to the
session that produced a change.

Docs still in the old one-line blob format are converted automatically on the
first run; no separate migration pass is needed.

Usage:
    stamp-doc.py DOC --stamp "_Last updated 2026-07-31 15:50 MST by ... _"
    stamp-doc.py DOC --stamp-file new-stamp.txt      # long stamps; - reads stdin
    stamp-doc.py DOC --convert-only                  # reshape, add no new stamp
    stamp-doc.py DOC --check                         # lint only, never writes
    stamp-doc.py DOC --stamp "..." --dry-run         # print both files, write neither
"""

import argparse
import os
import re
import sys
from pathlib import Path

# A stamp delimiter is "Prior:" followed by a date -- never the bare word, which
# appears in stamp prose ("...as noted in a prior session"). The underscore is
# optional because of the malformed-delimiter case (spec section 5); the
# lookbehind stops a well-formed `_Prior:` from also matching one character in,
# which would split a single stamp into a stray `_` plus its body.
PRIOR_SPLIT = re.compile(r"(?=(?<!_)_?Prior: \d{4}-\d{2}-\d{2})")
PRIOR_LINT = re.compile(r"^- _Prior: \d{4}-\d{2}-\d{2} \d{2}:\d{2} [A-Z]{2,5}(?![A-Z])")
# THE STAMP IS THE ITALIC FORM. ONE SHAPE, NO ALTERNATIVES.
#
# This regex used to accept a bold `**Last updated:** ...` variant as well, so a
# doc carrying BOTH -- CURRENT_STATUS.md carries a one-line snapshot above its
# real stamp -- produced two candidates, and find_current broke the tie by
# looking for the word `transcript:` in the prose. ⛔ Reproduced 2026-08-25: a
# snapshot line that merely CONTAINS `transcript:` wins the tie, gets consumed
# and rewritten as `- _Prior:` inside the stamp fold, and the real stamp is left
# orphaned below `</details>` -- while --check reported "well-formed", exit 0.
#
# The two lines were never two renderings of one record. They are two different
# records that shared a label. The snapshot is now `**Snapshot:**` (SNAPSHOT_RE
# below), so the collision cannot occur and the tiebreak is gone.
# group(1) is the literal prefix and demote() relies on it to rewrite a current
# stamp into a `_Prior:` row -- keep the group even though there is one branch.
CURRENT_RE = re.compile(
    r"^(_Last updated )\d{4}-\d{2}-\d{2} \d{2}:\d{2} [A-Z]{2,5}(?![A-Z])"
)
# The one-line snapshot. NOT a stamp: no fold, no roll-down, no prior chain.
# Recognised only so the linter can say so out loud; never a stamp candidate.
SNAPSHOT_RE = re.compile(r"^\*\*Snapshot:\*\* \d{4}-\d{2}-\d{2} \d{2}:\d{2} [A-Z]{2,5}(?![A-Z])")
# The superseded label, kept ONLY to give a precise error instead of a silent
# miss while other repos are migrated. See LEGACY_SNAPSHOT_RE's use in lint().
LEGACY_SNAPSHOT_RE = re.compile(r"^\*\*Last updated:\*\* \d{4}-\d{2}-\d{2} \d{2}:\d{2} [A-Z]{2,5}(?![A-Z])")
FOLD_START = "<details>"
FOLD_END = "</details>"
SUMMARY_RE = re.compile(r"^<summary>📜 <strong>Stamp history</strong>")
MANAGED_BLOCK = "<!-- link-doc-refs:start"


class StampError(Exception):
    pass


class NoStampError(StampError):
    """The doc has no stamp yet -- a first stamp is inserted rather than an error."""


def _close(text):
    """Ensure a stamp segment is delimited by a trailing underscore."""
    text = text.rstrip()
    return text if text.endswith("_") else text + "_"


def _close_current(text):
    """Close the current stamp only if it uses the italic form."""
    text = text.rstrip()
    return _close(text) if text.startswith("_") else text


def demote(current):
    """Rewrite an outgoing current stamp into a prior. The only text edit made."""
    body = CURRENT_RE.match(current).group(1)
    return _close("_Prior: " + current[len(body):].strip())


def split_blob(line):
    """Split a legacy one-line stamp blob into (current, [priors]), repaired.

    The repair (spec section 5): a prior that lost its leading `_` is
    concatenated invisibly onto the end of the preceding stamp. Splitting on an
    *optional* underscore finds it; we then close the predecessor and open the
    orphan. This is the only edit ever made to stamp text.
    """
    segments = [s.strip() for s in PRIOR_SPLIT.split(line.strip()) if s.strip()]
    if not segments:
        raise StampError("stamp line is empty after splitting")

    current = _close_current(segments[0])
    priors, repairs = [], []
    for seg in segments[1:]:
        if not seg.startswith("_"):
            # The orphan lost its opening delimiter and was swallowed by the
            # preceding stamp. Close that one, open this one. Text is untouched.
            repairs.append(seg[:60])
            if priors:
                priors[-1] = _close(priors[-1])
            seg = "_" + seg
        priors.append(_close(seg))
    return current, priors, repairs


def parse_doc(text):
    """Return (pre, current, priors, post, had_fold).

    `pre` is everything above the stamp line, `post` everything below the stamp
    block. Priors are collected from the legacy blob first, then the fold, which
    preserves newest-first ordering in the mixed case.
    """
    lines = text.split("\n")
    # ONE shape means at most one candidate. A second `_Last updated` line is a
    # malformed doc -- it is what the old tiebreak used to produce silently --
    # so refuse to write rather than pick one and hope.
    cands = [i for i, l in enumerate(lines) if CURRENT_RE.match(l)]
    if not cands:
        raise NoStampError("no `_Last updated YYYY-MM-DD HH:MM TZ ...` line found")
    # ⛔ THE DOC STAMP IS THE ONE IN THE HEADER -- above the first `##` section.
    #
    # Some repos stamp each SECTION as well as the document: LSP/Staff_Form's
    # CURRENT_STATUS.md carries a header stamp plus one per `## Session record`
    # block, five in all, and every one of them is a real record. A blanket
    # "more than one candidate is an error" refused that whole convention.
    #
    # ★ Scoping to the header keeps the guard that matters -- the orphan left
    # behind by the old tiebreak sits in the header region, so two candidates
    # THERE is still a hard refusal -- while leaving per-section stamps alone.
    # This is a STRUCTURAL rule (position relative to the first `##`), not a
    # sniff at the prose, which is what made the old `transcript:` tiebreak
    # unsound.
    first_section = next((i for i, l in enumerate(lines) if l.startswith("## ")), len(lines))
    header_cands = [i for i in cands if i < first_section]
    if header_cands:
        cands = header_cands
    if len(cands) > 1:
        where = ", ".join(f"line {i + 1}" for i in cands)
        raise NoStampError(
            f"{len(cands)} `_Last updated ...` lines found ({where}) — a doc has "
            f"exactly ONE stamp. If one of these is the one-line snapshot, relabel "
            f"it `**Snapshot:** ...`; if one is an orphan left by an older version "
            f"of this script, delete it. Refusing to guess which is the stamp."
        )
    idx = cands[0]

    current, priors, repairs = split_blob(lines[idx])

    # A fold may follow, separated by a blank line.
    end = idx + 1
    had_fold = False
    scan = end
    while scan < len(lines) and lines[scan].strip() == "":
        scan += 1
    if scan < len(lines) and lines[scan].strip() == FOLD_START:
        had_fold = True
        close = next(
            (i for i in range(scan, len(lines)) if lines[i].strip() == FOLD_END), None
        )
        if close is None:
            raise StampError("stamp fold opens with <details> but never closes")
        for l in lines[scan:close]:
            if l.strip().startswith("- _Prior:"):
                priors.append(_close(l.strip()[2:]))
        end = close + 1

    return lines[:idx], current, priors, lines[end:], had_fold, repairs


# ⛔ ALL STAMP HISTORY GOES TO <docs-root>/history/ — ruled by Cenay 2026-08-25.
#
# This used to be `doc.parent / "history"`, which is right for a doc already
# inside docs/ and WRONG for one at the repo root: stamping fran-dash's
# CLAUDE.md and README.md put their chains in a stray `history/` beside the
# source tree, split from the 13 files already in docs/history/.
#
# ★ The rule now comes from doc_root.py, which exists to be THE single source of
# "where do a repo's docs live" — docs/ under /mnt/k/Code, .cloaked/docs/ under
# /mnt/k/_Sites. Deriving it independently here is what produced the split.
#
# ⛔ A NESTED DOC'S HISTORY MIRRORS ITS FOLDER — ruled by Cenay 2026-12-03
# (toolkit Session Desk Q22, Q27 option A). The file used to be named from the
# doc's base name alone, so every README.md or SKILL.md in any folder shared ONE
# history file: fran-dash's docs/history/README-stamp-history.md held 12 stamps
# from four different READMEs before anyone noticed. Now:
#   - a doc at the repo root, directly in the docs root, or directly in
#     <docs-root>/history/ keeps the flat name (no existing top-level file moves);
#   - any other doc mirrors its folder, measured from the docs root when it is
#     inside it and from the repo root otherwise:
#       docs/infrastructure/README.md   -> docs/history/infrastructure/README-stamp-history.md
#       plans/forms/README.md           -> docs/history/plans/forms/README-stamp-history.md
def history_path(doc):
    """The stamp-history file for `doc`, always under <docs-root>/history/."""
    doc = Path(doc).resolve()
    repo = doc.parent
    while repo != repo.parent and not (repo / ".git").exists():
        repo = repo.parent
    if (repo / ".git").exists():
        droot = None
        try:
            import sys as _sys
            _sys.path.insert(0, str(Path(__file__).resolve().parent))
            from doc_root import doc_root as _doc_root
            droot = repo / _doc_root(repo)
        except Exception:
            droot = repo / "docs"
        if droot and droot.is_dir():
            droot = droot.resolve()
            hist = droot / "history"
            name = f"{doc.stem}-stamp-history.md"
            if doc.parent in (repo, droot, hist):
                return hist / name
            try:
                rel = doc.parent.relative_to(droot)
            except ValueError:
                rel = doc.parent.relative_to(repo)
            return hist / rel / name
    return doc.parent / "history" / f"{doc.stem}-stamp-history.md"


def _header_pointer(hist, doc):
    """The doc as the history file's header should name it: relative to the
    history file, so the pointer leads somewhere from any depth."""
    try:
        return os.path.relpath(Path(doc).resolve(), Path(hist).resolve().parent)
    except Exception:
        return f"../{Path(doc).name}"


HEADER_PTR_RE = re.compile(r"^_Rolled out of `([^`]+)`'s header")


def check_history_owner(existing, hist, doc):
    """Refuse to write one doc's stamps into a history file whose header names a
    DIFFERENT doc that exists. Under Q27 option A a repo-root `guides/x.md` and a
    `docs/guides/x.md` would both map to history/guides/; merging their histories
    is the defect this layout exists to end, so it stops instead of guessing.
    A pointer that leads nowhere (the old flat headers' `../X.md`) is not a claim."""
    if not existing:
        return None
    for line in existing.split("\n")[:6]:
        m = HEADER_PTR_RE.match(line)
        if m:
            named = (Path(hist).resolve().parent / m.group(1)).resolve()
            if named.is_file() and named != Path(doc).resolve():
                return named
    return None


def _fold_rel(doc, hist):
    """How the history file should be WRITTEN in the fold — relative to the doc,
    so a reader (and VS Code) can follow it. `history/X.md` for a doc already in
    docs/; `docs/history/X.md` for one at the repo root."""
    try:
        return os.path.relpath(Path(hist).resolve(), Path(doc).resolve().parent)
    except Exception:
        return Path(hist).name


def render_fold(priors, history_rel):
    if not priors:
        return []
    n = len(priors)
    return [
        "",
        FOLD_START,
        f"<summary>📜 <strong>Stamp history</strong> — the {n} previous "
        f"update{'s' if n != 1 else ''} (older ones: "
        f"<code>{history_rel}</code>)</summary>",
        "",
        *[f"- {p}" for p in priors],
        "",
        FOLD_END,
    ]


def history_header(doc_name, stamp, pointer=None):
    return "\n".join([
        f"# {doc_name} — stamp history",
        "",
        f"_Rolled out of `{pointer or '../' + doc_name}`'s header{stamp}. **Verbatim, newest first "
        "— moved, never edited.** The parent file keeps the current stamp plus the "
        "most recent few; everything older lives here. This is the traceability "
        "chain (`Claude-Session` / `Claude-Transcript` pointers back to the session "
        "that produced each change), so entries are **appended and never trimmed**._",
        "",
        "---",
        "",
        "",
    ])


def merge_history(existing, rolled, doc_name, pointer=None):
    """Prepend rolled-down priors to the history file, newest-first.

    Insertion point is immediately after the `---` separator that follows the
    header, which keeps any trailing managed block (link-doc-refs) untouched.
    """
    if not rolled:
        return existing

    # ⛔ SUPERSET MODEL ([DEC-053]): the history file may already hold a stamp
    # that is still sitting in the doc's fold — `--restore` writes EVERY stamp
    # git has ever seen, fold included, and is right to. Prepending such a
    # prior again duplicates it INSIDE history, which is a real defect (the
    # cross-surface copy is not).
    #
    # ⚠️ Keyed by TIMESTAMP, not by exact text, and deliberately: `restore_history`
    # dedupes on (date, transcript) keeping the RICHEST wording, so history's copy
    # is often longer than the fold's. An exact-text test would miss it and
    # duplicate. Timestamp is the same key `restore_history` and `audit_history`
    # already use, so all three agree on what "already recorded" means.
    #
    # ★ This is what makes roll-down IDEMPOTENT: rolling a prior that history
    # already carries is a no-op, not an append.
    if existing:
        have = {m.group(1).strip() for m in AUDIT_DATE_RE.finditer(existing)}
        rolled = [p for p in rolled
                  if not (AUDIT_DATE_RE.search(p)
                          and AUDIT_DATE_RE.search(p).group(1).strip() in have)]
        if not rolled:
            return existing

    block = "\n".join(f"- {p}" for p in rolled)
    if existing is None:
        return history_header(doc_name, "", pointer) + block + "\n"

    lines = existing.split("\n")
    sep = next((i for i, l in enumerate(lines) if l.strip() == "---"), None)
    if sep is None:
        raise StampError(
            "history file has no `---` separator; cannot find the insertion point"
        )
    at = sep + 1
    while at < len(lines) and lines[at].strip() == "":
        at += 1
    return "\n".join(lines[:at] + block.split("\n") + [""] + lines[at:])


def lint(text, path):
    problems = []
    try:
        _, current, priors, _, had_fold, repairs = parse_doc(text)
    except StampError as e:
        return [str(e)]
    if current.startswith("_") and not current.endswith("_"):
        problems.append("current stamp is not closed with `_`")
    if PRIOR_SPLIT.search(current):
        problems.append("current stamp still contains an inline `Prior:` — not folded")
    if repairs:
        problems.append(f"{len(repairs)} prior(s) missing the leading `_` delimiter")
    if priors and not had_fold:
        problems.append(f"{len(priors)} prior(s) are inline, not in a <details> fold")
    for p in priors:
        if not PRIOR_LINT.match("- " + p):
            problems.append(f"malformed prior: {p[:70]}")
    problems.extend(lint_shadow_chain(text))
    problems.extend(lint_legacy_snapshot(text))
    return problems


def lint_legacy_snapshot(text):
    """A one-line snapshot still carrying the retired `**Last updated:**` label.

    Not fatal on its own -- the line is now inert to this script, which is the
    point. But it is reported, because a doc holding BOTH that label and an
    italic stamp is the exact shape that used to corrupt: two records, one name.
    Silence here would mean a repo could sit half-migrated and look finished.
    """
    hits = [i for i, l in enumerate(text.split("\n")) if LEGACY_SNAPSHOT_RE.match(l)]
    if not hits:
        return []
    where = ", ".join(f"line {i + 1}" for i in hits)
    return [
        f"snapshot line still labelled `**Last updated:**` ({where}) — that label "
        f"is retired because it collided with the `_Last updated ...` stamp; "
        f"relabel it `**Snapshot:** ...`"
    ]


# A doc may legitimately carry a bold `**Snapshot:**` summary line ABOVE the
# real traceability stamp (see parse_doc) -- CURRENT_STATUS.md does. That line is
# a one-line snapshot, and it is NOT a stamp chain: it has no fold, no roll-down
# and no cap, so anything prepended to it grows forever.
#
# Measured 2026-08-11 in fran-dash: two `_Prior:_` lines had accumulated beneath
# that bold line -- 1,960 characters of header, every byte of it already present
# in both the stamp fold and the session block it summarised. That is the same
# shape as the 5,556-character stamp line this script was written to prevent,
# starting over in a file the script was not looking at.
#
# parse_doc deliberately skips these lines (it locks onto the `transcript:`
# stamp), so without this check they are invisible to every existing guard.
SHADOW_PRIOR_RE = re.compile(r"^_Prior:_\s")


def lint_shadow_chain(text):
    """Standalone `_Prior:_` lines forming a second, unbounded stamp chain."""
    hits = [l for l in text.split("\n") if SHADOW_PRIOR_RE.match(l)]
    if not hits:
        return []
    chars = sum(len(l) for l in hits)
    return [
        f"{len(hits)} standalone `_Prior:_` line(s) ({chars} chars) form a second, "
        f"unbounded stamp chain outside the fold — the `**Snapshot:**` line "
        f"takes NO prior chain; move the history to the fold or delete it as redundant"
    ]


# ⛔ THE ONE THING THIS FILE CANNOT SEE FROM THE FILE ITSELF: a stamp that used
# to exist and no longer does. Every other check here is internal consistency —
# is the fold well-formed, is the current stamp closed, is there a shadow chain.
# A stamp that was silently dropped leaves a perfectly valid file behind.
#
# ✅ Measured 2026-08-21 on this repo: 24 distinct stamps had existed across the
# history of `docs/CURRENT_STATUS.md`; **8 were present.** Sixteen were gone,
# lost at a rate of exactly ONE PER COMMIT between 2026-07-14 and 2026-07-31 —
# the era before this script, when a session hand-prepended its stamp and
# REPLACED the previous one instead of accumulating it. Nothing has been lost
# since; the fold and roll-down work. But nothing noticed the old loss either,
# and the file that is supposed to be the permanent record read as healthy.
#
# ★ git is the only witness. The audit asks it what stamps this doc has ever
# carried and fails if any of them is absent from the doc plus its history file.
AUDIT_DATE_RE = re.compile(
    r"_(?:Last updated|Prior:)\s+(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}\s+[A-Z]{2,5})")


def stamp_dates(text):
    """The timestamps of every STAMP in `text` — the record's identity key.

    ★ Note what this is not: a date scan. The `_Last updated`/`_Prior:` prefix is
    part of the pattern, so a timestamp sitting in ordinary prose is invisible
    here — `fran-dash/docs/CURRENT_STATUS.md` opens with a `**Snapshot:**
    2026-08-25 02:02 MST` line that must never read as a stamp ([DEC-265]).
    """
    return {m.group(1).strip() for m in AUDIT_DATE_RE.finditer(text or "")}


def _git(args, cwd):
    import subprocess
    r = subprocess.run(["git"] + args, cwd=cwd, capture_output=True, text=True)
    return r.stdout if r.returncode == 0 else ""


def _history_root(hist):
    """The top `history/` folder above a (possibly nested) stamp-history file."""
    top = Path(hist).resolve().parent
    for p in [top, *top.parents]:
        if (p / ".git").exists():
            break                                   # never climb out of the repo
        if p.name == "history":
            top = p
    return top


def audit_history(doc: Path):
    """Every stamp git has ever seen for this doc must still be present.

    Returns (problems, checked, ever). `checked` is False when the audit could
    not run — not a git repo, or git unavailable — and the caller MUST say so
    rather than printing a clean result. A checker that silently skips is the
    failure it exists to catch.
    """
    root = doc.resolve().parent
    while root != root.parent and not (root / ".git").exists():
        root = root.parent
    if not (root / ".git").exists():
        return [], False, set()

    hist = history_path(doc)
    rels = []
    for f in (doc, hist):
        try:
            rels.append(str(f.resolve().relative_to(root)))
        except ValueError:
            return [], False, set()

    doc_ever, hist_ever = set(), set()
    revs = _git(["log", "--format=%H", "--", rels[0]], root).split()
    if not revs:
        return [], False, set()
    for rev in revs:
        for rel, bucket in ((rels[0], doc_ever), (rels[1], hist_ever)):
            for m in AUDIT_DATE_RE.finditer(_git(["show", f"{rev}:{rel}"], root)):
                bucket.add(m.group(1).strip())
    ever = doc_ever | hist_ever

    now = set()
    for f in (doc, hist):
        if f.exists():
            for m in AUDIT_DATE_RE.finditer(f.read_text(encoding="utf-8")):
                now.add(m.group(1).strip())

    # ⛔ A stamp seen ONLY in a past version of the history file may belong to
    # another doc: before the mirror tree (Q22, 2026-12-03) every same-named doc
    # shared one history file, and the split (Q24) moved each doc's stamps to its
    # own. Such a stamp is lost only if it is now in NO stamp-history file at all.
    # Stamps the doc itself carried are audited exactly as before.
    hist_only = hist_ever - doc_ever - now
    if hist_only:
        elsewhere = set()
        for h in _history_root(hist).rglob("*-stamp-history.md"):
            if h.resolve() != hist.resolve():
                elsewhere |= stamp_dates(h.read_text(encoding="utf-8", errors="replace"))
        hist_only -= elsewhere
    lost = sorted((doc_ever - now) | hist_only)
    if not lost:
        return [], True, ever
    shown = ", ".join(lost[:6]) + (f" … and {len(lost) - 6} more" if len(lost) > 6 else "")
    return ([f"{len(lost)} stamp(s) that exist in git history are ABSENT from this "
             f"doc and its stamp-history file — {shown}. Recover them with "
             f"`git log -p -- {rels[0]}`; this file is append-only and nothing "
             f"may leave it."], True, ever)


def restore_history(doc: Path, apply=False):
    """Recover stamps that exist in git but not in the files, VERBATIM.

    ⛔ Recovery is append-only and text-preserving by construction: each stamp is
    taken byte-for-byte from the revision where it was current, only its
    `_Last updated ` prefix rewritten to `_Prior: ` so it reads as history. No
    stamp already present is touched, and none is ever removed.

    ⚠️ Restoring by hand does not scale and is how MORE get lost — 130 were
    missing across three repos when this was written.
    """
    root = doc.resolve().parent
    while root != root.parent and not (root / ".git").exists():
        root = root.parent
    if not (root / ".git").exists():
        return [], "not a git repo", None

    hist = history_path(doc)
    rel = str(doc.resolve().relative_to(root))
    hrel = str(hist.resolve().relative_to(root))

    line_re = re.compile(
        r"^\s*(?:[-*]\s+)?_(?:Last updated|Prior:)\s+"
        r"(\d{4}-\d{2}-\d{2}\s+\d{2}:\d{2}\s+[A-Z]{2,5}).*?_\s*$", re.M)
    # ⛔ Historical revisions include the LEGACY ONE-LINE BLOB era, where several
    # stamps were concatenated onto a single line — the 5,556-character line this
    # script was written to end. A line-anchored regex sees one stamp there and
    # misses the rest: 8 of the 130 losses were invisible to the first version of
    # this function for exactly that reason.
    #
    # ★ `split_blob` is the parser that already knows that shape, including the
    # repair for a prior that lost its leading `_`. Reusing it is the point —
    # a second private parser here is how one file starts giving two answers.
    def stamps_in(text):
        out = {}
        for line in text.split("\n"):
            if not AUDIT_DATE_RE.search(line):
                continue
            candidates = [line]
            if len(PRIOR_SPLIT.findall(line)) > 0:
                try:
                    cur, priors, _ = split_blob(line.lstrip("-* ").strip())
                    candidates = [cur] + priors
                except StampError:
                    pass
            for c in candidates:
                m = AUDIT_DATE_RE.search(c)
                if m:
                    out.setdefault(m.group(1).strip(), c.strip())
        return out

    # ⚠️ LONGEST wins, not first-seen. The same stamp appears in many revisions
    # and the wordings differ — one carries `by an AI session` or a `— what
    # changed` clause and another does not. Taking whichever revision git
    # happened to list first discards information at random.
    found = {}
    for rev in _git(["log", "--format=%H", "--", rel], root).split():
        for r in (rel, hrel):
            for d, t in stamps_in(_git(["show", f"{rev}:{r}"], root)).items():
                if d not in found or len(t) > len(found[d]):
                    found[d] = t

    present = set()
    for f in (doc, hist):
        if f.exists():
            for m in AUDIT_DATE_RE.finditer(f.read_text(encoding="utf-8")):
                present.add(m.group(1).strip())

    missing = {d: t for d, t in found.items() if d not in present}

    # ⚠️ A rewrite is also warranted with NOTHING missing: the history file may
    # already hold blob lines that need splitting. Returning early on `missing`
    # alone left 19 of them in place and reported "nothing to restore" — a clean
    # message over a file still carrying the shape this script exists to remove.
    blobs = dupes = 0
    if hist.exists():
        seen = set()
        for m in re.finditer(r"^- _Prior:.*$", hist.read_text(encoding="utf-8"), re.M):
            line = m.group(0)
            if len(AUDIT_DATE_RE.findall(line)) > 1:
                blobs += 1
            d = AUDIT_DATE_RE.search(line)
            t = re.search(r"transcript:\s*`([^`]+)`", line)
            if d:
                k = (d.group(1).strip(), t.group(1) if t else line)
                if k in seen:
                    dupes += 1
                seen.add(k)
    # ⚠️ A rewrite is warranted by ANY of the three, and each was learned the
    # hard way: `missing` alone left 19 blob lines in place, and `missing`+
    # `blobs` left 57 duplicate rows in place — both reporting "nothing to
    # restore" over a file that still needed work.
    # ⛔ `did` is what this function DID, as distinct from what was MISSING.
    # Reporting only `missing` is why the 2026-08-21 run printed
    # "✓ nothing to restore" while rewriting six files and deleting 338 lines:
    # no stamp was missing, so `missing` was empty, so main() said "nothing" --
    # and the blob-split rewrite that actually ran was invisible to the caller.
    # ★ A caller cannot report a write it was never told about.
    did = {"wrote": False, "blobs_split": blobs, "dupes_merged": dupes,
           "lines_before": 0, "lines_after": 0}
    if (not missing and not blobs and not dupes) or not apply:
        return sorted(missing), None, did

    rows = []
    tail = ""
    if hist.exists():
        body = hist.read_text(encoding="utf-8")
        head, _, _ = body.partition("- _Prior:")
        # ⛔ THE TAIL IS NOT OPTIONAL. This function rebuilt the file as
        # `head + stamp rows` and dropped everything else on the floor. A
        # history file carries an auto-generated `link-doc-refs` block at the
        # BOTTOM, after the last stamp -- so every run deleted it silently.
        # Measured 2026-08-24: 392 link definitions gone from 13 files across
        # three repos, earliest 2026-08-11, and `--restore` printed
        # "✓ nothing to restore" while deleting 16 lines in the reproduction.
        # ★ Anything after the LAST stamp line is content this function does not
        # understand, and not understanding it is not a licence to destroy it.
        last = body.rfind("\n- _Prior:")
        if last != -1:
            nl = body.find("\n", last + 1)
            if nl != -1:
                tail = body[nl + 1:]
        # ⛔ EXISTING rows are split too, not just recovered ones. A history file
        # can already CONTAIN blob lines — 19 of them in fran-dash — either
        # rolled down from the blob era or re-imported whole by a restore that
        # predated the split. Leaving them is leaving the exact shape this
        # script exists to eliminate, in the file that is meant to be the
        # permanent record. Splitting here makes `--restore` self-healing and
        # idempotent: a line already carrying one stamp passes through untouched.
        for m in re.finditer(r"^- _Prior:.*$", body, re.M):
            line = m.group(0)
            for t in stamps_in(line).values():
                d = AUDIT_DATE_RE.search(t)
                if d:
                    t = re.sub(r"^_Last updated ", "_Prior: ", t.lstrip("-* ").strip())
                    rows.append((d.group(1).strip(), "- " + t))
    else:
        hist.parent.mkdir(parents=True, exist_ok=True)
        head = history_header(doc.name, "", _header_pointer(hist, doc))
    # ⛔ EVERY git-recovered stamp is a candidate, not only the missing ones.
    # A record already present in a TERSER wording must still be able to lose
    # to the richer version from git — otherwise dedupe cannot pick the fuller
    # text, because the fuller text was never in the running. That is a silent
    # information loss inside the tool built to prevent one.
    for d, txt in found.items():
        t = txt.lstrip("-* ").strip()
        t = re.sub(r"^_Last updated ", "_Prior: ", t)
        rows.append((d, "- " + t))

    # ⛔ DEDUPE, keeping the RICHEST text. Splitting a blob can produce a stamp
    # that already exists as its own row in a slightly different wording — the
    # same moment recorded once as `_Prior: <date> · transcript: X_` and once as
    # `_Prior: <date> by an AI session · transcript: X_`. Appending both is how
    # a repair becomes a duplication.
    #
    # ✅ Measured 2026-08-21: the first restore introduced **57 duplicate rows**
    # across four fran-dash history files before this existed.
    #
    # ⚠️ The key is (date, transcript) — one session, one moment, so any two rows
    # sharing it are the same record. The LONGEST text wins, because the loss
    # this file exists to prevent is of INFORMATION, not of lines: if one copy
    # carries a `— what changed` clause and the other does not, keep the one
    # that does. Ties keep whichever was seen first, which is stable.
    best = {}
    for d, text in rows:
        m = re.search(r"transcript:\s*`([^`]+)`", text)
        k = (d, m.group(1) if m else text)
        if k not in best or len(text) > len(best[k][1]):
            best[k] = (d, text)
    rows = list(best.values())

    rows.sort(key=lambda r: r[0], reverse=True)   # newest first, as the file states
    new = head.rstrip("\n") + "\n\n" + "\n".join(t for _, t in rows) + "\n"
    if tail.strip():
        new += "\n" + tail.lstrip("\n")

    # ★ REFUSE TO SHRINK. The function already promised never to lose a stamp;
    # that promise was scoped to stamps, so it passed while link definitions,
    # headings and prose went out the door. This widens it to EVERY line: the
    # new content must be a line-superset of the old, or nothing is written.
    # ⛔ Set semantics -- reordering and duplicate-collapsing are fine, genuine
    # disappearance is not. [DEC-052]: a history file may grow without limit;
    # it may never lose an entry.
    if hist.exists():
        before_set = {l.strip() for l in body.split("\n") if l.strip()}
        after_set = {l.strip() for l in new.split("\n") if l.strip()}
        # ⚠️ The invariant is "never lose an ENTRY", not "never lose a LINE"
        # ([DEC-052]). Splitting a blob legitimately removes the blob line and
        # replaces it with one line per stamp it held; a literal line-superset
        # check calls that data loss and kills the split feature outright
        # (caught by the negative test, 2026-08-24). So a removed line is
        # forgiven only when EVERY stamp it carried is still present by
        # timestamp. ⛔ A line carrying no stamp at all -- a link definition, a
        # heading, a sentence of prose -- can never be forgiven this way, which
        # is exactly the class that went missing.
        after_stamps = {m.group(1).strip()
                        for m in AUDIT_DATE_RE.finditer(new)}
        lost_lines = []
        for l in sorted(before_set - after_set):
            carried = {m.group(1).strip() for m in AUDIT_DATE_RE.finditer(l)}
            if carried and carried <= after_stamps:
                continue      # every stamp on this line survives elsewhere
            lost_lines.append(l)
        if lost_lines:
            shown = "; ".join(l[:90] for l in lost_lines[:3])
            more = f" … and {len(lost_lines) - 3} more" if len(lost_lines) > 3 else ""
            raise SystemExit(
                f"✗ {hist}: REFUSING TO WRITE — the rewrite would remove "
                f"{len(lost_lines)} line(s) that are in the file now: {shown}{more}. "
                f"A history file is append-only ([DEC-052]). This is a bug in "
                f"stamp-doc.py, not something for you to work around.")

    lines_before = len([l for l in body.split("\n") if l.strip()]) if hist.exists() else 0
    hist.write_text(new, encoding="utf-8")
    did.update(wrote=True, lines_before=lines_before,
               lines_after=len([l for l in new.split("\n") if l.strip()]))
    return sorted(missing), None, did


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("doc", type=Path)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--stamp", help="the new `_Last updated ..._` line, verbatim")
    g.add_argument("--stamp-file", help="read the new stamp from a file ('-' = stdin)")
    ap.add_argument("--keep", type=int, default=3,
                    help="priors kept in the fold (default 3)")
    ap.add_argument("--convert-only", action="store_true",
                    help="reshape the existing chain, add no new stamp")
    ap.add_argument("--check", action="store_true", help="lint only, never write")
    ap.add_argument("--restore", action="store_true",
                    help="recover stamps present in git but absent from the files")
    ap.add_argument("--dry-run", action="store_true",
                    help="print what would be written, write nothing")
    args = ap.parse_args()

    if not args.doc.is_file():
        sys.exit(f"error: {args.doc} not found")
    original = args.doc.read_text(encoding="utf-8")

    if args.restore:
        missing, why, did = restore_history(args.doc, apply=not args.dry_run)
        if why:
            print(f"⚠ {args.doc}: cannot restore — {why}")
            sys.exit(2)
        # ⛔ NEVER print a bare ✓ for a run that wrote. Three distinct outcomes,
        # and conflating the middle one with the first is what hid the 2026-08-21
        # deletion: no stamp was missing, so this said "nothing to restore" while
        # the blob-split rewrite silently dropped 338 lines across six files.
        # ★ The report must describe the WRITE, not just the stamp recovery.
        wrote = bool(did and did.get("wrote"))
        if missing:
            verb = "would restore" if args.dry_run else "restored"
            print(f"✓ {args.doc}: {verb} {len(missing)} stamp(s) — "
                  f"{missing[0]} … {missing[-1]}")
        elif wrote:
            print(f"✓ {args.doc}: no stamp was missing, but the history file WAS "
                  f"REWRITTEN — split {did['blobs_split']} blob line(s); "
                  f"{did['lines_before']} → {did['lines_after']} non-blank lines")
        else:
            print(f"✓ {args.doc}: nothing to restore, and nothing was written")
        if wrote and did["lines_after"] < did["lines_before"]:
            # Defence in depth: restore_history refuses to shrink, so reaching
            # here means that guard was bypassed or has regressed. Say so loudly
            # rather than reporting a clean result.
            print(f"⚠ {args.doc}: the file got SHORTER "
                  f"({did['lines_before']} → {did['lines_after']}) — inspect it "
                  f"before committing; `git diff -- {history_path(args.doc).parent}`")
        sys.exit(0)

    if args.check:
        problems = lint(original, args.doc)
        # ⛔ The audit runs as part of --check, not behind its own flag. A guard
        # that has to be remembered is the one that was missing here for five
        # weeks while sixteen stamps went out of the file.
        lost, checked, ever = audit_history(args.doc)
        problems += lost

        # ⛔ AN UNSTAMPED DOC IS NOT A BROKEN DOC ([DEC-054], Cenay 2026-08-25).
        # This check hunts a CORRUPTED or LOST chain — the 5,556-character blob,
        # the 130 missing stamps. A doc that never had a chain has none to break.
        #
        # ✅ Measured before the rule was written: ported verbatim into the fleet's
        # pre-commit hooks, this check would have blocked commits touching **37
        # tracked docs across 6 repos** — README.md, ARCHITECTURE.md, CHANGELOG.md,
        # QUICK_START.md, the brand docs. Every one of the 37 failed with this same
        # message, and NOT ONE was a corruption or a loss. The selector
        # `^docs/[A-Z_-]+\.md$` names fran-dash's curated stamped set by coincidence
        # of naming; elsewhere it sweeps up ordinary documentation.
        # ★ A guard that fires on healthy work is how you learn to bypass guards.
        #
        # ⛔ THE HOLE THIS MUST NOT OPEN: forgiving a stamp that was just DELETED,
        # the exact loss this tool exists to catch.
        #
        # ★ WHAT ACTUALLY CLOSES IT IS `lost`, NOT `not ever`. The audit derives
        # `ever` from git and `now` from the doc plus its history file, so ANY
        # committed stamp that disappears from both lands in `lost` — which is not
        # the "no `_Last updated`" message and is never filtered here. The check
        # stays fatal on a deletion whatever this condition says.
        #
        # ⚠️ So `not ever` is BELT-AND-BRACES, and saying otherwise would be a
        # false rationale sitting in the file that future readers trust. An earlier
        # version of this comment claimed it was load-bearing; `--prove` disproved
        # that by mutating it away and watching every deletion case stay caught.
        # It is kept because it states the intent in the condition itself and would
        # hold if the audit ever regressed — not because anything here needs it.
        # `test-unstamped-doc.py --prove` reports it as NOT COVERED, deliberately.
        never_stamped = not ever and not AUDIT_DATE_RE.search(original)
        if never_stamped:
            problems = [p for p in problems if not p.startswith("no `_Last updated")]

        for p in problems:
            print(f"✗ {args.doc}: {p}")
        # ⚠️ A checker must NAME WHAT IT DID NOT CHECK. Silence has to mean
        # "nothing there", never "I could not look" -- otherwise the tool built
        # to catch a silent loss becomes another way to have one.
        if not checked:
            print(f"⚠ {args.doc}: history audit NOT run (no git repo, or the doc "
                  f"has no commits) — loss of an old stamp cannot be detected here")
        elif not lost:
            print(f"✓ {args.doc}: history audit — all {len(ever)} stamp(s) ever "
                  f"committed are still present")
        if not problems:
            # ⚠️ NAME WHAT WAS NOT CHECKED. "well-formed" would be a lie about a
            # doc with no stamp block at all, and the quiet kind — it reads as a
            # pass on something that was never looked at.
            if never_stamped:
                print(f"✓ {args.doc}: NOT STAMPED and never has been — nothing to "
                      f"check. This is not an error; stamp it with --stamp-file if "
                      f"it should carry traceability.")
            else:
                print(f"✓ {args.doc}: stamp block is well-formed")
        sys.exit(1 if problems else 0)

    new_stamp = args.stamp
    if args.stamp_file:
        new_stamp = (sys.stdin.read() if args.stamp_file == "-"
                     else Path(args.stamp_file).read_text(encoding="utf-8"))
    if new_stamp:
        new_stamp = _close_current(new_stamp.strip())
        if not CURRENT_RE.match(new_stamp):
            sys.exit("error: --stamp must start `_Last updated YYYY-MM-DD HH:MM TZ `"
                     " — the bold `**Last updated:**` variant is retired; the "
                     "one-line snapshot is now `**Snapshot:** ...` and is not a stamp")
    elif not args.convert_only:
        sys.exit("error: pass --stamp/--stamp-file, or --convert-only")

    try:
        pre, current, priors, post, _, repairs = parse_doc(original)
    except NoStampError:
        # A doc being stamped for the first time (fresh from /init-project, or one
        # a session has only now materially rewritten). Insert below the H1.
        if not new_stamp:
            sys.exit(f"error: {args.doc} has no stamp yet and nothing to convert")
        lines = original.split("\n")
        at = next((i + 1 for i, l in enumerate(lines) if l.startswith("# ")), 0)
        while at < len(lines) and lines[at].strip() == "":
            at += 1
        seeded = "\n".join(lines[:at] + [new_stamp, ""] + lines[at:])
        if not args.dry_run:
            args.doc.write_text(seeded, encoding="utf-8")
        print(f"{'would write' if args.dry_run else 'wrote'} {args.doc}: "
              "first stamp inserted, no priors")
        return
    except StampError as e:
        sys.exit(f"error: {args.doc}: {e}")

    old_priors = list(priors)
    if new_stamp:
        # The outgoing current stamp becomes prior #1 -- the `Last updated`
        # -> `Prior:` rewrite is the only text change ever made to a stamp.
        priors = [demote(current)] + priors
        current = new_stamp

    keep, roll = priors[: args.keep], priors[args.keep:]

    hist_path = history_path(args.doc)
    hist_dir = hist_path.parent
    existing_hist = hist_path.read_text(encoding="utf-8") if hist_path.is_file() else None
    other = check_history_owner(existing_hist, hist_path, args.doc)
    if other is not None and roll:
        sys.exit(f"error: {hist_path} already holds the stamp history of {other}, a different "
                 f"document. Refusing to mix {args.doc}'s stamps into it. No files changed.")
    new_hist = merge_history(existing_hist, roll, args.doc.name,
                             _header_pointer(hist_path, args.doc))

    new_doc = "\n".join(pre + [current] + render_fold(keep, _fold_rel(args.doc, hist_path)) + post)

    # Verification (spec section 4): every prior that existed before this run must
    # appear exactly once across {parent, history}. Move, never delete.
    # ⛔ SUPERSET, ruled by Cenay 2026-08-25 ([DEC-053]). This check used to demand
    # each prior appear EXACTLY ONCE across {doc, history} — a DISJOINT model, where
    # a stamp lives in the fold or in history but never both. `restore_history()`
    # has always assumed the opposite (it writes every stamp git has ever seen,
    # fold included). Two functions, two answers, one file: after a `--restore`,
    # `--convert-only` refused every folded prior as a duplicate and reported
    # "0 prior(s) would be lost, 3 duplicated" — literally true, and unreadable as
    # the blocker it was. The doc could then never be reshaped again, which is how
    # a stale fold pointer became unfixable in /mnt/k/Code/System.
    #
    # ★ The two failures worth catching survive, and one gets STRONGER:
    #   1. LOSS — a prior present before this run is now nowhere. Unchanged.
    #   2. DURABILITY — a prior being rolled OUT of the fold must land in history.
    #      New. The old check could not state this: "exactly once somewhere" is
    #      satisfied by a prior that stayed in the doc and never reached history.
    #   3. DUPLICATION WITHIN ONE SURFACE — still a bug. Only the CROSS-surface
    #      copy is legalized, because that is the one the superset model creates.
    # ⚠️ Presence is tested VERBATIM FIRST, then by timestamp on a stamp-shaped
    # line. The fallback is required, not a convenience: `--restore` dedupes on
    # (date, transcript) keeping the RICHEST wording, so history routinely holds
    # a fuller text of the same record than the fold does. An exact-text-only
    # test calls that a loss and refuses — trading one wedge for another.
    # ⛔ The fallback goes through `stamp_dates`, which requires the
    # `_Last updated`/`_Prior:` prefix — a timestamp in ordinary prose is not a
    # stamp and must never be read as one ([DEC-265]).
    # ★ This keys PRESENCE on the record, never on the text. Text preservation is
    # a separate promise, kept by restore_history's refuse-to-shrink and by
    # check-append-only.py — the guards actually built for it.
    def recorded(prior, text):
        if not text:
            return False
        if prior in text:
            return True
        m = AUDIT_DATE_RE.search(prior)
        return bool(m) and m.group(1).strip() in stamp_dates(text)

    haystack = new_doc + (new_hist or "")
    missing = [p for p in old_priors if not recorded(p, haystack)]
    not_durable = [p for p in roll if not recorded(p, new_hist or "")]
    # ⛔ Duplication stays an EXACT-TEXT count, deliberately. It is the one term
    # here that can only ever fire on a real defect, and a timestamp count would
    # inherit the prose-collision above and start refusing healthy docs.
    dupes = [p for p in old_priors
             if new_doc.count(p) > 1 or (new_hist or "").count(p) > 1]
    if missing or not_durable or dupes:
        sys.exit(
            f"error: refusing to write — {len(missing)} prior(s) would be lost, "
            f"{len(not_durable)} rolled out of the fold without reaching "
            f"{hist_path}, {len(dupes)} duplicated within a single file. "
            f"No files changed.")

    if args.dry_run:
        print(f"--- {args.doc} (current + {len(keep)} folded) ---")
        print("\n".join(new_doc.split("\n")[: len(pre) + 1 + len(render_fold(keep, _fold_rel(args.doc, hist_path)))]))
        print(f"\n--- {hist_path} ({len(roll)} rolled down) ---")
        print("\n".join((new_hist or "").split("\n")[:12]))
    else:
        if roll or new_hist != existing_hist:
            hist_dir.mkdir(parents=True, exist_ok=True)
            hist_path.write_text(new_hist, encoding="utf-8")  # history first, always
        args.doc.write_text(new_doc, encoding="utf-8")

    verb = "would write" if args.dry_run else "wrote"
    print(f"{verb} {args.doc}: current + {len(keep)} folded, {len(roll)} rolled to "
          f"{hist_path}" + (f" · {len(repairs)} delimiter repair(s)" if repairs else ""))


if __name__ == "__main__":
    main()
