#!/usr/bin/env python3
"""Deployment-literal gate.

Portability rule 1 of SEED_SPEC.md: there is no person, persona, host path, incident
number, incident date or model id anywhere in the shipped tree. This gate is the
mechanical half of that rule. It is deliberately dumb: a few regex classes, a hashed
word list, a list of roots, and a short list of places where a class is allowed because
that place IS the adapter for it (a chat-bot adapter may name its vendor).

Why the names are hashed: a public denylist that spells out the prototype's people and
side-systems would itself be the leak the rule exists to prevent. The shipped list in
tools/literal_gate_names.sha256 holds sha256[:16] of lowercase word tokens; the scan
tokenizes every line and compares hashes. One entry is a sentinel that only the
self-test plants, so the positive control never has to contain a real name. A short word
is recoverable from its hash by trying a dictionary, so a PUBLIC tree ships the sentinel
only; the real words stay in a plaintext file outside the repository (--names-file, or
the environment variable STRUCTURAL3D_RELEASE_NAMES), which the release check requires.

Exit status: 0 = green (no hits), 1 = red (hits printed as path:line: class 'match'),
2 = the gate itself is broken (self-test did not go red on every class).

Usage:
  python3 tools/literal_gate.py                 # scan the tree
  python3 tools/literal_gate.py --self-test     # plant the positive control, require RED
  python3 tools/literal_gate.py --json          # machine-readable hits
  python3 tools/literal_gate.py --names-file F  # extra plaintext words (kept OUTSIDE the repo)

CI runs --self-test first, then the scan. A green scan without a red self-test is
meaningless: the control proves the gate can still see.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SELF = "tools/literal_gate.py"
NAMES_FILE = "tools/literal_gate_names.sha256"
# sha256[:16] of the sentinel word. The word itself lives only in the positive-control
# fixture (a skipped directory), so this file never has to spell it.
SENTINEL_HASH = "81dcedb58adf7618"

# Directories never scanned. The fixtures dir holds the positive control and must
# stay out of the normal scan, otherwise the tree is red by construction.
SKIP_DIRS = {".git", "__pycache__", "build", "dist", "out", "tests/gate_fixtures"}

# File extensions scanned. Everything textual that ships; binaries are skipped.
TEXT_EXT = {".ex", ".exs", ".eex", ".heex", ".md", ".yml", ".yaml", ".json", ".toml",
            ".sh", ".py", ".txt", ".cfg", ".conf", ".env", ".example", ".container",
            ".service", ".socket", ".volume", ".network", ".sha256", ""}

WORD = re.compile(r"[a-z][a-z0-9]*")

# A regex class = (name, compiled regex, roots it applies to or None for all,
# allowed path prefixes). "Allowed" prefixes are places where the class is permitted.
REGEX_CLASSES = [
    # Chat-bot vendors are allowed only inside their own adapter and its docs, and in
    # the two documents that may say the adapter exists.
    # Bounded on non-identifier characters, not \b: `telegram_operator` must trip too.
    ("channel-vendor",
     re.compile(r"(?<![a-z0-9_])(telegram)(?![a-z0-9])", re.I),
     None, (SELF,)),
    # Host paths of ANY developer machine. Never valid in a shipped tree.
    ("host-path",
     re.compile(r"(/run/media/|/workspaces?/|/home/[a-z0-9_-]+/|/basedir\b|~/\.[a-z0-9_-]+-workshop)"),
     None, (SELF,)),
    # Paths and commands of the deployment the code was developed in (container mounts, the
    # install prefix inside an image, a container runtime driven from outside). Added at the
    # release review: the host-path class above missed every one of these in the synced text.
    ("deployment-path",
     re.compile(r"(?<![\w.])(/data/[a-z]|/app/lib/|/opt/[a-z0-9_-]+-venv\b|podman\b)"),
     None, (SELF,)),
    # Incident bookkeeping: tracker numbers and incident dates in code and config.
    # Rationale lives in docs/DESIGN-RATIONALE.md as generalized paragraphs, never as
    # "number (date)". Code roots only, so a CHANGELOG may carry dates.
    ("tracker-number",
     # a quoted "#000" is a colour, not a tracker number
     re.compile(r"(?<![\w&\"'])#\d{3,4}\b"),
     ("src/", "tests/", "examples/", "tools/"), ()),
    ("incident-date",
     re.compile(r"\b20[2-9]\d-[01]\d-[0-3]\d\b"),
     # the protocol server and its test name protocol REVISIONS, which are dates by design
     ("src/", "tests/", "examples/", "tools/"), ("src/structural3d/mcp_stdio.py", "tests/test_mcp.py")),
    # Labels of the development sessions that wrote or measured something: a word-and-hyphen name ending in a day as
    # MMDD or DDMM (`s8-1129`, `3d-integration-1125`, `layout-frontier-2711`). A plain range of numbers (`300-1200`) is not one. The same diary metadata as a date, in another spelling. A
    # fixture directory named after its day with an underscore (`scene_1125`) is a path, not a label.
    ("session-label",
     re.compile(r"(?<![\w/.-])(?=[0-9]*[a-z])[a-z0-9]+(?:-[a-z0-9]+)*-(?:1[0-2][0-3]\d|[0-3]\d1[0-2])(?![\w-])", re.I),
     ("src/", "tests/", "examples/", "tools/"), (SELF,)),
    # Model ids. The seed chooses models by ROLE from what an install has; a literal
    # model id belongs only in a vendor wire's own tests or in the user's crane.yaml.
    ("model-id",
     re.compile(r"(?<![a-z0-9_])(claude-[a-z]+-\d|gpt-\d|gemma\d*|qwen\d*|llama-?\d|nomic-embed|pickscore)(?![a-z0-9])", re.I),
     ("src/", "examples/", "tools/"), (SELF,)),
]


def load_hashes(extra_names_file: str | None):
    hashes = set()
    path = os.path.join(REPO, NAMES_FILE)
    if os.path.exists(path):
        with open(path, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line and not line.startswith("#"):
                    hashes.add(line)
    if extra_names_file:
        with open(extra_names_file, encoding="utf-8") as fh:
            for line in fh:
                w = line.strip().lower()
                if w and not w.startswith("#"):
                    hashes.add(hashlib.sha256(w.encode()).hexdigest()[:16])
    return hashes


def iter_files(root: str):
    for dirpath, dirnames, filenames in os.walk(root):
        rel_dir = os.path.relpath(dirpath, root)
        rel_dir = "" if rel_dir == "." else rel_dir
        keep = []
        for d in dirnames:
            rel = os.path.join(rel_dir, d) if rel_dir else d
            if d in SKIP_DIRS or rel in SKIP_DIRS or d.endswith(".egg-info"):      # a build's leftovers are not shipped text
                continue
            keep.append(d)
        dirnames[:] = keep
        for fn in filenames:
            if fn == ".git":  # a worktree's `gitdir:` pointer file; not part of the tree
                continue
            if os.path.splitext(fn)[1] not in TEXT_EXT:
                continue
            yield os.path.join(rel_dir, fn) if rel_dir else fn


#: the files whose whole point is to name the copyright holder: there, and only there, the holder's own name is
#: attribution, not a leak (RELEASE-CHECKLIST.md: "anything about the owner beyond attribution")
ATTRIBUTION_FILES = ("LICENSE", "CITATION.cff")
_HOLDER = re.compile(r"^\s*Copyright \(c\) \d{4}(?:-\d{4})? (.+?)\s*$", re.M)


def holder_words(root: str) -> set[str]:
    """The lowercase word tokens of the copyright holder named on LICENSE's `Copyright (c) YEAR NAME` line."""
    try:
        with open(os.path.join(root, "LICENSE"), "r", encoding="utf-8", errors="replace") as fh:
            m = _HOLDER.search(fh.read())
    except OSError:
        return set()
    return set(WORD.findall(m.group(1).lower())) if m else set()


def scan(root: str, hashes: set[str]):
    hits = []
    holder = holder_words(root)
    for rel in iter_files(root):
        path = os.path.join(root, rel)
        try:
            with open(path, "r", encoding="utf-8", errors="replace") as fh:
                lines = fh.readlines()
        except OSError:
            continue
        for i, line in enumerate(lines, 1):
            # hashed-name class: every lowercase word token, all files except the list itself
            if rel != NAMES_FILE:
                for tok in WORD.findall(line.lower()):
                    if rel in ATTRIBUTION_FILES and tok in holder:
                        continue
                    if hashlib.sha256(tok.encode()).hexdigest()[:16] in hashes:
                        hits.append({"path": rel, "line": i, "class": "deployment-name", "match": tok})
            for cname, rx, roots, allowed in REGEX_CLASSES:
                if roots and not any(rel.startswith(r) for r in roots):
                    continue
                if any(rel.startswith(a) for a in allowed):
                    continue
                for m in rx.finditer(line):
                    hits.append({"path": rel, "line": i, "class": cname, "match": m.group(0)})
    return hits


ALL_CLASSES = {"deployment-name"} | {c[0] for c in REGEX_CLASSES}


def self_test(hashes: set[str]) -> bool:
    """Plant the positive control into a throwaway tree and require RED on every class."""
    control = os.path.join(REPO, "tests", "gate_fixtures", "positive_control.ex.txt")
    if not os.path.exists(control):
        print("self-test: positive control missing at tests/gate_fixtures/positive_control.ex.txt",
              file=sys.stderr)
        return False
    if SENTINEL_HASH not in hashes:
        print(f"self-test: the sentinel hash is missing from {NAMES_FILE}", file=sys.stderr)
        return False
    tmp = tempfile.mkdtemp(prefix="literal-gate-")
    try:
        os.makedirs(os.path.join(tmp, "src", "pkg"))
        shutil.copy(control, os.path.join(tmp, "src", "pkg", "planted.py"))
        # the attribution exemption: the sentinel named as copyright holder is NOT a hit in LICENSE, and still IS one
        # in the planted module (the same word, outside an attribution file)
        with open(control, "r", encoding="utf-8") as fh:
            sentinel = next((t for t in WORD.findall(fh.read().lower())
                             if hashlib.sha256(t.encode()).hexdigest()[:16] == SENTINEL_HASH), None)
        if sentinel is None:
            print("self-test: the positive control does not contain the sentinel word", file=sys.stderr)
            return False
        with open(os.path.join(tmp, "LICENSE"), "w", encoding="utf-8") as fh:
            fh.write("MIT License\n\nCopyright (c) 2026 %s Holder\n" % sentinel)
        with open(os.path.join(tmp, "CITATION.cff"), "w", encoding="utf-8") as fh:
            fh.write("authors:\n  - given-names: %s\n" % sentinel)
        hits = scan(tmp, hashes)
        if any(h["path"] in ATTRIBUTION_FILES and h["class"] == "deployment-name" for h in hits):
            print("self-test: the copyright holder's own name was flagged in an attribution file", file=sys.stderr)
            return False
        classes = {h["class"] for h in hits}
        missing = ALL_CLASSES - classes
        if missing:
            print(f"self-test: control did NOT trip these classes: {sorted(missing)}", file=sys.stderr)
            return False
        print(f"self-test: RED on the planted control as required "
              f"({len(hits)} hits across {len(classes)} classes)")
        return True
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--root", default=REPO)
    ap.add_argument("--names-file", default=os.environ.get("STRUCTURAL3D_RELEASE_NAMES"),
                    help="extra plaintext words, one per line; keep it outside the repo "
                         "(default: the environment variable STRUCTURAL3D_RELEASE_NAMES)")
    args = ap.parse_args()

    hashes = load_hashes(args.names_file)
    if args.self_test:
        return 0 if self_test(hashes) else 2

    hits = scan(args.root, hashes)
    if args.json:
        print(json.dumps(hits, indent=1))
    else:
        for h in hits:
            print(f"{h['path']}:{h['line']}: {h['class']} '{h['match']}'")
        print(f"literal-gate: {'RED' if hits else 'GREEN'} ({len(hits)} hits)")
    return 1 if hits else 0


if __name__ == "__main__":
    sys.exit(main())
