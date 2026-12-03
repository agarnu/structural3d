#!/usr/bin/env python3
"""Is this tree ready to be published? Every release blocker that a command can check, in one place.

  python3 tools/release_ready.py --names-file PATH      # PATH: the maintainer's private names list
  STRUCTURAL3D_RELEASE_NAMES=PATH python3 tools/release_ready.py

Exit 0 only when every checkable item passes. It never says "ready" on its own: the items it
cannot check are printed every time as MANUAL, and RELEASE-CHECKLIST.md is where the owner signs
them off. Without the private names file the private-name scan has not run, and that counts as a
failure, not as a pass.
"""
import argparse
import os
import re
import subprocess
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLACEHOLDER = "[OWNER-NAME]"

MANUAL = [
    "small open-weight models operated the tool from its own `help`, through MCP stdio and the command line, "
    "and the result is recorded (RELEASE-CHECKLIST.md, 'The library's own v1 list')",
    "every licence in THIRD-PARTY-NOTICES.md and optional-components.json re-read at its source",
    "every entry of docs/references.md checked against the published source",
    "a human read of every shipped file for anything about the owner beyond attribution (the gate only counts patterns)",
    "the first public commit is a fresh history under the owner's public identity (DEVELOPMENT.md, 'Flipping the direction')",
]


def _run(*args):
    return subprocess.run([sys.executable] + list(args), capture_output=True, text=True, cwd=REPO)


def checks(names_file):
    out = []

    for name in ("LICENSE", "CITATION.cff"):
        with open(os.path.join(REPO, name), encoding="utf-8") as fh:
            text = fh.read()
        out.append(("%s names its copyright holder" % name, PLACEHOLDER not in text,
                    "replace %s with the owner's public name" % PLACEHOLDER))

    r = _run("tools/literal_gate.py", "--self-test")
    out.append(("the literal gate can still see (self-test RED on its control)", r.returncode == 0, (r.stdout + r.stderr).strip()[-300:]))
    args = ["tools/literal_gate.py"] + (["--names-file", names_file] if names_file else [])
    r = _run(*args)
    hits = [l for l in r.stdout.splitlines() if l and not l.startswith("literal-gate:")]
    out.append(("the literal gate is green", r.returncode == 0, "%d hit(s), e.g. %s" % (len(hits), "; ".join(hits[:3]))))
    out.append(("the private names list was scanned", bool(names_file) and os.path.isfile(names_file),
                "pass --names-file or set STRUCTURAL3D_RELEASE_NAMES"))

    sys.path.insert(0, os.path.join(REPO, "src"))
    try:
        from structural3d import scene_mesh
        gen = scene_mesh.GENERATOR
    except Exception as e:      # noqa: BLE001: reported, not raised
        gen = "unreadable: %s" % e
    out.append(("mesh files name this library as their generator", gen.startswith("structural3d") and not re.search(r"priv/|\d{4}\b", gen),
                "scene_mesh.GENERATOR is %r: it is written into every GLB, OBJ and MTL a user exports" % gen))

    r = _run("tools/gen_docs.py", "--check")
    out.append(("docs/tool-reference.md matches the code", r.returncode == 0, r.stdout.strip()[-200:]))

    with open(os.path.join(REPO, "pyproject.toml"), encoding="utf-8") as fh:
        py = fh.read()
    out.append(("pyproject.toml grants the licence", 'license = { text = "MIT" }' in py, "set the licence field"))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--names-file", default=os.environ.get("STRUCTURAL3D_RELEASE_NAMES"))
    a = ap.parse_args(argv)
    results = checks(a.names_file)
    for what, ok, why in results:
        print("%s  %s%s" % ("PASS" if ok else "FAIL", what, "" if ok else "\n      " + why))
    for m in MANUAL:
        print("MANUAL  " + m)
    failed = sum(1 for _, ok, _ in results if not ok)
    print("release-ready: %s (%d of %d checkable items fail; %d manual items)" % (
        "NO" if failed else "checkable items pass", failed, len(results), len(MANUAL)))
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
