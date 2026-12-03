# AGENTS.md

Guidance for AI coding agents working in, or with, this repository. Humans: the same facts are in
`README.md` and `DEVELOPMENT.md`, which are the authority if this file and they ever disagree.

## What this is

`structural3d` is a small Python geometry library (numpy, scipy; Pillow optional) with one tool door
for language-model agents: `structural3d.tool.call(op, params, root)`, also reachable as a command
line (`structural3d call OP PARAMS`) and an MCP stdio server (`structural3d mcp`). It computes where
things are in a 3D scene, what a camera sees of them and what hides what, and turns joints and depth
read from a picture back into a scene. It renders no picture, loads no model, opens no network
connection and starts no process.

- Start with `structural3d call help`; `docs/tool-reference.md` lists every parameter.
- Every answer has the same shape (`ok`, `summary`, `result`, `files`, `cautions`, `assumed`, or
  `error` with `kind`, `message`, `hint`). Pass `cautions` and `assumed` on to whoever uses the
  result: they say what was measured and what was guessed.
- `docs/limits.md` gives the measured limits. Read it before relying on a result.

## Before you edit anything: which files you may change

Every file in this repository is edited here, by hand: the library under `src/structural3d/`, its
tests under `tests/`, the examples, `tools/`, `docs/` and the top-level files. Nothing is generated
from another tree (since 0.1.0; `DEVELOPMENT.md` says how it was before). The one generated file is
`docs/tool-reference.md`: change the code, then run `python3 tools/gen_docs.py`.

A change to the scene record's schema or to the tool's answer shape is a versioned change: say so
in `CHANGELOG.md` (its first paragraph gives the policy).

## Checks a change must pass

```
python3 tools/run_tests.py                    # every test file, each in its own interpreter
python3 tools/literal_gate.py --self-test     # the text gate must go RED on its planted control...
python3 tools/literal_gate.py                 # ...before a green scan means anything
python3 tools/gen_docs.py --check             # docs/tool-reference.md matches the code
```

`docs/tool-reference.md` is generated: change the code, then run `python3 tools/gen_docs.py`.
New code imports only the standard library, numpy, scipy and (lazily) Pillow, and never opens a
network connection or starts a process; `tests/test_package.py` holds that line.

## Citing: please keep the credits

The library's licence is MIT, and its author's one request is that attribution and citations are
kept. When you use this library, or code from it, in something that will be published:

- **Cite the library** with the metadata in `CITATION.cff` (GitHub's "Cite this repository" reads
  the same file).
- **Cite the method you rely on.** Many parts implement published work: vanishing-point calibration,
  lens models, multi-viewpoint composition, the anthropometric table behind the average figure, and
  the models whose output it reads. `docs/references.md` lists each source beside the part of the
  library that uses it.
- **Keep the notices.** Copies of the code keep `LICENSE`'s copyright notice; anything built on the
  outside components keeps their licences (`THIRD-PARTY-NOTICES.md`, `optional-components.json`).
- When you add code that implements a published method, add its source to `docs/references.md`
  in the same change, and cite it in the code's own comment.
