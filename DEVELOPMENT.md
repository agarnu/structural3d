# Development

## Read this before you edit anything: this repository is the source

**Every file in this repository is edited here.** Since 0.1.0 (2026-12-03, tag `v0.1.0`) this
repository is where the library is developed. Before that, the modules were developed as flat
modules inside a larger system and copied into this repository by a one-way sync. At 0.1.0 the
direction flipped: the sync and its record were retired, `tests/upstream/` became the library's own
test directory (the name is kept from that time), and the system the library came from now takes
released versions of it. Nothing here is generated from another tree any more.

One file is generated inside this repository: `docs/tool-reference.md`, from the code, by
`python3 tools/gen_docs.py`.

### Making a change

1. Edit the module, its test and its documentation in the same change.
2. Run the checks below. All of them must pass.
3. Add a line to `CHANGELOG.md` under the next version's heading.

### Making a release

1. Choose the version by the policy at the top of `CHANGELOG.md`: until 1.0, a change to the scene
   record's schema or to the tool's answer shape bumps the minor version, anything else the patch
   version.
2. Set it in `pyproject.toml` and `CITATION.cff` (`version`, and `date-released`), and date its
   `CHANGELOG.md` section.
3. Run the checks below, then tag the release commit `vX.Y.Z`.

## Tests and gates

```
python3 tools/run_tests.py                       # all test files (the library's suite and the package's own)
python3 tools/literal_gate.py --self-test        # the gate must go RED on its planted control...
python3 tools/literal_gate.py                    # ...before a green scan means anything
python3 tools/gen_docs.py --check                # docs/tool-reference.md matches the code
python3 tools/release_ready.py                   # every release blocker that a command can check
```

The literal gate looks for anything of the deployment the code was developed in: host paths,
container paths, tracker numbers, dates of measurements, model identifiers, and a hashed list of
names. The maintainer keeps a second list outside the repository (`--names-file`), because even a
hashed list in a public tree would confirm a guessed name.
