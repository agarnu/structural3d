#!/usr/bin/env python3
"""Run the test files of this repository, each in its own isolated interpreter, several at a time.

  python3 tools/run_tests.py                 # everything under tests/
  python3 tools/run_tests.py upstream        # only tests/upstream/
  python3 tools/run_tests.py --json out.json # also write {file: {ran, ok, seconds}}

Each file is a unittest script run as `python -I file` (isolated mode: no PYTHONPATH, no user
site), from the repository root. A file passes when it exits 0 and prints unittest's OK line.
Exit status 1 when any file fails.
"""
import concurrent.futures
import json
import os
import re
import subprocess
import sys
import time

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def run(path):
    t = time.time()
    env = dict(os.environ)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        env.setdefault(v, "1")
    r = subprocess.run([sys.executable, "-I", path], capture_output=True, text=True, cwd=REPO, env=env)
    text = r.stdout + r.stderr
    m = re.search(r"^Ran (\d+) tests? in", text, re.M)
    ok = r.returncode == 0 and re.search(r"^OK\b", text, re.M) is not None
    tail = "" if ok else "\n".join(text.strip().split("\n")[-25:])
    return {"file": os.path.relpath(path, REPO), "ran": int(m.group(1)) if m else 0, "ok": ok,
            "seconds": round(time.time() - t, 1), "tail": tail}


def main(argv):
    out_json = None
    if "--json" in argv:
        i = argv.index("--json")
        out_json = argv[i + 1]
        argv = argv[:i] + argv[i + 2:]
    only = argv[0] if argv else None
    files = []
    for dirpath, _d, names in os.walk(os.path.join(REPO, "tests")):
        for n in sorted(names):
            if n.endswith("_test.py") or (n.startswith("test_") and n.endswith(".py")):
                p = os.path.join(dirpath, n)
                if only is None or only in os.path.relpath(p, REPO):
                    files.append(p)
    files.sort()
    with concurrent.futures.ThreadPoolExecutor(max_workers=int(os.environ.get("TEST_JOBS", "4"))) as pool:
        results = list(pool.map(run, files))
    for r in results:
        print("%-52s %4d tests  %6.1fs  %s" % (r["file"], r["ran"], r["seconds"], "ok" if r["ok"] else "FAILED"))
        if r["tail"]:
            print(r["tail"])
    bad = [r for r in results if not r["ok"]]
    print("%d files, %d tests, %d file(s) failed" % (len(results), sum(r["ran"] for r in results), len(bad)))
    if out_json:
        with open(out_json, "w") as fh:
            json.dump({r["file"]: {"ran": r["ran"], "ok": r["ok"], "seconds": r["seconds"]} for r in results}, fh, indent=1)
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
