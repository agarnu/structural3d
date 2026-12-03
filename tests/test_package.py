"""The package as a whole: what it may import, and what it must not do.

Run as `python3 -I tests/test_package.py` from the repository root.
"""
import ast
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
sys.path.insert(0, os.path.join(ROOT, "tools"))
import structural3d  # noqa: E402

#: the package wherever it is: this source tree, or an installation (then the tests of the tree itself are skipped)
PKG = os.path.dirname(os.path.abspath(structural3d.__file__))
SRC = os.path.dirname(PKG)
IN_TREE = os.path.isfile(os.path.join(ROOT, "tools", "literal_gate.py"))

ALLOWED = {"numpy", "scipy", "PIL", "structural3d"}
#: modules a library that "opens no network connection and starts no process" has no business importing
FORBIDDEN = {"socket", "ssl", "http", "urllib", "requests", "ftplib", "smtplib", "subprocess", "ctypes", "multiprocessing",
             "pickle", "marshal", "shelve"}


def sources():
    for dirpath, _d, names in os.walk(PKG):
        for n in sorted(names):
            if n.endswith(".py"):
                path = os.path.join(dirpath, n)
                with open(path, encoding="utf-8") as fh:
                    yield os.path.relpath(path, PKG), fh.read()


def flat_or_path(source, name, siblings):
    """What in a module of the package imports a neighbour module flat, or touches sys.path ([] is clean)."""
    bad = []
    for node in ast.walk(ast.parse(source, name)):
        if isinstance(node, ast.Import):
            bad += ["%s:%d flat import of %s" % (name, node.lineno, a.name) for a in node.names
                    if a.name.split(".")[0] in siblings]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and (node.module or "").split(".")[0] in siblings:
            bad.append("%s:%d flat import from %s" % (name, node.lineno, node.module))
        elif isinstance(node, ast.Attribute) and node.attr in ("insert", "append"):
            v = node.value
            if isinstance(v, ast.Attribute) and v.attr == "path" and isinstance(v.value, ast.Name) and v.value.id == "sys":
                bad.append("%s:%d touches sys.path" % (name, node.lineno))
    return bad


def imported(source):
    out = set()
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            out |= {a.name.split(".")[0] for a in node.names}
        elif isinstance(node, ast.ImportFrom) and node.level == 0:
            out.add((node.module or "").split(".")[0])
    return out


class Imports(unittest.TestCase):

    def test_only_the_standard_library_numpy_scipy_and_pillow(self):
        for name, text in sources():
            foreign = sorted(m for m in imported(text) if m not in ALLOWED and m not in sys.stdlib_module_names)
            self.assertEqual(foreign, [], name)

    def test_no_network_no_process_no_unpickling(self):
        for name, text in sources():
            self.assertEqual(sorted(imported(text) & FORBIDDEN), [], name)

    def test_control_the_scan_sees_a_forbidden_import(self):
        self.assertEqual(imported("import os\nimport urllib.request\nfrom subprocess import run\n") & FORBIDDEN, {"urllib", "subprocess"})

    def test_no_module_imports_a_neighbour_flat_or_touches_sys_path(self):
        siblings = {n[:-3] for n in os.listdir(PKG) if n.endswith(".py")} | {"scene_nd"}
        for name, text in sources():
            if os.sep in name:
                continue
            self.assertEqual(flat_or_path(text, name, siblings), [], name)

    def test_control_the_flat_import_scan_sees_both(self):
        flat = "import sys\nimport scene_record as sr\nsys.path.insert(0, '/x')\nfrom . import scene_nd\n"
        self.assertEqual(len(flat_or_path(flat, "control.py", {"scene_record", "scene_nd"})), 2)

    def test_importing_the_package_loads_nothing_heavy(self):
        code = "import sys; sys.path.insert(0, %r); import structural3d; print(sorted(m for m in ('numpy', 'scipy', 'PIL') if m in sys.modules))" % SRC
        r = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True)
        self.assertEqual(r.stdout.strip(), "[]", r.stderr)

    def test_numpy_arrays_are_loaded_without_pickle(self):
        import numpy as np
        from structural3d import tool
        root = tempfile.mkdtemp(prefix="s3d-pkg-")
        np.save(os.path.join(root, "evil.npy"), np.array([{"a": 1}], dtype=object), allow_pickle=True)
        a = tool.call("picture_surfaces", {"points": "evil.npy"}, root=root)
        self.assertEqual((a["ok"], a["error"]["kind"]), (False, "bad_input"))


class Runs(unittest.TestCase):

    def test_every_example_runs(self):
        out = tempfile.mkdtemp(prefix="s3d-examples-")
        names = sorted(n for n in os.listdir(os.path.join(ROOT, "examples")) if n.endswith(".py"))
        self.assertGreaterEqual(len(names), 10)
        for n in names:
            r = subprocess.run([sys.executable, "-I", os.path.join(ROOT, "examples", n), out], capture_output=True, text=True, timeout=300)
            self.assertEqual(r.returncode, 0, "%s\n%s" % (n, r.stderr[-800:]))
            self.assertTrue(r.stdout.strip(), n)

    def test_the_command_line(self):
        def run(*args, **kw):
            code = "import sys; sys.path.insert(0, %r); from structural3d.__main__ import main; sys.exit(main(%r))" % (SRC, list(args))
            return subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, **kw)
        self.assertEqual(run("selftest").stdout.strip().split("\n")[-1], "selftest: ok")
        ok = run("call", "figure_poses", '{"pose": "bow"}')
        self.assertEqual((ok.returncode, json.loads(ok.stdout)["ok"]), (0, True))
        bad = run("call", "figure_poses", '{"pose": "bowww"}')
        self.assertEqual((bad.returncode, json.loads(bad.stdout)["error"]["kind"]), (1, "bad_params"))
        notjson = run("call", "figure_poses", "{pose")
        self.assertEqual((notjson.returncode, json.loads(notjson.stdout)["error"]["kind"]), (1, "bad_params"))
        piped = run("call", "figure_poses", "-", input='{"pose": "sit"}')
        self.assertTrue(json.loads(piped.stdout)["ok"])
        # options may stand anywhere; a command line that cannot be read is still answered in JSON for `call`
        root = tempfile.mkdtemp(prefix="s3d-cli-")
        for args in (["call", "help", "--root", root, '{"topic": "versions"}'], ["--root", root, "call", "versions"],
                     ["call", "versions", "--root=" + root, "--pretty"]):
            r = run(*args)
            self.assertEqual((r.returncode, json.loads(r.stdout)["ok"]), (0, True), args)
        for args, words in ((["call"], "operation"), (["call", "a", "b", "c"], "ONE shell argument"), (["call", "versions", "--rooot", "x"], "--rooot")):
            r = run(*args)
            self.assertEqual(r.returncode, 2, args)
            e = json.loads(r.stdout)["error"]
            self.assertEqual(e["kind"], "bad_params")
            self.assertIn(words, e["message"])
            self.assertIn("usage: structural3d call", e["hint"])
        for args in (["frob"], ["describe", "--mode", "triple"]):
            r = run(*args)
            self.assertEqual((r.returncode, r.stdout), (2, ""), args)
            self.assertIn("usage:", r.stderr)
        for fmt, key in (("generic", "input_schema"), ("mcp", "inputSchema")):
            defs = json.loads(run("describe", "--format", fmt).stdout)
            self.assertIn(key, defs[0])
        self.assertEqual(json.loads(run("describe", "--format", "openai", "--mode", "single").stdout)[0]["type"], "function")


@unittest.skipUnless(IN_TREE, "needs the source tree")
class Documents(unittest.TestCase):

    def tool(self, name, *args):
        return subprocess.run([sys.executable, os.path.join(ROOT, "tools", name)] + list(args), capture_output=True, text=True, cwd=ROOT)

    def test_the_tool_reference_is_what_the_code_gives(self):
        r = self.tool("gen_docs.py", "--check")
        self.assertEqual(r.returncode, 0, r.stdout)

    def test_every_call_shown_in_the_readme_runs(self):
        import shlex
        from structural3d.__main__ import main
        with open(os.path.join(ROOT, "README.md"), encoding="utf-8") as fh:
            calls = [l.strip() for l in fh if l.startswith("structural3d call ")]
        self.assertGreaterEqual(len(calls), 3)
        root = tempfile.mkdtemp(prefix="s3d-readme-")
        import contextlib
        import io
        for line in calls:
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = main(shlex.split(line)[1:] + ["--root", root])
            self.assertEqual(code, 0, "%s\n%s" % (line, out.getvalue()[:400]))

    def test_the_literal_gate_can_still_see(self):
        r = self.tool("literal_gate.py", "--self-test")
        self.assertEqual(r.returncode, 0, r.stdout + r.stderr)

    def test_nothing_here_names_the_deployment_it_was_developed_in(self):
        """Every file is edited in this repository now: none may carry a host path, a tracker number, a measurement's
        date or a deployment name (tools/literal_gate.py's classes)."""
        r = self.tool("literal_gate.py", "--json")
        self.assertEqual(json.loads(r.stdout), [])


_PUBLIC_TOOL = os.path.join(ROOT, "tools", "make_public_history.py")


@unittest.skipUnless(os.path.exists(_PUBLIC_TOOL), "a development-only tool: not in the public tree")
class PublicHistory(unittest.TestCase):
    """tools/make_public_history.py: one commit, the given identity as author AND committer, no remote."""

    def setUp(self):
        import importlib.util
        spec = importlib.util.spec_from_file_location("make_public_history", _PUBLIC_TOOL)
        self.mph = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(self.mph)

    def _git(self, d, *args):
        return subprocess.run(["git"] + list(args), cwd=d, capture_output=True, text=True).stdout.strip()

    def test_one_commit_under_the_given_identity_and_no_remote(self):
        with tempfile.TemporaryDirectory() as d:
            with open(os.path.join(d, "LICENSE"), "w", encoding="utf-8") as fh:
                fh.write("Copyright (c) 2026 Ana Núñez\n")
            os.makedirs(os.path.join(d, "src"))
            with open(os.path.join(d, "src", "a.py"), "w", encoding="utf-8") as fh:
                fh.write("x = 1\n")
            self.mph.commit_fresh(d, "Ana Núñez", "ana@example.org", "pkg 0.1.0")
            self.assertEqual(self._git(d, "rev-list", "--count", "HEAD"), "1")
            self.assertEqual(self._git(d, "log", "-1", "--format=%an <%ae>|%cn <%ce>"),
                             "Ana Núñez <ana@example.org>|Ana Núñez <ana@example.org>")
            self.assertEqual(self._git(d, "remote"), "")
            self.assertEqual(sorted(self._git(d, "ls-files").split()), ["LICENSE", "src/a.py"])

    def test_the_development_only_files_are_left_out(self):
        self.assertIn("RELEASE-CHECKLIST.md", self.mph.DEV_ONLY)
        self.assertIn("tools/make_public_history.py", self.mph.DEV_ONLY)

    def test_it_refuses_while_a_prerequisite_fails(self):
        # without the private names list the release check cannot pass, so the tool must refuse; and its flip check
        # must agree with the tree (it fails while an UPSTREAM.json is committed; there is none since the flip)
        checks, _name, _email = self.mph.prerequisites(None)
        flipped = [ok for what, ok, _why in checks if what.startswith("the direction is flipped")]
        self.assertEqual(flipped, [not os.path.exists(os.path.join(ROOT, "UPSTREAM.json"))])
        self.assertEqual([ok for what, ok, _w in checks if what == "tools/release_ready.py passes"], [False])


if __name__ == "__main__":
    unittest.main(verbosity=1)
