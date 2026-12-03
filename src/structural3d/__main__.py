"""Command line: `python -m structural3d ...` (installed also as `structural3d ...`).

  structural3d ops                               the operation names
  structural3d describe [--mode multi|single] [--format generic|openai|mcp]
                                                 tool definitions for a harness's catalogue
  structural3d call OP [PARAMS] [--root DIR]     run one operation; PARAMS is a JSON object, `@file`, or `-` for stdin
  structural3d mcp [--root DIR] [--mode ...]     serve the Model Context Protocol on stdin/stdout
  structural3d selftest                          a short end-to-end check of this installation

Options may stand anywhere on the line. `call` always prints one JSON object: exit status 0 when the
answer is ok, 1 when it is an error, 2 when the command line itself could not be read.
"""
import json
import sys


def _definitions(mode, fmt, prefix):
    from . import tool
    defs = tool.describe(mode=mode, prefix=prefix)
    if fmt == "openai":
        return [{"type": "function", "function": {"name": d["name"], "description": d["description"], "parameters": d["input_schema"]}} for d in defs]
    if fmt == "mcp":
        return [{"name": d["name"], "description": d["description"], "inputSchema": d["input_schema"]} for d in defs]
    return defs


def selftest():
    """Exercise the door end to end in a temporary root; returns the list of failures."""
    import os
    import tempfile
    from . import tool
    bad = []
    with tempfile.TemporaryDirectory(prefix="structural3d-selftest-") as root:
        def run(op, params, want_ok=True):
            a = tool.call(op, params, root=root)
            if a["ok"] != want_ok:
                bad.append("%s: %s" % (op, a.get("error") or "unexpectedly ok"))
            return a
        run("versions", {})
        view = run("figure_view", {"pose": "wave", "yaw": 150, "pitch": 5, "save_scene": "scene.json", "save_record": "plan.json"})
        if view["ok"]:
            fig = view["result"]["elements"][0]
            if fig["figure"]["facing"] != "away from the viewer":
                bad.append("figure_view: a figure seen from yaw 150 should face away, got %r" % fig["figure"]["facing"])
            back = run("picture_to_scene", {"size": [832, 1216], "people": [{"keypoints": fig["keypoints"]}]})
            if back["ok"] and back["result"]["figures"][0]["off_joints_heads"] > 0.1:
                bad.append("picture_to_scene: the fitted figure is %s head off its own joints" % back["result"]["figures"][0]["off_joints_heads"])
            score = run("adherence", {"plan": "plan.json", "found": fig["keypoints"]})
            if score["ok"] and score["result"]["placed"] != score["result"]["compared"]:
                bad.append("adherence: a plan does not match itself")
            mesh = run("figure_mesh", {"scene": "scene.json"})
            if mesh["ok"] and not os.path.getsize(os.path.join(root, mesh["files"][0]["path"])):
                bad.append("figure_mesh: an empty file")
        run("scene_project", {"scene": "scene.json"})
        run("figure_view", {"pose": "wave", "png": "../outside.png"}, want_ok=False)
    return bad


_VALUE_OPTIONS = ("--root", "--mode", "--prefix", "--format")
_FLAG_OPTIONS = ("--pretty",)
_USAGE = {
    "call": "structural3d call OP [PARAMS] [--root DIR] [--pretty]   (PARAMS: a JSON object, @file, or - for stdin)",
    "describe": "structural3d describe [--mode multi|single] [--format generic|openai|mcp] [--prefix P]",
    "mcp": "structural3d mcp [--root DIR] [--mode multi|single] [--prefix P]",
}


def _split(argv):
    """(options, positionals): the options may stand anywhere, before, between or after the positionals."""
    opts, pos, i = {}, [], 0
    while i < len(argv):
        a = argv[i]
        name, eq, value = a.partition("=")
        if name in _VALUE_OPTIONS:
            if not eq:
                i += 1
                if i >= len(argv):
                    raise ValueError("%s needs a value" % name)
                value = argv[i]
            opts[name[2:]] = value
        elif a in _FLAG_OPTIONS:
            opts[a[2:]] = True
        elif a.startswith("--") and a != "--":
            raise ValueError("no option %s" % name)
        else:
            pos.append(a)
        i += 1
    return opts, pos


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    cmds = ("ops", "describe", "call", "mcp", "selftest")
    try:
        opts, pos = _split(argv)
        if not pos or pos[0] in ("-h", "help") or "-h" in pos:
            print(__doc__)
            return 0 if pos else 2
        cmd, rest = pos[0], pos[1:]
        if cmd not in cmds:
            raise ValueError("no command %r (commands: %s)" % (cmd, ", ".join(cmds)))
        if opts.get("mode", "multi") not in ("multi", "single"):
            raise ValueError("--mode is multi or single")
        if opts.get("format", "generic") not in ("generic", "openai", "mcp"):
            raise ValueError("--format is generic, openai or mcp")
        if cmd == "call" and not (1 <= len(rest) <= 2):
            raise ValueError("call takes an operation and at most one PARAMS argument, got %d argument(s); "
                             "quote the JSON as ONE shell argument" % len(rest))
    except ValueError as e:
        cmd = next((a for a in argv if a in cmds), None)
        usage = _USAGE.get(cmd, "structural3d ops | describe | call OP [PARAMS] | mcp | selftest   (structural3d -h)")
        if cmd == "call":           # a caller that reads JSON gets JSON, whatever went wrong
            from . import tool
            print(json.dumps({"ok": False, "op": None, "version": tool._version(),
                              "error": {"kind": "bad_params", "message": "command line: %s" % e, "hint": "usage: " + usage}}))
        else:
            sys.stderr.write("structural3d: %s\nusage: %s\n" % (e, usage))
        return 2
    from . import tool
    mode, prefix = opts.get("mode", "multi"), opts.get("prefix", "s3d_")
    if cmd == "ops":
        print("\n".join("%-18s %s" % (o["name"], o["summary"]) for o in tool.OPS.values()))
        return 0
    if cmd == "describe":
        print(json.dumps(_definitions(mode, opts.get("format", "generic"), prefix), indent=1))
        return 0
    if cmd == "mcp":
        from . import mcp_stdio
        mcp_stdio.serve(root=opts.get("root"), mode=mode, prefix=prefix)
        return 0
    if cmd == "selftest":
        bad = selftest()
        for b in bad:
            print("FAIL", b)
        print("selftest: %s" % ("ok" if not bad else "%d failure(s)" % len(bad)))
        return 1 if bad else 0
    op, text = rest[0], (rest[1] if len(rest) > 1 else "{}")
    try:
        if text == "-":
            text = sys.stdin.read()
        elif text.startswith("@"):
            with open(text[1:], encoding="utf-8") as fh:
                text = fh.read()
        params = json.loads(text)
    except (OSError, ValueError) as e:
        why = tool.json_error(text, e) if isinstance(e, json.JSONDecodeError) else str(e)
        answer = {"ok": False, "op": op, "version": tool._version(),
                  "error": {"kind": "bad_params", "message": "the parameters are not a JSON object: %s" % why,
                            "hint": "fix the JSON there and send the same call again; usage: " + _USAGE["call"]}}
    else:
        answer = tool.call(op, params, root=opts.get("root"))
        if len(rest) == 1 and not answer["ok"] and answer["error"]["kind"] == "bad_params":
            answer["error"]["hint"] = _no_params_hint() + " " + answer["error"].get("hint", "")
    print(json.dumps(answer, indent=1 if opts.get("pretty") else None))
    return 0 if answer["ok"] else 1


def _no_params_hint():
    """What to say when `call OP` came with no PARAMS argument and the operation wanted some."""
    waiting = False
    try:
        import select
        if not sys.stdin.isatty():
            # readable is not enough (/dev/null is readable at EOF): there must be text. The call is over,
            # so consuming it here costs nothing.
            waiting = bool(select.select([sys.stdin], [], [], 0)[0]) and bool(sys.stdin.read(65536).strip())
    except (OSError, ValueError, AttributeError):
        pass
    if waiting:
        return ("No PARAMS argument was given, so the call ran with {}; JSON is waiting on stdin but is only read "
                "when PARAMS is -, as in: structural3d call OP - .")
    return ("No PARAMS argument was given, so the call ran with {}; give the parameters as ONE JSON argument, "
            "@file, or - to read them from stdin.")


if __name__ == "__main__":
    sys.exit(main())
