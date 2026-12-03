#!/usr/bin/env python3
"""Write docs/tool-reference.md from the operation registry (structural3d.tool.OPS).

  python3 tools/gen_docs.py            # write it
  python3 tools/gen_docs.py --check    # exit 1 when the file on disk is not what the code gives
"""
import json
import os
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(REPO, "src"))
from structural3d import tool  # noqa: E402

PATH = os.path.join(REPO, "docs", "tool-reference.md")


def render():
    out = ["# Tool reference", "",
           "Generated from `structural3d.tool.OPS` by `tools/gen_docs.py`. Do not edit by hand.", "",
           "Call an operation with `tool.call(op, params, root=...)`, `structural3d call OP PARAMS`, or through the",
           "protocol server. The answer's shape, the error kinds, the file rule and the conventions (pixels, metres,",
           "joint names, yaw) are in `help {\"topic\": \"conventions\"}` and in the README.", ""]
    single = len(json.dumps(tool.describe(mode="single")))
    multi = len(json.dumps(tool.describe()))
    out += ["Catalogue size as tool definitions: %d characters for one tool per operation, %d for the single-tool form." % (multi, single), ""]
    for o in tool.OPS.values():
        out += ["## %s" % o["name"], "", o["summary"][0].upper() + o["summary"][1:] + ".", "", o["doc"], ""]
        props = o["schema"]["properties"]
        if not props:
            out += ["No parameters.", ""]
            continue
        req = set(o["schema"].get("required", []))
        out += ["| Parameter | Type | | Meaning |", "|---|---|---|---|"]
        for k, p in props.items():
            t = p.get("type")
            t = " or ".join(t) if isinstance(t, list) else t
            if "enum" in p:
                t += ": " + ", ".join(p["enum"])
            out.append("| `%s` | %s | %s | %s |" % (k, t, "required" if k in req else "", p.get("description", "").replace("|", "\\|")))
        out.append("")
    return "\n".join(out)


def main(argv):
    text = render()
    if "--check" in argv:
        try:
            with open(PATH, encoding="utf-8") as fh:
                same = fh.read() == text
        except OSError:
            same = False
        print("docs/tool-reference.md is %s" % ("current" if same else "OUT OF DATE: run tools/gen_docs.py"))
        return 0 if same else 1
    os.makedirs(os.path.dirname(PATH), exist_ok=True)
    with open(PATH, "w", encoding="utf-8") as fh:
        fh.write(text)
    print("wrote", os.path.relpath(PATH, REPO))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
