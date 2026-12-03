"""The MCP stdio server (structural3d.mcp_stdio): both eras of the protocol, over a real pipe.

Run as `python3 -I tests/test_mcp.py` from the repository root. The shapes asserted here are the ones
the specification's revisions give (2026-07-28 for the stateless era; 2025-06-18 for the handshake).
"""
import io
import json
import os
import subprocess
import sys
import tempfile
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
sys.path.insert(0, os.path.join(ROOT, "src"))
from structural3d import mcp_stdio, tool  # noqa: E402

META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientCapabilities": {}}


def req(i, method, params=None, modern=False):
    p = dict(params or {})
    if modern:
        p["_meta"] = dict(META)
    return {"jsonrpc": "2.0", "id": i, "method": method, "params": p}


class Stateless(unittest.TestCase):

    def test_discover(self):
        r = mcp_stdio.handle(req(1, "server/discover", modern=True))["result"]
        self.assertEqual(r["resultType"], "complete")
        self.assertEqual(r["supportedVersions"], ["2026-07-28"])
        self.assertEqual(r["capabilities"], {"tools": {}})
        self.assertEqual(r["_meta"]["io.modelcontextprotocol/serverInfo"]["name"], "structural3d")
        self.assertIn("ttlMs", r)
        self.assertEqual(r["cacheScope"], "public")

    def test_no_handshake_is_needed(self):
        r = mcp_stdio.handle(req(1, "tools/call", {"name": "s3d_figure_poses", "arguments": {"pose": "bow"}}, modern=True))["result"]
        self.assertEqual((r["resultType"], r["isError"]), ("complete", False))
        self.assertEqual(r["content"][0]["type"], "text")
        self.assertTrue(r["structuredContent"]["ok"])

    def test_an_unsupported_version_names_the_supported_ones(self):
        m = req(1, "tools/list")
        m["params"]["_meta"] = {"io.modelcontextprotocol/protocolVersion": "1999-01-01", "io.modelcontextprotocol/clientCapabilities": {}}
        e = mcp_stdio.handle(m)["error"]
        self.assertEqual(e["code"], -32022)
        self.assertEqual(e["data"], {"supported": ["2026-07-28"], "requested": "1999-01-01"})

    def test_missing_capabilities_is_invalid_params(self):
        m = req(1, "tools/list")
        m["params"]["_meta"] = {"io.modelcontextprotocol/protocolVersion": "2026-07-28"}
        self.assertEqual(mcp_stdio.handle(m)["error"]["code"], -32602)

    def test_tools_list(self):
        r = mcp_stdio.handle(req(1, "tools/list", modern=True))["result"]
        self.assertEqual([t["name"] for t in r["tools"]], ["s3d_" + n for n in tool.OPS])
        self.assertTrue(all(set(t) == {"name", "description", "inputSchema"} for t in r["tools"]))


class Handshake(unittest.TestCase):

    def test_initialize_negotiates(self):
        r = mcp_stdio.handle(req(1, "initialize", {"protocolVersion": "2025-06-18", "capabilities": {}}))["result"]
        self.assertEqual(r["protocolVersion"], "2025-06-18")
        self.assertEqual(r["serverInfo"]["name"], "structural3d")
        r = mcp_stdio.handle(req(1, "initialize", {"protocolVersion": "2031-01-01", "capabilities": {}}))["result"]
        self.assertEqual(r["protocolVersion"], mcp_stdio.LEGACY[0])

    def test_a_notification_gets_no_reply(self):
        self.assertIsNone(mcp_stdio.handle({"jsonrpc": "2.0", "method": "notifications/initialized"}))

    def test_legacy_results_carry_no_result_type(self):
        r = mcp_stdio.handle(req(1, "tools/list"))["result"]
        self.assertEqual(set(r), {"tools"})

    def test_a_tool_s_failure_is_inside_the_result(self):
        r = mcp_stdio.handle(req(1, "tools/call", {"name": "s3d_figure_view", "arguments": {"pose": "zzz"}}))["result"]
        self.assertTrue(r["isError"])
        self.assertIn("bad_params", r["content"][0]["text"])
        self.assertIn("hint", r["content"][0]["text"])

    def test_an_unknown_tool_and_an_unknown_method_are_protocol_errors(self):
        self.assertEqual(mcp_stdio.handle(req(1, "tools/call", {"name": "nope"}))["error"]["code"], -32602)
        self.assertEqual(mcp_stdio.handle(req(1, "resources/list"))["error"]["code"], -32601)

    def test_single_mode(self):
        r = mcp_stdio.handle(req(1, "tools/list"), mode="single")["result"]
        self.assertEqual(len(r["tools"]), 1)
        c = mcp_stdio.handle(req(2, "tools/call", {"name": r["tools"][0]["name"], "arguments": {"op": "versions"}}), mode="single")["result"]
        self.assertFalse(c["isError"])

    def test_cautions_reach_the_text_a_model_reads(self):
        a = tool.call("figure_view", {"pose": "wave", "yaw": 150})
        kp = a["result"]["elements"][0]["keypoints"]
        r = mcp_stdio.handle(req(1, "tools/call", {"name": "s3d_picture_to_scene", "arguments": {"size": [832, 1216], "people": [{"keypoints": kp}],
                                                                                              "save_scene": "x.json"}}),
                             root=tempfile.mkdtemp(prefix="s3d-mcp-"))["result"]
        self.assertIn("assumed:", r["content"][0]["text"])


class Pipe(unittest.TestCase):

    def test_serve_survives_garbage_and_answers_in_order(self):
        lines = ["this is not json", json.dumps([1, 2]), json.dumps(req(7, "ping")), "",
                 json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
                 json.dumps(req(8, "tools/call", {"name": "s3d_versions", "arguments": {}}))]
        out = io.StringIO()
        mcp_stdio.serve(stdin=io.StringIO("\n".join(lines) + "\n"), stdout=out)
        replies = [json.loads(x) for x in out.getvalue().strip().split("\n")]
        self.assertEqual([r.get("id") for r in replies], [None, None, 7, 8])
        self.assertEqual([("error" in r) for r in replies], [True, True, False, False])
        self.assertEqual(replies[0]["error"]["code"], -32700)

    def test_a_real_process(self):
        root = tempfile.mkdtemp(prefix="s3d-mcp-")
        code = "import sys; sys.path.insert(0, %r); from structural3d.__main__ import main; sys.exit(main(['mcp', '--root', %r]))" % (
            os.path.join(ROOT, "src"), root)
        feed = "\n".join(json.dumps(m) for m in (
            req(1, "server/discover", modern=True),
            req(2, "tools/call", {"name": "s3d_figure_view", "arguments": {"pose": "wave", "save_scene": "s.json"}}, modern=True))) + "\n"
        r = subprocess.run([sys.executable, "-I", "-c", code], input=feed, capture_output=True, text=True, timeout=120)
        self.assertEqual(r.returncode, 0, r.stderr)
        replies = [json.loads(x) for x in r.stdout.strip().split("\n")]
        self.assertEqual(len(replies), 2)
        self.assertFalse(replies[1]["result"]["isError"])
        self.assertTrue(os.path.isfile(os.path.join(root, "s.json")))
        self.assertEqual(r.stdout.count("\n"), 2, "nothing but protocol lines on stdout")


if __name__ == "__main__":
    unittest.main(verbosity=1)
