"""structural3d as a Model Context Protocol server over stdio (`python -m structural3d mcp`).

No dependency beyond the standard library: the protocol here is newline-delimited JSON-RPC 2.0 on
stdin and stdout. Both eras of the protocol are answered:

  * the stateless revision (2026-07-28): every request carries its protocol version and the client's
    capabilities in `_meta`; `server/discover` describes the server; there is no handshake;
  * the earlier revisions (2024-11-05 to 2025-11-25): `initialize`, then `notifications/initialized`.

A request is read as stateless when its `_meta` names a protocol version, as legacy otherwise.
Only tools are served. A tool's own failure comes back INSIDE the result with `isError: true`, so
the model can read it and correct itself; a protocol error is reserved for a request this server
cannot route.
"""
import json
import sys

from . import tool

MODERN = ("2026-07-28",)
LEGACY = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")
_PV = "io.modelcontextprotocol/protocolVersion"
_CAPS = "io.modelcontextprotocol/clientCapabilities"
INSTRUCTIONS = ("Structure, not appearance: scenes of placed and posed things, seen through cameras as boxes and joints; "
                "a picture's detected joints and depth turned back into a scene. Call `help` first. Results carry "
                "`cautions` and `assumed`: pass them on. File paths are relative to the server's working root.")


def _info():
    return {"name": "structural3d", "version": tool._version()}


def _tools(mode, prefix):
    return [{"name": t["name"], "description": t["description"], "inputSchema": t["input_schema"]}
            for t in tool.describe(mode=mode, prefix=prefix)]


def _error(code, message, data=None):
    e = {"code": code, "message": message}
    if data is not None:
        e["data"] = data
    return {"error": e}


def handle(msg, root=None, mode="multi", prefix="s3d_"):
    """One JSON-RPC message -> the reply object ({"result"} or {"error"}), or None for a notification."""
    method = msg.get("method")
    params = msg.get("params") or {}
    if "id" not in msg:
        return None                                   # a notification: nothing to answer
    meta = params.get("_meta") or {}
    modern = _PV in meta
    extra = {}
    if modern:
        if meta[_PV] not in MODERN:
            return _error(-32022, "Unsupported protocol version", {"supported": list(MODERN), "requested": meta[_PV]})
        if _CAPS not in meta:
            return _error(-32602, "Invalid params: _meta lacks %s" % _CAPS)
        extra = {"resultType": "complete"}
    if method == "server/discover":
        if not modern:
            return _error(-32602, "Invalid params: _meta lacks %s" % _PV)
        return {"result": dict(extra, supportedVersions=list(MODERN), capabilities={"tools": {}},
                               _meta={"io.modelcontextprotocol/serverInfo": _info()}, instructions=INSTRUCTIONS,
                               ttlMs=3600000, cacheScope="public")}
    if method == "initialize":
        want = params.get("protocolVersion")
        return {"result": {"protocolVersion": want if want in LEGACY else LEGACY[0], "capabilities": {"tools": {}},
                           "serverInfo": _info(), "instructions": INSTRUCTIONS}}
    if method == "ping":
        return {"result": dict(extra)}
    if method == "tools/list":
        res = dict(extra, tools=_tools(mode, prefix))
        if modern:
            res.update(ttlMs=3600000, cacheScope="public")
        return {"result": res}
    if method == "tools/call":
        name = params.get("name")
        known = [t["name"] for t in tool.describe(mode=mode, prefix=prefix)]
        if name not in known:
            return _error(-32602, "Unknown tool: %s" % name, {"tools": known})
        answer = tool.dispatch(name, params.get("arguments") or {}, root=root, prefix=prefix)
        if answer["ok"]:
            text = answer["summary"] or "ok"
            notes = [("caution: " + c) for c in answer["cautions"]] + [("assumed: " + a) for a in answer["assumed"]]
            if notes:
                text += "\n" + "\n".join(notes)
            if answer["files"]:
                text += "\nfiles: " + ", ".join(f["path"] for f in answer["files"])
        else:
            e = answer["error"]
            text = "%s: %s" % (e["kind"], e["message"]) + ("\nhint: " + e["hint"] if e.get("hint") else "")
        return {"result": dict(extra, content=[{"type": "text", "text": text}], structuredContent=answer,
                               isError=not answer["ok"])}
    return _error(-32601, "Method not found: %s" % method)


def serve(root=None, mode="multi", prefix="s3d_", stdin=None, stdout=None):
    stdin, stdout = stdin or sys.stdin, stdout or sys.stdout
    for line in stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            reply, msg = _error(-32700, "Parse error"), {"id": None}
        else:
            if not isinstance(msg, dict):
                reply, msg = _error(-32600, "Invalid Request"), {"id": None}
            else:
                try:
                    reply = handle(msg, root=root, mode=mode, prefix=prefix)
                except Exception as e:      # noqa: BLE001: one bad request must not end the server
                    reply = _error(-32603, "Internal error: %s: %s" % (type(e).__name__, e))
        if reply is None:
            continue
        out = {"jsonrpc": "2.0", "id": msg.get("id")}
        out.update(reply)
        stdout.write(json.dumps(out) + "\n")
        stdout.flush()
