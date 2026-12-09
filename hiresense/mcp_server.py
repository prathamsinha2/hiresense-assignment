"""Minimal MCP server over stdio (JSON-RPC 2.0, newline-delimited).

Tools: search_profiles, read_profile, save_shortlist.
Why hand-rolled: the protocol surface needed is three methods (initialize,
tools/list, tools/call), it adds no dependency, and it is easy to test with
an independent client (scripts/mcp_client_demo.py). The official `mcp` SDK is
a drop-in alternative; the tools call the same Service either way.

save_shortlist refuses unless the session's shortlist was approved by a
human through the HTTP API: the model can ask to save, never force it.
Run: python3 -m hiresense.mcp_server
"""
import json
import sys

from . import log
from .service import ApprovalRequired, NotFound, Service

L = log.get(__name__)

TOOLS = [
    {"name": "search_profiles",
     "description": "Search candidate profiles. Returns ids, scores and matched skills.",
     "inputSchema": {"type": "object", "properties": {
         "terms": {"type": "array", "items": {"type": "string"}},
         "city": {"type": "string"}, "min_years": {"type": "integer"},
         "max_years": {"type": "integer"}, "k": {"type": "integer"}}, "required": ["terms"]}},
    {"name": "read_profile",
     "description": "Read one profile by id (injection-sanitised).",
     "inputSchema": {"type": "object", "properties": {"id": {"type": "string"}}, "required": ["id"]}},
    {"name": "save_shortlist",
     "description": "Save a session's shortlist. Fails unless a human approved it.",
     "inputSchema": {"type": "object", "properties": {"session_id": {"type": "string"}}, "required": ["session_id"]}},
]


def call_tool(svc, name, args):
    if name == "search_profiles":
        return svc.search_profiles(args["terms"], args.get("city"), args.get("min_years"),
                                   args.get("max_years"), min(int(args.get("k", 20)), 50))
    if name == "read_profile":
        return svc.read_profile(args["id"])
    if name == "save_shortlist":
        return svc.save_shortlist(args["session_id"])
    raise KeyError("unknown tool " + name)


def handle(svc, msg):
    mid, method = msg.get("id"), msg.get("method")
    log.bind(rid="mcp-%s" % mid if mid is not None else "mcp")
    L.debug("JSON-RPC %s id=%s params=%s", method, mid, log.clip(msg.get("params")))
    if method == "initialize":
        return {"jsonrpc": "2.0", "id": mid, "result": {
            "protocolVersion": "2024-11-05", "capabilities": {"tools": {}},
            "serverInfo": {"name": "hiresense", "version": "0.1"}}}
    if method == "tools/list":
        return {"jsonrpc": "2.0", "id": mid, "result": {"tools": TOOLS}}
    if method == "tools/call":
        p = msg.get("params", {})
        try:
            out = call_tool(svc, p["name"], p.get("arguments", {}))
            L.info("tool %s ok", p["name"])
            return {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": json.dumps(out)}], "isError": False}}
        except (ApprovalRequired, NotFound, KeyError, ValueError, TypeError) as e:
            L.warning("tool %s refused: %s: %s", p.get("name"), type(e).__name__, e)
            return {"jsonrpc": "2.0", "id": mid, "result": {
                "content": [{"type": "text", "text": "%s: %s" % (type(e).__name__, e)}], "isError": True}}
    if mid is None:
        return None  # notification, e.g. notifications/initialized
    return {"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": "method not found"}}


def main():
    log.setup()  # logs go to stderr; stdout carries only JSON-RPC
    svc = Service()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            resp = handle(svc, json.loads(line))
        except json.JSONDecodeError:
            resp = {"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": "parse error"}}
        if resp is not None:
            sys.stdout.write(json.dumps(resp) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    main()
