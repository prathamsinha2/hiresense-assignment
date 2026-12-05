"""Independent MCP client: spawns the server as a subprocess and speaks raw
JSON-RPC to it. It imports nothing from hiresense, so it proves the server
works for any client, not just our own code.  Run: python3 scripts/mcp_client_demo.py
"""
import json
import os
import subprocess
import sys

ROOT = os.path.join(os.path.dirname(__file__), "..")


class Client:
    def __init__(self):
        env = dict(os.environ, HIRESENSE_DB=os.path.join(ROOT, "mcp_demo.db"))
        self.p = subprocess.Popen([sys.executable, "-m", "hiresense.mcp_server"], cwd=ROOT, env=env,
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        self.n = 0

    def rpc(self, method, params=None):
        self.n += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}}) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def close(self):
        self.p.stdin.close()
        self.p.wait(timeout=5)


if __name__ == "__main__":
    c = Client()
    print("initialize ->", c.rpc("initialize")["result"]["serverInfo"])
    print("tools:", [t["name"] for t in c.rpc("tools/list")["result"]["tools"]])
    r = c.rpc("tools/call", {"name": "search_profiles", "arguments": {"terms": ["Java", "Kafka"], "city": "Bengaluru", "k": 3}})
    hits = json.loads(r["result"]["content"][0]["text"])
    print("search ->", [(h["id"], h["score"]) for h in hits])
    r = c.rpc("tools/call", {"name": "read_profile", "arguments": {"id": hits[0]["id"]}})
    print("read_profile ->", json.loads(r["result"]["content"][0]["text"])["title"])
    r = c.rpc("tools/call", {"name": "save_shortlist", "arguments": {"session_id": "doesnotexist"}})
    print("save_shortlist (no approval) ->", r["result"]["isError"], r["result"]["content"][0]["text"])
    c.close()
    os.remove(os.path.join(ROOT, "mcp_demo.db"))
