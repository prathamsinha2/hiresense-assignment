"""HTTP API (standard library only) over the core service.

Why stdlib http.server: nothing to install, so the project runs in minutes.
A production deployment would sit behind FastAPI/ASGI; the handlers are thin
wrappers over Service, so that swap changes no behaviour.
Run: python3 -m hiresense.api  (default port 8000)
"""
import json
import re
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from .service import ApprovalRequired, NotFound, Service

LOCK = threading.Lock()  # SQLite connection is shared; serialise state changes


def make_handler(svc):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, code, obj):
            body = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if not n:
                return {}
            try:
                return json.loads(self.rfile.read(n))
            except json.JSONDecodeError:
                raise ValueError("body is not valid JSON")

        def _handle(self, method):
            idem = self.headers.get("Idempotency-Key")
            try:
                with LOCK:
                    code, out = self._route(method, self.path.split("?")[0].rstrip("/"), idem)
            except NotFound as e:
                code, out = 404, {"error": str(e)}
            except ApprovalRequired as e:
                code, out = 403, {"error": str(e)}
            except (ValueError, KeyError, TypeError) as e:
                code, out = 400, {"error": str(e)}
            self._send(code, out)

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

        def _route(self, method, path, idem):
            if method == "POST" and path == "/sessions":
                return 201, svc.start(self._body()["brief_text"], idem)
            m = re.match(r"^/sessions/([0-9a-f]+)(?:/(\w+)(?:/(\w+))?)?$", path)
            if not m:
                return 404, {"error": "no such route"}
            sid, action, sub = m.groups()
            b = self._body() if method == "POST" else {}
            if method == "GET" and action is None:
                return 200, svc.view(sid)
            if method == "GET" and action == "results":
                return 200, svc.view(sid)["shortlist"] or {}
            if method == "GET" and action == "traces":
                return 200, svc.traces(sid)
            if method == "POST":
                if action == "clarify":
                    return 200, svc.clarify(sid, b["answer"], idem)
                if action == "refine":
                    return 200, svc.propose_change(sid, b["change"])
                if action == "changes" and sub:
                    return 200, svc.decide_change(sid, sub, bool(b["approve"]))
                if action == "run":
                    return 200, svc.run(sid, idem)
                if action == "feedback":
                    return 200, svc.feedback(sid, b["items"])
                if action == "scenarios":
                    return 200, svc.compare_scenarios(sid, b["scenarios"])
                if action in ("approve", "reject"):
                    return 200, svc.decide_shortlist(sid, action == "approve")
                if action == "save":
                    return 200, svc.save_shortlist(sid)
            return 404, {"error": "no such route"}
    return H


def serve(port=8000, svc=None):
    svc = svc or Service()
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(svc))
    return srv


if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    print("HireSense API on http://127.0.0.1:%d" % port)
    serve(port).serve_forever()
