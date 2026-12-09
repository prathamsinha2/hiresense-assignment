"""HTTP API (standard library only) over the core service.

Why stdlib http.server: nothing to install, so the project runs in minutes.
A production deployment would sit behind FastAPI/ASGI; the handlers are thin
wrappers over Service, so that swap changes no behaviour.
Run: python3 -m hiresense.api  (default port 8000). LOG_LEVEL=DEBUG for step-by-step logs.

Logging: every request gets a request id (from an X-Request-Id header, or a new one), returned in the
X-Request-Id response header and printed on every log line the request causes. One INFO line per request
(method, path, status, milliseconds); DEBUG adds the body, the matched route and the response size;
4xx is a WARNING with the reason; an unexpected exception is logged with its traceback and returns 500.
"""
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from . import log
from .service import ApprovalRequired, NotFound, Service

LOCK = threading.Lock()  # SQLite connection is shared; serialise state changes
L = log.get(__name__)
SID_RX = re.compile(r"^/sessions/([0-9a-f]+)")


def make_handler(svc):
    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass  # replaced by the structured lines below

        def _send(self, code, body, rid):
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("X-Request-Id", rid)
            self.end_headers()
            self.wfile.write(body)

        def _body(self):
            raw = self._raw
            if not raw:
                return {}
            try:
                return json.loads(raw)
            except json.JSONDecodeError:
                raise ValueError("body is not valid JSON")

        def _handle(self, method):
            t0 = time.perf_counter()
            rid = (self.headers.get("X-Request-Id") or uuid.uuid4().hex[:8])[:64]
            path = self.path.split("?")[0].rstrip("/")
            m = SID_RX.match(path)
            log.bind(rid=rid, sid=m.group(1) if m else "-")
            idem = self.headers.get("Idempotency-Key")
            n = int(self.headers.get("Content-Length") or 0)
            self._raw = self.rfile.read(n) if n else b""
            L.debug("request received: %s %s from %s, idempotency_key=%s, body=%s",
                    method, path, self.client_address[0], idem or "-",
                    log.clip(self._raw.decode("utf-8", "replace")) if self._raw else "(none)")
            err = None
            try:
                with LOCK:
                    code, out = self._route(method, path, idem)
            except NotFound as e:
                code, out, err = 404, {"error": str(e)}, e
            except ApprovalRequired as e:
                code, out, err = 403, {"error": str(e)}, e
            except (ValueError, KeyError, TypeError) as e:
                msg = "missing field %s" % e if isinstance(e, KeyError) else str(e)
                code, out, err = 400, {"error": msg}, e
            except Exception:
                L.exception("unhandled error on %s %s", method, path)
                code, out = 500, {"error": "internal error", "request_id": rid}
            body = json.dumps(out).encode()
            ms = (time.perf_counter() - t0) * 1000  # logged before sending, so the line exists when the client gets the reply
            status = out.get("status") if isinstance(out, dict) else None
            line = "%s %s -> %d in %.1f ms%s" % (method, path, code, ms, ", status=%s" % status if status else "")
            if code >= 500:
                L.error(line)
            elif code >= 400:
                L.warning("%s, %s: %s", line, type(err).__name__ if err else "NoRoute", out["error"])
            else:
                L.info(line)
            L.debug("response: %d bytes, body=%s", len(body), log.clip(body.decode()))
            self._send(code, body, rid)

        def do_GET(self):
            self._handle("GET")

        def do_POST(self):
            self._handle("POST")

        def _route(self, method, path, idem):
            if method == "POST" and path == "/sessions":
                L.debug("route: POST /sessions -> Service.start")
                out = svc.start(self._body()["brief_text"], idem)
                log.bind(sid=out["session_id"])
                return 201, out
            m = re.match(r"^/sessions/([0-9a-f]+)(?:/(\w+)(?:/(\w+))?)?$", path)
            if not m:
                return 404, {"error": "no such route"}
            sid, action, sub = m.groups()
            b = self._body() if method == "POST" else {}
            L.debug("route: %s action=%s sub=%s", method, action or "(view)", sub or "-")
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
    log.setup()
    svc = svc or Service()
    srv = ThreadingHTTPServer(("127.0.0.1", port), make_handler(svc))
    return srv


if __name__ == "__main__":
    import sys
    port = int(sys.argv[1]) if len(sys.argv) > 1 else 8000
    srv = serve(port)
    print("HireSense API on http://127.0.0.1:%d" % port)
    L.info("listening on http://127.0.0.1:%d (log level %s)", port, log.logging.getLevelName(log.logging.getLogger(log.ROOT).level))
    srv.serve_forever()
