"""Logging: one line per request with request id and status, DEBUG detail, warnings on 4xx, traceback on 500."""
import json
import logging
import os
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from hiresense import log  # noqa: E402
from hiresense.api import make_handler  # noqa: E402
from hiresense.config import Settings  # noqa: E402
from hiresense.service import Service  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..")
BRIEF = json.load(open(os.path.join(ROOT, "data", "briefs.json")))[0]["text"]


class TestRequestLogging(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        s = Settings()
        s.api_key = ""
        s.semantic = False
        s.db_path = os.path.join(tempfile.mkdtemp(), "t.db")
        s.profiles_path = os.path.join(ROOT, "data", "profiles.json")
        cls.sv = Service(s)
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), make_handler(cls.sv))
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()

    def call(self, method, path, body=None, headers=None):
        req = urllib.request.Request("http://127.0.0.1:%d%s" % (self.port, path),
                                     data=json.dumps(body).encode() if body is not None else None,
                                     method=method, headers=dict({"Content-Type": "application/json"}, **(headers or {})))
        try:
            with urllib.request.urlopen(req) as r:
                return r.status, json.load(r), r.headers
        except urllib.error.HTTPError as e:
            return e.code, json.load(e), e.headers

    def test_request_lines_ids_and_levels(self):
        with self.assertLogs("hiresense", level="DEBUG") as cap:
            code, out, h = self.call("POST", "/sessions", {"brief_text": BRIEF}, {"X-Request-Id": "req-test-1"})
            sid = out["session_id"]
            self.call("POST", "/sessions/%s/run" % sid)
            code403, _, _ = self.call("POST", "/sessions/%s/save" % sid)
        self.assertEqual((code, code403), (201, 403))
        self.assertEqual(h["X-Request-Id"], "req-test-1")  # caller's id is echoed back
        recs = cap.records
        info = [r.getMessage() for r in recs if r.levelno == logging.INFO]
        self.assertTrue(any("POST /sessions -> 201" in m for m in info))
        self.assertTrue(any("agent run finished" in m for m in info))
        warn = [r.getMessage() for r in recs if r.levelno == logging.WARNING]
        self.assertTrue(any("-> 403" in m and "ApprovalRequired" in m for m in warn))
        dbg = [r.getMessage() for r in recs if r.levelno == logging.DEBUG]
        self.assertTrue(any(m.startswith("assessed P") for m in dbg))  # per-candidate verdicts at DEBUG
        # every line carries the request id and session id of the request that caused it
        start = [r for r in recs if "POST /sessions -> 201" in r.getMessage()][0]
        self.assertEqual((start.rid, start.sid), ("req-test-1", sid))
        run = [r for r in recs if "agent run finished" in r.getMessage()][0]
        self.assertEqual(run.sid, sid)
        self.assertNotEqual(run.rid, "req-test-1")  # a new id was generated for the second request

    def test_unexpected_error_is_500_with_traceback(self):
        orig = self.sv.view
        self.sv.view = lambda sid: 1 / 0
        try:
            with self.assertLogs("hiresense", level="ERROR") as cap:
                code, out, h = self.call("GET", "/sessions/abc123")
        finally:
            self.sv.view = orig
        self.assertEqual(code, 500)
        self.assertEqual(out["request_id"], h["X-Request-Id"])  # the id in the body finds the log line
        self.assertTrue(any(r.exc_info and r.exc_info[0] is ZeroDivisionError for r in cap.records))

    def test_setup_is_idempotent_and_quiet_by_default(self):
        lg = logging.getLogger("hiresense")
        before = list(lg.handlers)
        try:
            log.setup("INFO")
            log.setup("INFO")
            self.assertEqual(sum(getattr(h, "_hiresense", False) for h in lg.handlers), 1)
        finally:
            lg.handlers = before
            lg.propagate = True
            lg.setLevel(logging.NOTSET)

    def test_clip_cuts_long_bodies(self):
        self.assertTrue(log.clip("x" * 5000, 100).endswith("...(5000 chars)"))
        self.assertEqual(log.clip("a\nb"), "a\\nb")


if __name__ == "__main__":
    unittest.main()
