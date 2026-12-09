"""Logging for the API, MCP server and core code (standard library `logging`).

Every line carries the request id and the session id of the request that produced it, plus the
file, line and function that wrote it, so a log line leads straight back to the code:

  2026-12-09 13:02:11.482 INFO  [rid=a1b2c3d4 sid=4f9e0c1d] api.py:71 _handle() | POST /sessions/4f9e0c1d/save -> 403 in 2.1 ms ...

Levels: INFO = one line per request plus the decisions (parser used, agent rounds, approvals, saves).
DEBUG = the detail behind them (request bodies, requirements, search terms, every candidate verdict).
WARNING = refused or failed requests (4xx) and fallbacks. ERROR = unexpected exceptions, with traceback.

Configure with environment variables:
  LOG_LEVEL=DEBUG|INFO|WARNING   (default INFO)
  LOG_FILE=path                  (optional: also append to this file)
Secrets are never logged: the API key is not passed to any log call, and bodies are cut to LOG_BODY_CHARS.
Logs go to stderr, so the MCP server's stdout stays clean for JSON-RPC.
"""
import contextvars
import logging
import os
import sys

ROOT = "hiresense"
_rid = contextvars.ContextVar("rid", default="-")
_sid = contextvars.ContextVar("sid", default="-")
BODY_CHARS = int(os.environ.get("LOG_BODY_CHARS", "600"))

# Without setup() (tests, library use) the package stays quiet instead of printing via logging's last resort.
logging.getLogger(ROOT).addHandler(logging.NullHandler())


class _Context(logging.Filter):
    def filter(self, record):
        record.rid = _rid.get()
        record.sid = _sid.get()
        return True


FORMAT = ("%(asctime)s.%(msecs)03d %(levelname)-5s [rid=%(rid)s sid=%(sid)s] "
          "%(filename)s:%(lineno)d %(funcName)s() | %(message)s")


def setup(level=None):
    """Attach handlers once. Safe to call more than once (the server, the MCP server and scripts all call it)."""
    lg = logging.getLogger(ROOT)
    level = (level or os.environ.get("LOG_LEVEL") or "INFO").upper()
    lg.setLevel(level)
    if any(getattr(h, "_hiresense", False) for h in lg.handlers):
        return lg
    fmt = logging.Formatter(FORMAT, datefmt="%Y-%m-%d %H:%M:%S")
    handlers = [logging.StreamHandler(sys.stderr)]
    if os.environ.get("LOG_FILE"):
        handlers.append(logging.FileHandler(os.environ["LOG_FILE"]))
    for h in handlers:
        h._hiresense = True
        h.setFormatter(fmt)
        h.addFilter(_Context())
        lg.addHandler(h)
    lg.propagate = False
    return lg


def get(name):
    """Logger for a module: log.get(__name__). Records get rid/sid even when setup() was not called."""
    lg = logging.getLogger(name if name.startswith(ROOT) else ROOT + "." + name)
    if not any(isinstance(f, _Context) for f in lg.filters):
        lg.addFilter(_Context())
    return lg


def bind(rid=None, sid=None):
    """Set the request id and/or session id for log lines written by this thread from now on."""
    if rid is not None:
        _rid.set(rid)
    if sid is not None:
        _sid.set(sid)


def current_rid():
    return _rid.get()


def clip(obj, n=None):
    """Short, single-line text for a log line."""
    s = obj if isinstance(obj, str) else repr(obj)
    s = s.replace("\n", "\\n")
    n = n or BODY_CHARS
    return s if len(s) <= n else s[:n] + "...(%d chars)" % len(s)
