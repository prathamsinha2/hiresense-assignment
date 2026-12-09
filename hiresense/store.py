"""SQLite persistence: sessions, traces, LLM cache, idempotency, shortlists.

Why SQLite: stdlib, zero setup, survives restarts (state must persist between
human actions) and gives atomic idempotency keys. Postgres is the production
answer, covered in the scale design.
"""
import json
import sqlite3
import time
import uuid

from . import log

L = log.get(__name__)

SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions(id TEXT PRIMARY KEY, state TEXT, created REAL);
CREATE TABLE IF NOT EXISTS traces(session_id TEXT, seq INTEGER, ts REAL, action TEXT,
  input TEXT, output TEXT, decision TEXT, tokens INTEGER, cost REAL, seconds REAL);
CREATE TABLE IF NOT EXISTS llm_cache(key TEXT PRIMARY KEY, value TEXT);
CREATE TABLE IF NOT EXISTS idempotency(key TEXT PRIMARY KEY, response TEXT);
CREATE TABLE IF NOT EXISTS shortlists(session_id TEXT, saved REAL, payload TEXT);
"""



class StorePort:
    """The only persistence surface the Service uses. SQLite implements it here; a Postgres
    implementation only has to provide these methods, so no other module changes (see the
    10M-profile design in ENGINEERING_NOTE.md). Methods: new_session, get_state, set_state, trace,
    get_traces, cache_get, cache_set, idem_get, idem_set, save_shortlist, get_shortlist."""


class Store(StorePort):
    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False)
        self.db.executescript(SCHEMA)

    # sessions
    def new_session(self, state):
        sid = uuid.uuid4().hex[:12]
        self.db.execute("INSERT INTO sessions VALUES(?,?,?)", (sid, json.dumps(state), time.time()))
        self.db.commit()
        return sid

    def get_state(self, sid):
        r = self.db.execute("SELECT state FROM sessions WHERE id=?", (sid,)).fetchone()
        return json.loads(r[0]) if r else None

    def set_state(self, sid, state):
        self.db.execute("UPDATE sessions SET state=? WHERE id=?", (json.dumps(state), sid))
        self.db.commit()

    # traces: actions, inputs, outputs, decisions, tokens, cost, timing. Never chain-of-thought.
    def trace(self, sid, action, inp=None, out=None, decision=None, tokens=0, cost=0.0, seconds=0.0):
        seq = self.db.execute("SELECT COALESCE(MAX(seq),0)+1 FROM traces WHERE session_id=?", (sid,)).fetchone()[0]
        self.db.execute("INSERT INTO traces VALUES(?,?,?,?,?,?,?,?,?,?)",
                        (sid, seq, time.time(), action, json.dumps(inp), json.dumps(out),
                         decision, tokens, cost, seconds))
        self.db.commit()
        L.debug("trace #%d %s | %s", seq, action, decision or "-")

    def get_traces(self, sid):
        rows = self.db.execute("SELECT seq,ts,action,input,output,decision,tokens,cost,seconds "
                               "FROM traces WHERE session_id=? ORDER BY seq", (sid,)).fetchall()
        return [{"seq": r[0], "ts": r[1], "action": r[2], "input": json.loads(r[3]),
                 "output": json.loads(r[4]), "decision": r[5], "tokens": r[6],
                 "cost": r[7], "seconds": r[8]} for r in rows]

    # llm cache
    def cache_get(self, key):
        r = self.db.execute("SELECT value FROM llm_cache WHERE key=?", (key,)).fetchone()
        return r[0] if r else None

    def cache_set(self, key, value):
        self.db.execute("INSERT OR REPLACE INTO llm_cache VALUES(?,?)", (key, value))
        self.db.commit()

    # idempotency
    def idem_get(self, key):
        r = self.db.execute("SELECT response FROM idempotency WHERE key=?", (key,)).fetchone()
        return json.loads(r[0]) if r else None

    def idem_set(self, key, response):
        self.db.execute("INSERT OR IGNORE INTO idempotency VALUES(?,?)", (key, json.dumps(response)))
        self.db.commit()

    # shortlists
    def save_shortlist(self, sid, payload):
        self.db.execute("INSERT INTO shortlists VALUES(?,?,?)", (sid, time.time(), json.dumps(payload)))
        self.db.commit()

    def get_shortlist(self, sid):
        r = self.db.execute("SELECT payload FROM shortlists WHERE session_id=? ORDER BY saved DESC LIMIT 1",
                            (sid,)).fetchone()
        return json.loads(r[0]) if r else None
