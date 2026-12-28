"""Local JSON HTTP API (stdlib only). For demos/dashboard; not production-hardened.

Endpoints: GET /health, GET /modules, POST /rag/query {query, documents?},
POST /agent/step {observation, goal, actions}. Binds localhost by default.
No auth — do not expose publicly without a reverse proxy and auth.
"""
from __future__ import annotations
import json
import pkgutil
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import agi_core
from .hybrid_retrieval import HybridRetriever
from .tracing import Tracer

class App:
    def __init__(self):
        self.retriever = HybridRetriever(); self.tracer = Tracer()
    def handle(self, method: str, path: str, body: dict | None) -> tuple[int, dict]:
        body = body or {}
        if method == "GET" and path == "/health":
            return 200, {"status": "ok", "version": agi_core.__version__}
        if method == "GET" and path == "/modules":
            modules = sorted(m.name for m in
                             pkgutil.iter_modules(agi_core.__path__))
            return 200, {"modules": modules}
        if method == "POST" and path == "/documents":
            doc_id = self.retriever.add(str(body.get("text", "")), doc_id=body.get("id"))
            return 201, {"id": doc_id}
        if method == "POST" and path == "/rag/query":
            hits = self.retriever.search(str(body.get("query", "")), k=int(body.get("k", 5)))
            return 200, {"hits": hits}
        if method == "GET" and path == "/trace/summary":
            return 200, self.tracer.summary()
        return 404, {"error": "not found"}

def make_handler(app: App) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def _reply(self, method: str) -> None:
            length = int(self.headers.get("Content-Length") or 0)
            raw = self.rfile.read(length) if length else b"{}"
            try: body = json.loads(raw or b"{}")
            except json.JSONDecodeError: body = {}
            status, payload = app.handle(method, self.path.split("?")[0], body)
            data = json.dumps(payload).encode()
            self.send_response(status); self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers(); self.wfile.write(data)
        def do_GET(self) -> None: self._reply("GET")
        def do_POST(self) -> None: self._reply("POST")
        def log_message(self, *args: Any) -> None: pass
    return Handler

def serve(host: str = "127.0.0.1", port: int = 8765) -> None:
    ThreadingHTTPServer((host, port), make_handler(App())).serve_forever()
