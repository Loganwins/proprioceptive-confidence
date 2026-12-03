"""A tiny fake model server for tests: speaks Ollama's /api/chat and /api/tags
and OpenAI's /v1/chat/completions and /v1/models, with scripted token probabilities.

    with FakeModelServer(answers={"capital": [("Paris", 0.98)]}) as srv:
        client = ConfidenceClient(api="ollama", base_url=srv.url)
"""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Dict, List, Optional, Sequence, Tuple

Script = Sequence[Tuple[str, float]]


class FakeModelServer:
    def __init__(
        self,
        answers: Optional[Dict[str, Script]] = None,
        default: Script = (("OK", 0.99),),
        models: Sequence[str] = ("llama3.2", "qwen3:4b"),
        logprobs: bool = True,
    ) -> None:
        self.answers = dict(answers or {})
        self.default = list(default)
        self.models = list(models)
        self.logprobs = logprobs
        self.requests: List[dict] = []
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    @property
    def url(self) -> str:
        assert self._httpd is not None, "server not started"
        host, port = self._httpd.server_address[:2]
        return f"http://{host}:{port}"

    def script_for(self, prompt: str) -> List[Tuple[str, float]]:
        low = prompt.lower()
        for key, script in self.answers.items():
            if key.lower() in low:
                return list(script)
        return list(self.default)

    def _entries(self, script: Script) -> List[dict]:
        out = []
        for tok, p in script:
            lp = math.log(max(p, 1e-12))
            out.append({"token": tok, "logprob": lp, "bytes": list(tok.encode()),
                        "top_logprobs": [{"token": tok, "logprob": lp, "bytes": list(tok.encode())}]})
        return out

    def start(self) -> "FakeModelServer":
        server = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):  # silence
                pass

            def _send(self, code: int, obj: dict) -> None:
                body = json.dumps(obj).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self):
                if self.path == "/api/tags":
                    return self._send(200, {"models": [{"name": m, "model": m} for m in server.models]})
                if self.path == "/v1/models":
                    return self._send(200, {"object": "list", "data": [{"id": m, "object": "model"} for m in server.models]})
                return self._send(404, {"error": "not found"})

            def do_POST(self):
                length = int(self.headers.get("Content-Length") or 0)
                req = json.loads(self.rfile.read(length) or b"{}")
                server.requests.append({"path": self.path, "body": req})
                msgs = req.get("messages") or []
                prompt = msgs[-1]["content"] if msgs else req.get("prompt", "")
                script = server.script_for(prompt)
                text = "".join(t for t, _ in script)
                entries = server._entries(script) if (server.logprobs and req.get("logprobs")) else None
                if self.path == "/api/chat":
                    out = {"model": req.get("model"), "message": {"role": "assistant", "content": text}, "done": True}
                    if entries is not None:
                        out["logprobs"] = entries
                    return self._send(200, out)
                if self.path in ("/v1/chat/completions", "/chat/completions"):
                    choice = {"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}
                    if entries is not None:
                        choice["logprobs"] = {"content": entries}
                    return self._send(200, {"id": "cmpl-test", "object": "chat.completion", "model": req.get("model"), "choices": [choice]})
                return self._send(404, {"error": "not found"})

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None

    def __enter__(self) -> "FakeModelServer":
        return self.start()

    def __exit__(self, *exc) -> None:
        self.stop()
