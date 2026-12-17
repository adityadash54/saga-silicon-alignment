#!/usr/bin/env python3
"""Literature chat in the browser: search only, no language model.

A local web page for the same search and the same structured answers as
`stdiag-literature-chat`. The server listens on 127.0.0.1 only, serves one
self-contained page (no files from the internet) and opens the index
read-only.

Usage:
  stdiag-literature-web [--port 8765] [--index PATH] [--model NAME]
  then open http://127.0.0.1:8765/ in a browser; Ctrl-C stops the server.

Endpoints (JSON):
  GET  /                      the page
  GET  /api/info              settings, index counts, indexed papers
  POST /api/ask               {"query", "mode", "k", "max_per_document"}
  POST /api/more              next results for the last question
  GET  /api/export?format=md  the session as Markdown (or format=json)
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

from stdiag.literature import (DEFAULT_MODEL, LiteratureError,
                               LiteratureIndex, OllamaEmbedder)
from stdiag.literature_chat import (DEFAULT_K, DEFAULT_PER_DOC, MAX_K, MODES,
                                    ChatSession, render_json, render_markdown)
from stdiag.paths import LITERATURE_INDEX

HOST = "127.0.0.1"
DEFAULT_PORT = 8765
PAGE = Path(__file__).with_name("literature_web.html")
MAX_BODY = 64 * 1024
MAX_QUERY_CHARS = 2000

Reply = tuple[int, str, bytes, dict[str, str]]


def json_reply(data: dict, status: int = HTTPStatus.OK) -> Reply:
    return (status, "application/json; charset=utf-8",
            json.dumps(data, ensure_ascii=False).encode(), {})


def error(status: int, message: str) -> Reply:
    return json_reply({"error": message}, status)


def allowed_host(host: str | None, port: int) -> bool:
    """Only requests addressed to this machine (blocks DNS rebinding)."""
    return host in {f"{HOST}:{port}", f"localhost:{port}"}


def info(session: ChatSession) -> dict:
    return {"settings": session.settings(), "modes": list(MODES),
            "max_k": MAX_K,
            "papers": [{"title": title, "pages": pages, "passages": chunks}
                       for title, pages, chunks in session.papers()]}


def apply_settings(session: ChatSession, body: dict) -> str | None:
    """Copy mode/k/max_per_document from the request; the problem, if any."""
    mode = body.get("mode", session.mode)
    if mode not in MODES:
        return f"mode must be one of {', '.join(MODES)}"
    numbers = {}
    for name in ("k", "max_per_document"):
        value = body.get(name, getattr(session, name))
        if isinstance(value, bool) or not isinstance(value, int) \
                or not 1 <= value <= MAX_K:
            return f"{name} must be a whole number from 1 to {MAX_K}"
        numbers[name] = value
    session.mode = mode
    session.k = numbers["k"]
    session.max_per_document = numbers["max_per_document"]
    return None


def respond(session: ChatSession, method: str, target: str,
            body: bytes = b"", content_type: str = "") -> Reply:
    """The reply to one request; no sockets, so tests call it directly."""
    url = urllib.parse.urlsplit(target)
    if method == "GET" and url.path in ("/", "/index.html"):
        return (HTTPStatus.OK, "text/html; charset=utf-8", PAGE.read_bytes(),
                {})
    if method == "GET" and url.path == "/api/info":
        return json_reply(info(session))
    if method == "GET" and url.path == "/api/export":
        kind = urllib.parse.parse_qs(url.query).get("format", ["md"])[0]
        if kind not in ("md", "json"):
            return error(HTTPStatus.BAD_REQUEST, "format must be md or json")
        if not session.history:
            return error(HTTPStatus.BAD_REQUEST, "nothing to export yet")
        index_path = str(session.index.path)
        text = (render_json(session.history, index_path) if kind == "json"
                else render_markdown(session.history, index_path))
        mime = "application/json" if kind == "json" else "text/markdown"
        return (HTTPStatus.OK, f"{mime}; charset=utf-8", text.encode(),
                {"Content-Disposition":
                 f'attachment; filename="literature_session.{kind}"'})
    if method == "POST" and url.path in ("/api/ask", "/api/more"):
        # application/json only: a page on another site cannot send this
        # without a CORS preflight, which this server never approves.
        if content_type.split(";")[0].strip() != "application/json":
            return error(HTTPStatus.UNSUPPORTED_MEDIA_TYPE,
                         "send application/json")
        try:
            request = json.loads(body or b"{}")
        except ValueError:
            return error(HTTPStatus.BAD_REQUEST, "body is not JSON")
        if not isinstance(request, dict):
            return error(HTTPStatus.BAD_REQUEST, "body must be a JSON object")
        problem = apply_settings(session, request)
        if problem:
            return error(HTTPStatus.BAD_REQUEST, problem)
        if url.path == "/api/more":
            answer = session.more()
            if answer is None:
                return json_reply({"done": True})
            return json_reply(answer.to_dict())
        query = request.get("query")
        if not isinstance(query, str) or not query.strip():
            return error(HTTPStatus.BAD_REQUEST, "query is empty")
        if len(query) > MAX_QUERY_CHARS:
            return error(HTTPStatus.BAD_REQUEST,
                         f"query is longer than {MAX_QUERY_CHARS} characters")
        return json_reply(session.ask(query).to_dict())
    if url.path in ("/", "/index.html", "/api/info", "/api/export",
                    "/api/ask", "/api/more"):
        return error(HTTPStatus.METHOD_NOT_ALLOWED, "method not allowed")
    return error(HTTPStatus.NOT_FOUND, "not found")


def make_handler(session: ChatSession, port: int):
    class Handler(BaseHTTPRequestHandler):
        server_version = "stdiag-literature-web"

        def _send(self, reply: Reply) -> None:
            status, content_type, payload, headers = reply
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(payload)))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy",
                             "default-src 'self'; style-src 'unsafe-inline'; "
                             "script-src 'unsafe-inline'")
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(payload)

        def _handle(self, method: str) -> None:
            if not allowed_host(self.headers.get("Host"), port):
                self._send(error(HTTPStatus.FORBIDDEN, "wrong host"))
                return
            length = int(self.headers.get("Content-Length") or 0)
            if length > MAX_BODY:
                self._send(error(HTTPStatus.REQUEST_ENTITY_TOO_LARGE,
                                 "request too large"))
                return
            body = self.rfile.read(length) if length else b""
            try:
                reply = respond(session, method, self.path, body,
                                self.headers.get("Content-Type", ""))
            except LiteratureError as problem:
                reply = error(HTTPStatus.INTERNAL_SERVER_ERROR, str(problem))
            self._send(reply)

        def do_GET(self) -> None:  # noqa: N802
            self._handle("GET")

        def do_POST(self) -> None:  # noqa: N802
            self._handle("POST")

        def log_request(self, code="-", size="-") -> None:
            if str(code).isdigit() and int(code) >= 400:
                super().log_request(code, size)

    return Handler


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="stdiag-literature-web", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT,
                        help=f"port on {HOST} (default {DEFAULT_PORT})")
    parser.add_argument("--index", type=Path, default=LITERATURE_INDEX,
                        help=f"index file (default {LITERATURE_INDEX})")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Ollama embedding model (default {DEFAULT_MODEL})")
    args = parser.parse_args(argv)
    try:
        index = LiteratureIndex(args.index, readonly=True)
    except LiteratureError as problem:
        sys.exit(f"ERROR: {problem}")
    session = ChatSession(index, OllamaEmbedder(args.model), k=DEFAULT_K,
                          max_per_document=DEFAULT_PER_DOC)
    try:
        server = HTTPServer((HOST, args.port), make_handler(session, args.port))
    except OSError as problem:
        index.close()
        sys.exit(f"ERROR: cannot listen on {HOST}:{args.port} ({problem}); "
                 "try another --port.")
    print(f"Literature chat at http://{HOST}:{args.port}/ "
          "(search only, no language model). Ctrl-C stops it.")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
        index.close()


if __name__ == "__main__":
    main()
