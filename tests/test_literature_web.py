"""Literature chat web server: requests answered without opening a port."""

from __future__ import annotations

import io
import json
import re

import pytest

from stdiag import literature_web as web
from stdiag.literature_chat import MARK_START
from tests.test_literature import library  # noqa: F401
from tests.test_literature_chat import session  # noqa: F401

JSON = "application/json"


def call(session, method, target, body=None, content_type=JSON):  # noqa: F811
    raw = b"" if body is None else json.dumps(body).encode()
    status, mime, payload, headers = web.respond(session, method, target, raw,
                                                 content_type)
    data = json.loads(payload) if mime.startswith(JSON) else payload
    return status, data, headers


def test_page_is_self_contained_and_never_uses_inner_html(session):  # noqa: F811
    status, page, _ = call(session, "GET", "/")
    text = page.decode()
    assert status == 200 and "<title>Literature search</title>" in text
    assert not re.search(r"""(src|href)=["']https?:""", text)
    assert "innerHTML" not in text


def test_info_lists_settings_and_papers(session):  # noqa: F811
    status, data, _ = call(session, "GET", "/api/info")
    assert status == 200 and data["modes"] == ["hybrid", "bm25", "dense"]
    assert data["settings"]["papers"] == 3
    assert {p["title"] for p in data["papers"]} == {"Paper A", "Paper B",
                                                   "Paper C"}


def test_ask_returns_the_structured_answer(session):  # noqa: F811
    status, data, _ = call(session, "POST", "/api/ask",
                           {"query": "twist weak mode cosmic", "mode": "hybrid",
                            "k": 3, "max_per_document": 1})
    assert status == 200 and data["hits"][0]["title"] == "Paper A"
    hit = data["hits"][0]
    assert any(is_term for _, is_term in hit["passage_marked"])
    assert MARK_START not in json.dumps(data)
    assert session.k == 3 and session.max_per_document == 1


def test_more_and_done(session):  # noqa: F811
    _, first, _ = call(session, "POST", "/api/ask",
                       {"query": "twist detector alignment", "k": 2,
                        "max_per_document": 1})
    assert first["has_more"]
    _, second, _ = call(session, "POST", "/api/more", {})
    assert [h["number"] for h in second["hits"]] == [3]
    _, done, _ = call(session, "POST", "/api/more", {})
    assert done == {"done": True}


@pytest.mark.parametrize("body, message", [
    ({"query": ""}, "empty"),
    ({"query": "x" * 2001}, "longer"),
    ({"query": "twist", "mode": "llm"}, "mode"),
    ({"query": "twist", "k": 0}, "k must"),
    ({"query": "twist", "k": True}, "k must"),
    ({"query": "twist", "max_per_document": "2"}, "max_per_document"),
])
def test_bad_requests(session, body, message):  # noqa: F811
    status, data, _ = call(session, "POST", "/api/ask", body)
    assert status == 400 and message in data["error"]


def test_only_json_posts_are_accepted(session):  # noqa: F811
    status, _, _ = call(session, "POST", "/api/ask", {"query": "twist"},
                        content_type="text/plain")
    assert status == 415
    status, *_ = web.respond(session, "POST", "/api/ask", b"not json", JSON)
    assert status == 400


def test_export_markdown_and_json(session):  # noqa: F811
    status, data, _ = call(session, "GET", "/api/export?format=md")
    assert status == 400 and "nothing" in data["error"]
    call(session, "POST", "/api/ask", {"query": "twist weak mode"})
    status, payload, headers = call(session, "GET", "/api/export?format=md")
    assert status == 200 and b"## Q1: twist weak mode" in payload
    assert "literature_session.md" in headers["Content-Disposition"]
    status, data, _ = call(session, "GET", "/api/export?format=json")
    assert data["answers"][0]["query"] == "twist weak mode"
    status, _, _ = call(session, "GET", "/api/export?format=pdf")
    assert status == 400


def test_unknown_paths_and_methods(session):  # noqa: F811
    assert call(session, "GET", "/etc/passwd")[0] == 404
    assert call(session, "GET", "/api/ask")[0] == 405
    assert call(session, "POST", "/")[0] == 405


class FakeSocket:
    """In-memory connection for BaseHTTPRequestHandler (no port opened)."""

    def __init__(self, request: bytes):
        self.incoming = io.BytesIO(request)
        self.sent = io.BytesIO()

    def makefile(self, mode, *args, **kwargs):
        return self.incoming

    def sendall(self, data):
        self.sent.write(data)


def http(session, raw: bytes, port=8765):  # noqa: F811
    connection = FakeSocket(raw)
    web.make_handler(session, port)(connection, ("127.0.0.1", 50000), None)
    head, _, body = connection.sent.getvalue().partition(b"\r\n\r\n")
    return head.decode(), body


def test_handler_end_to_end(session):  # noqa: F811
    body = json.dumps({"query": "twist weak mode cosmic"}).encode()
    head, payload = http(session, (
        "POST /api/ask HTTP/1.1\r\nHost: 127.0.0.1:8765\r\n"
        "Content-Type: application/json\r\n"
        f"Content-Length: {len(body)}\r\n\r\n").encode() + body)
    assert head.startswith("HTTP/1.0 200") or head.startswith("HTTP/1.1 200")
    assert "Content-Security-Policy: default-src 'self'" in head
    assert json.loads(payload)["hits"][0]["title"] == "Paper A"

    head, _ = http(session, b"GET /api/info HTTP/1.1\r\n"
                            b"Host: evil.example:8765\r\n\r\n")
    assert " 403 " in head.splitlines()[0]
    head, _ = http(session, b"POST /api/ask HTTP/1.1\r\nHost: localhost:8765\r\n"
                            b"Content-Length: 999999\r\n\r\n")
    assert " 413 " in head.splitlines()[0]


def test_only_local_host_headers_are_allowed():
    assert web.allowed_host("127.0.0.1:8765", 8765)
    assert web.allowed_host("localhost:8765", 8765)
    assert not web.allowed_host("evil.example:8765", 8765)
    assert not web.allowed_host("127.0.0.1:9999", 8765)
    assert not web.allowed_host(None, 8765)
