"""Literature chat: extractive key sentences, commands, export.

Reuses the fake PDFs, extractor and embedder of test_literature.py, so
neither poppler nor Ollama is needed.
"""

from __future__ import annotations

import json

import pytest

from stdiag import literature_chat as chat
from stdiag.literature import LiteratureIndex
from stdiag.literature_chat import (MARK_END, MARK_START, ChatSession, Shell,
                                    key_sentences, plain, segments,
                                    split_sentences, terms_in)
from tests.test_literature import FakeEmbedder, filler, library  # noqa: F401
from tests.test_literature import write_pdf

M = lambda term: f"{MARK_START}{term}{MARK_END}"  # noqa: E731


@pytest.fixture()
def session(library):  # noqa: F811
    folder, index, embedder, update = library
    write_pdf(folder, "Paper C.pdf",
              "Detector halves alignment. " + filler(50) + ". The twist "
              "of each half is fixed by survey. " + filler(40, "ladder"))
    update(embedder)
    readonly = LiteratureIndex(index.path, readonly=True)
    yield ChatSession(readonly, embedder, k=2)
    readonly.close()


def test_segments_and_terms():
    marked = f"The {M('twist')} and {M('Twist')} {M('mode')}."
    assert segments(marked) == [("The ", False), ("twist", True),
                                (" and ", False), ("Twist", True),
                                (" ", False), ("mode", True), (".", False)]
    assert terms_in(marked) == ["twist", "mode"]
    assert plain(marked) == "The twist and Twist mode."


def test_sentences_respect_abbreviations():
    text = ("Shown in Fig. 3 of the note. The twist et al. 2019 found. "
            f"{M('Weak')} modes remain.")
    assert [plain(s) for s in split_sentences(text)] == [
        "Shown in Fig. 3 of the note.", "The twist et al. 2019 found.",
        "Weak modes remain."]


def test_key_sentences_prefer_more_distinct_terms_in_passage_order():
    text = (f"Intro about {M('twist')}. Nothing here. "
            f"The {M('twist')} {M('mode')} is weak. Also {M('twist')} "
            f"{M('twist')} again. End.")
    chosen = [plain(s) for s in key_sentences(text, n=2)]
    assert chosen == ["The twist mode is weak.", "Also twist twist again."]


def test_key_sentences_without_terms_are_the_first_ones():
    assert key_sentences("One. Two. Three. Four.", n=2) == ["One.", "Two."]


def test_long_sentence_is_shortened_around_the_first_term():
    words = [f"w{i}" for i in range(100)]
    words[70] = M("twist")
    shortened = chat.shorten(" ".join(words) + ".", limit=20)
    assert shortened.startswith("… w60") and shortened.endswith(" …")
    assert M("twist") in shortened and len(shortened.split()) == 22


def test_answer_is_structured_and_highlights_stemmed_terms(session):
    answer = session.ask("twisting of the barrel weak modes")
    assert answer.cards and answer.cards[0].hit.title == "Paper A"
    first = answer.cards[0]
    assert first.keyword_match
    assert {"twist", "weak", "modes", "barrel"} <= set(
        terms_in(first.marked_text))   # porter stemming: twisting ~ twist
    record = answer.to_dict()["hits"][0]
    assert record["pages"].startswith("p") and record["file"].endswith(".pdf")
    assert record["key_sentences"] and MARK_START not in \
        record["key_sentences"][0]
    assert answer.to_dict()["papers"][0]["hits"] == [1]


def test_same_question_gives_the_same_answer(session):
    first = session.ask("twist weak mode").to_dict()
    second = session.ask("twist weak mode").to_dict()
    assert first == second


def test_more_continues_numbering_without_repeats(session):
    session.max_per_document = 1
    first = session.ask("twist detector alignment")
    assert [c.number for c in first.cards] == [1, 2] and first.has_more
    second = session.more()
    assert [c.number for c in second.cards] == [3]
    titles = [c.hit.title for c in session.history[-1].cards]
    assert len(titles) == len(set(titles)) == 3
    assert session.more() is None


def test_dense_only_hit_is_marked(session):
    session.mode = "dense"
    answer = session.ask("zzzunknownword")
    assert answer.cards and not any(c.keyword_match for c in answer.cards)
    assert all(c.bm25_rank is None for c in [a.hit for a in answer.cards])


def test_fallback_to_bm25_is_shown(session):
    session.embedder = FakeEmbedder(down=True)
    text = Shell(session).handle("twist")
    assert "WARNING: embedding search off" in text and "[1]" in text


def test_shell_commands(session):
    shell = Shell(session)
    out = shell.handle("twist weak mode cosmic")
    assert out.startswith("Query: twist weak mode cosmic")
    assert "Key sentences:" in out and "Papers:" in out and "\033[" not in out
    assert "file:" in shell.handle(":show 1")
    assert "No result 9" in shell.handle(":show 9")
    assert shell.handle(":k 0").startswith("Usage")
    assert shell.handle(":k 4") == "4 results per page." and session.k == 4
    assert shell.handle(":mode bm25") == "Mode bm25." and session.mode == "bm25"
    assert shell.handle(":mode llm").startswith("Usage")
    assert shell.handle(":perdoc 1") and session.max_per_document == 1
    assert "Paper B" in shell.handle(":papers")
    assert "passages: " in shell.handle(":settings")
    assert "Unknown command" in shell.handle(":ask")
    assert shell.handle("") == ""
    assert shell.handle(":quit") is None


def test_color_only_when_asked(session):
    assert "\033[1;33m" in Shell(session, color=True).handle("twist")


def test_save_markdown_and_json(session, tmp_path):
    shell = Shell(session)
    assert shell.handle(f":save {tmp_path / 'a.md'}") == "Nothing to save yet."
    shell.handle("twist weak mode")
    shell.handle("multiple scattering")
    assert "Saved 2 questions" in shell.handle(f":save {tmp_path / 'a.md'}")
    text = (tmp_path / "a.md").read_text()
    assert "## Q1: twist weak mode" in text and "## Q2:" in text
    assert "**twist**" in text and MARK_START not in text

    shell.handle(f":save {tmp_path / 'a.json'}")
    data = json.loads((tmp_path / "a.json").read_text())
    assert [a["query"] for a in data["answers"]] == ["twist weak mode",
                                                     "multiple scattering"]
    assert "exists" in shell.handle(f":save {tmp_path / 'a.md'}")
    assert ".md or .json" in shell.handle(f":save {tmp_path / 'a.txt'}")


def test_run_chat_loop(session):
    lines = iter(["twist", ":k 3", ":quit"])
    printed: list[str] = []
    chat.run_chat(Shell(session), read=lambda prompt: next(lines),
                  write=printed.append)
    assert printed[0].startswith("Literature chat: search only")
    assert any(p.startswith("Query: twist") for p in printed)
    assert printed[-1] == "3 results per page."


def test_once_json_from_the_command_line(session, monkeypatch, capsys):
    monkeypatch.setattr(chat, "OllamaEmbedder", lambda model: FakeEmbedder())
    chat.main(["--index", str(session.index.path), "--once",
               "twist weak mode cosmic", "--format", "json"])
    data = json.loads(capsys.readouterr().out)
    assert data["answers"][0]["hits"][0]["title"] == "Paper A"
