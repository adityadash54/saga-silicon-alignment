#!/usr/bin/env python3
"""Chat with the literature index: search only, no language model.

Each question runs the same search as `stdiag-literature search` (BM25 and
local embeddings, fused by reciprocal rank fusion) and is answered with a
structured list of passages: title, pages, rank in each ranking, file, and
the key sentences of each passage. Nothing is generated. Key sentences are
copied from the passage: those containing the most query terms, as SQLite
FTS5 matches them (porter stemming, so "modes" matches "mode"), with the
terms highlighted. A passage found only by the embedding ranking shares no
term with the query; its first sentences are shown and marked as such.

Usage:
  stdiag-literature-chat                       # interactive
  stdiag-literature-chat --once "twist weak mode" [--format markdown|json]

Commands inside the chat:
  :show N        full passage N, terms highlighted
  :more          next results for the last question
  :k N           results per page (default 6)
  :mode M        hybrid | bm25 | dense
  :perdoc N      at most N passages per paper (default 2)
  :papers        indexed papers
  :settings      current settings and index
  :save FILE     this session's questions and results (.md or .json)
  :help, :quit
"""

from __future__ import annotations

import argparse
import dataclasses
import datetime as dt
import json
import os
import re
import shutil
import sys
import textwrap
from pathlib import Path
from typing import Callable

from stdiag.literature import (DEFAULT_MODEL, Embedder, Hit, LiteratureError,
                               LiteratureIndex, OllamaEmbedder, fts_query)
from stdiag.paths import LITERATURE_INDEX

MODES = ("hybrid", "bm25", "dense")
DEFAULT_K = 6
DEFAULT_PER_DOC = 2
MAX_K = 50
KEY_SENTENCES = 3
MAX_SENTENCE_WORDS = 60
MARK_START, MARK_END = "\x02", "\x03"
# Sentence ends that are not sentence ends ("Fig. 3", "et al. 2019").
ABBREVIATIONS = frozenset("""
fig. figs. eq. eqs. ref. refs. al. e.g. i.e. vs. sec. no. approx. cf. ch.
""".split())

Segments = list[tuple[str, bool]]  # (text, is a query term)


# --------------------------------------------------------------------------
# Key sentences (extractive, deterministic)


def segments(marked: str) -> Segments:
    """Split text with MARK_START/MARK_END around terms into segments."""
    out: Segments = []
    inside, position = False, 0
    for match in re.finditer(f"{MARK_START}|{MARK_END}", marked):
        if match.start() > position:
            out.append((marked[position:match.start()], inside))
        inside = match.group() == MARK_START
        position = match.end()
    if position < len(marked):
        out.append((marked[position:], inside))
    return out


def plain(marked: str) -> str:
    return marked.replace(MARK_START, "").replace(MARK_END, "")


def terms_in(marked: str) -> list[str]:
    """Distinct highlighted terms (lower case) in order of appearance."""
    found: list[str] = []
    for text, is_term in segments(marked):
        term = text.lower()
        if is_term and term not in found:
            found.append(term)
    return found


def split_sentences(text: str) -> list[str]:
    """Sentences of a passage; works on marked text (markers kept)."""
    pieces = re.split(rf"(?<=[.!?])\s+(?=[\"'(\[{MARK_START}]?[A-Z0-9])",
                      text.strip())
    sentences: list[str] = []
    for piece in pieces:
        last = plain(sentences[-1]).split()[-1].lower() if sentences else ""
        if sentences and last in ABBREVIATIONS:
            sentences[-1] += " " + piece
        elif piece:
            sentences.append(piece)
    return sentences


def shorten(sentence: str, limit: int = MAX_SENTENCE_WORDS) -> str:
    """At most `limit` words, starting a little before the first term."""
    words = sentence.split()
    if len(words) <= limit:
        return sentence
    first = next((i for i, word in enumerate(words) if MARK_START in word), 0)
    start = max(0, min(first - 10, len(words) - limit))
    kept = words[start:start + limit]
    # Close or drop a marker cut in half by the window.
    text = " ".join(kept)
    if text.count(MARK_START) > text.count(MARK_END):
        text += MARK_END
    if text.count(MARK_END) > text.count(MARK_START):
        text = text.replace(MARK_END, "", 1)
    return ("… " if start else "") + text + (" …" if start + limit < len(words)
                                            else "")


def key_sentences(marked: str, n: int = KEY_SENTENCES) -> list[str]:
    """The n sentences with the most distinct query terms, in passage order;
    the first n sentences if no term is marked."""
    sentences = split_sentences(marked)
    scored = [(len(terms_in(s)), s.count(MARK_START), -i)
              for i, s in enumerate(sentences)]
    if not any(score[0] for score in scored):
        chosen = list(range(min(n, len(sentences))))
    else:
        best = sorted(range(len(sentences)), key=lambda i: scored[i],
                      reverse=True)
        chosen = sorted(i for i in best[:n] if scored[i][0])
    return [shorten(sentences[i]) for i in chosen]


# --------------------------------------------------------------------------
# Answers


@dataclasses.dataclass
class Card:
    number: int
    hit: Hit
    marked_text: str          # whole passage, query terms marked
    sentences: list[str]      # key sentences, marked
    keyword_match: bool       # a query term is in the passage text

    def ranks(self) -> str:
        return ", ".join(f"{name} #{rank}" for name, rank in
                         (("bm25", self.hit.bm25_rank),
                          ("dense", self.hit.dense_rank)) if rank is not None)

    def to_dict(self) -> dict:
        return {"number": self.number, "title": self.hit.title,
                "pages": self.hit.pages(), "page_start": self.hit.page_start,
                "page_end": self.hit.page_end, "file": self.hit.path,
                "score": self.hit.score, "bm25_rank": self.hit.bm25_rank,
                "dense_rank": self.hit.dense_rank,
                "keyword_match": self.keyword_match,
                "matched_terms": terms_in(self.marked_text),
                "key_sentences": [plain(s) for s in self.sentences],
                "key_sentences_marked": [segments(s) for s in self.sentences],
                "passage": self.hit.text,
                "passage_marked": segments(self.marked_text)}


@dataclasses.dataclass
class Answer:
    query: str
    mode: str
    k: int
    max_per_document: int
    cards: list[Card]
    warnings: list[str]
    has_more: bool
    page: int = 1

    def papers(self) -> list[tuple[str, list[int]]]:
        """Papers in order of their best hit, with the hit numbers."""
        grouped: dict[str, list[int]] = {}
        for card in self.cards:
            grouped.setdefault(card.hit.title, []).append(card.number)
        return list(grouped.items())

    def to_dict(self) -> dict:
        return {"query": self.query, "mode": self.mode, "k": self.k,
                "max_per_document": self.max_per_document, "page": self.page,
                "has_more": self.has_more, "warnings": self.warnings,
                "hits": [card.to_dict() for card in self.cards],
                "papers": [{"title": title, "hits": numbers}
                           for title, numbers in self.papers()]}


class ChatSession:
    """Search state shared by the terminal (and any other) front end."""

    def __init__(self, index: LiteratureIndex, embedder: Embedder | None,
                 k: int = DEFAULT_K, mode: str = "hybrid",
                 max_per_document: int = DEFAULT_PER_DOC):
        self.index = index
        self.embedder = embedder
        self.k = k
        self.mode = mode
        self.max_per_document = max_per_document
        self.history: list[Answer] = []   # one per question, all pages

    def _search(self, query: str, k: int) -> tuple[list[Hit], list[str]]:
        return self.index.search(query, k=k, mode=self.mode,
                                 embedder=self.embedder,
                                 max_per_document=self.max_per_document)

    def marked(self, hit: Hit, query: str) -> str:
        """Passage text with the query terms FTS5 matches marked."""
        match = fts_query(query)
        if not match:
            return hit.text
        row = self.index.db.execute(
            "SELECT highlight(chunks_fts, 1, ?, ?) FROM chunks_fts "
            "WHERE chunks_fts MATCH ? AND rowid = ?",
            (MARK_START, MARK_END, match, hit.id)).fetchone()
        return row[0] if row else hit.text

    def _card(self, number: int, hit: Hit, query: str) -> Card:
        marked = self.marked(hit, query)
        return Card(number=number, hit=hit, marked_text=marked,
                    sentences=key_sentences(marked),
                    keyword_match=MARK_START in marked)

    def _answer(self, query: str, first: int) -> Answer:
        """Hits first..first+k-1 (1-based) of `query`."""
        hits, warnings = self._search(query, first - 1 + self.k + 1)
        page_hits = hits[first - 1:first - 1 + self.k]
        cards = [self._card(first + i, hit, query)
                 for i, hit in enumerate(page_hits)]
        return Answer(query=query, mode=self.mode, k=self.k,
                      max_per_document=self.max_per_document, cards=cards,
                      warnings=warnings,
                      has_more=len(hits) > first - 1 + self.k,
                      page=(first - 1) // self.k + 1)

    def ask(self, query: str) -> Answer:
        answer = self._answer(query.strip(), 1)
        self.history.append(answer)
        return answer

    def more(self) -> Answer | None:
        """The next page for the last question, or None if there is none."""
        if not self.history or not self.history[-1].has_more:
            return None
        last = self.history[-1]
        settings = (self.mode, self.max_per_document)
        if (last.mode, last.max_per_document) != settings:
            return self.ask(last.query)   # settings changed: start again
        answer = self._answer(last.query, len(last.cards) + 1)
        last.cards.extend(answer.cards)
        last.has_more = answer.has_more
        last.warnings = sorted(set(last.warnings) | set(answer.warnings))
        return answer

    def card(self, number: int) -> Card | None:
        if not self.history:
            return None
        return next((c for c in self.history[-1].cards if c.number == number),
                    None)

    def papers(self) -> list[tuple[str, int, int]]:
        return self.index.db.execute(
            "SELECT title, n_pages, n_chunks FROM documents "
            "ORDER BY title COLLATE NOCASE").fetchall()

    def settings(self) -> dict:
        meta = self.index.meta()
        counts = self.index.db.execute(
            "SELECT (SELECT COUNT(*) FROM documents), "
            "(SELECT COUNT(*) FROM chunks)").fetchone()
        return {"index": str(self.index.path), "papers": counts[0],
                "passages": counts[1], "embed_model": meta.get("embed_model"),
                "mode": self.mode, "k": self.k,
                "max_per_document": self.max_per_document}


# --------------------------------------------------------------------------
# Rendering


def width() -> int:
    return min(100, shutil.get_terminal_size((100, 24)).columns)


def style_terms(marked: str, color: bool) -> str:
    if not color:
        return plain(marked)
    return marked.replace(MARK_START, "\033[1;33m").replace(MARK_END, "\033[0m")


def wrap(text: str, indent: str, first: str | None = None) -> str:
    return textwrap.fill(text, width=width(), initial_indent=first or indent,
                         subsequent_indent=indent, break_on_hyphens=False)


def render_answer(answer: Answer, color: bool = False) -> str:
    bold = (lambda s: f"\033[1m{s}\033[0m") if color else (lambda s: s)
    dim = (lambda s: f"\033[2m{s}\033[0m") if color else (lambda s: s)
    papers = answer.papers()
    shown = (f"hits {answer.cards[0].number}-{answer.cards[-1].number}"
             if answer.page > 1 and answer.cards else
             f"{len(answer.cards)} hits from {len(papers)} papers")
    lines = [f"{bold('Query:')} {answer.query}    "
             f"mode: {answer.mode} · {shown}", "─" * width()]
    lines += [f"WARNING: {warning}" for warning in answer.warnings]
    if not answer.cards:
        lines.append("No matching passages." if answer.page == 1
                     else "No more passages.")
    for card in answer.cards:
        hit = card.hit
        lines.append(bold(f"[{card.number}] {hit.title}") +
                     f" · {hit.pages()} · {card.ranks()} · "
                     f"score {hit.score:.4f}")
        lines.append(dim(f"    file: {hit.path}"))
        if card.keyword_match:
            lines.append("    Key sentences:")
        else:
            lines.append("    Key sentences: (no query word in the text; "
                         "found by meaning, first sentences shown)")
        for sentence in card.sentences:
            lines.append(style_terms(wrap(f'"{sentence}"', "      ",
                                          "    › "), color))
        lines.append("")
    if papers:
        lines.append(bold("Papers: ") + " · ".join(
            f"{title} (hit{'s' if len(numbers) > 1 else ''} "
            f"{', '.join(map(str, numbers))})" for title, numbers in papers))
    hints = [":show N for a full passage"]
    if answer.has_more:
        hints.insert(0, ":more for the next results")
    lines.append(dim("  " + " · ".join(hints)))
    return "\n".join(lines)


def render_card(card: Card, color: bool = False) -> str:
    hit = card.hit
    header = (f"[{card.number}] {hit.title} · {hit.pages()} · {card.ranks()}"
              f"\n    file: {hit.path}\n")
    return header + "\n" + style_terms(wrap(card.marked_text, "    "), color)


def md_escape(text: str) -> str:
    return re.sub(r"([\\`*_\[\]<>#|])", r"\\\1", text)


def md_marked(marked: str) -> str:
    return "".join(f"**{md_escape(text)}**" if is_term else md_escape(text)
                   for text, is_term in segments(marked))


def render_markdown(answers: list[Answer], index_path: str = "") -> str:
    lines = ["# Literature search session", "",
             f"Saved {dt.datetime.now().isoformat(timespec='seconds')}"
             + (f" · index `{index_path}`" if index_path else "")
             + " · search only, no language model", ""]
    for number, answer in enumerate(answers, start=1):
        lines += [f"## Q{number}: {md_escape(answer.query)}", "",
                  f"mode {answer.mode} · at most {answer.max_per_document} "
                  f"per paper · {len(answer.cards)} hits from "
                  f"{len(answer.papers())} papers", ""]
        lines += [f"> WARNING: {md_escape(w)}" for w in answer.warnings]
        if not answer.cards:
            lines += ["No matching passages.", ""]
        for card in answer.cards:
            hit = card.hit
            lines += [f"### [{card.number}] {md_escape(hit.title)} · "
                      f"{hit.pages()}", "",
                      f"- ranks: {card.ranks()} · score {hit.score:.4f}",
                      f"- file: `{hit.path}`",
                      "- key sentences" + ("" if card.keyword_match else
                                           " (no query word in the text; "
                                           "found by meaning)") + ":", ""]
            lines += [f"  > {md_marked(s)}" for s in card.sentences]
            lines += ["", "<details><summary>Full passage</summary>", "",
                      md_marked(card.marked_text), "", "</details>", ""]
        if answer.papers():
            lines += ["**Papers:** " + " · ".join(
                f"{md_escape(t)} ({', '.join(map(str, n))})"
                for t, n in answer.papers()), ""]
    return "\n".join(lines)


def render_json(answers: list[Answer], index_path: str = "") -> str:
    return json.dumps({"index": index_path,
                       "saved": dt.datetime.now().isoformat(timespec="seconds"),
                       "answers": [a.to_dict() for a in answers]},
                      indent=2, ensure_ascii=False)


# --------------------------------------------------------------------------
# Terminal chat


HELP = """Type a question in plain words. Commands:
  :show N      full passage N            :more        next results
  :k N         results per page          :mode M      hybrid | bm25 | dense
  :perdoc N    passages per paper        :papers      indexed papers
  :settings    settings and index        :save FILE   session to .md or .json
  :help        this text                 :quit        leave (also Ctrl-D)"""


class Shell:
    """Turns one input line into text to print; None means quit."""

    def __init__(self, session: ChatSession, color: bool = False):
        self.session = session
        self.color = color

    def handle(self, line: str) -> str | None:
        line = line.strip()
        if not line:
            return ""
        if not line.startswith(":"):
            return render_answer(self.session.ask(line), self.color)
        command, _, argument = line[1:].partition(" ")
        command, argument = command.lower(), argument.strip()
        if command in ("q", "quit", "exit"):
            return None
        handler: Callable[[str], str] | None = getattr(
            self, f"do_{command}", None)
        if handler is None:
            return f"Unknown command :{command}. Type :help."
        return handler(argument)

    def do_help(self, _: str) -> str:
        return HELP

    def do_more(self, _: str) -> str:
        answer = self.session.more()
        if answer is None:
            return "No more results (ask a question first)." \
                if not self.session.history else "No more results."
        return render_answer(answer, self.color)

    def do_show(self, argument: str) -> str:
        if not argument.isdigit():
            return "Usage: :show N"
        card = self.session.card(int(argument))
        if card is None:
            return f"No result {argument} for the last question."
        return render_card(card, self.color)

    def _number(self, argument: str, name: str, low: int, high: int) -> int | str:
        if not argument.isdigit() or not low <= int(argument) <= high:
            return f"Usage: :{name} N with {low} <= N <= {high}"
        return int(argument)

    def do_k(self, argument: str) -> str:
        value = self._number(argument, "k", 1, MAX_K)
        if isinstance(value, str):
            return value
        self.session.k = value
        return f"{value} results per page."

    def do_perdoc(self, argument: str) -> str:
        value = self._number(argument, "perdoc", 1, MAX_K)
        if isinstance(value, str):
            return value
        self.session.max_per_document = value
        return f"At most {value} passages per paper."

    def do_mode(self, argument: str) -> str:
        if argument not in MODES:
            return f"Usage: :mode {' | '.join(MODES)}"
        self.session.mode = argument
        return f"Mode {argument}."

    def do_papers(self, _: str) -> str:
        rows = self.session.papers()
        if not rows:
            return "The index is empty; run `stdiag-literature index`."
        return "\n".join(f"{i:3d}. {title}  ({pages} pages, {chunks} passages)"
                         for i, (title, pages, chunks) in enumerate(rows, 1))

    def do_settings(self, _: str) -> str:
        return "\n".join(f"{key}: {value}"
                         for key, value in self.session.settings().items())

    def do_save(self, argument: str) -> str:
        if not argument:
            return "Usage: :save FILE.md or :save FILE.json"
        path = Path(argument).expanduser()
        if path.suffix.lower() not in (".md", ".json"):
            return "The file name must end in .md or .json."
        if path.exists():
            return f"{path} exists; choose another name."
        if not self.session.history:
            return "Nothing to save yet."
        index_path = str(self.session.index.path)
        text = (render_json(self.session.history, index_path)
                if path.suffix.lower() == ".json"
                else render_markdown(self.session.history, index_path))
        try:
            path.write_text(text + "\n", encoding="utf-8")
        except OSError as error:
            return f"Could not save: {error}"
        return f"Saved {len(self.session.history)} questions to {path}."


def banner(session: ChatSession) -> str:
    info = session.settings()
    lines = ["Literature chat: search only, no language model.",
             f"Index: {info['papers']} papers, {info['passages']} passages; "
             f"embeddings: {info['embed_model']}; mode {info['mode']}.",
             "Type a question, :help for commands, :quit to leave."]
    if not info["passages"]:
        lines.insert(1, "WARNING: the index is empty; run "
                        "`stdiag-literature index`.")
    return "\n".join(lines)


def run_chat(shell: Shell, read: Callable[[str], str] = input,
             write: Callable[[str], None] = print) -> None:
    try:
        import readline  # noqa: F401  (line editing and history for input)
    except ImportError:
        pass
    write(banner(shell.session))
    while True:
        try:
            line = read("\nlit> ")
        except EOFError:
            write("")
            return
        except KeyboardInterrupt:
            write("")
            continue
        try:
            output = shell.handle(line)
        except KeyboardInterrupt:
            write("Interrupted.")
            continue
        except LiteratureError as error:
            write(f"ERROR: {error}")
            continue
        if output is None:
            return
        if output:
            write(output)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="stdiag-literature-chat", description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--index", type=Path, default=LITERATURE_INDEX,
                        help=f"index file (default {LITERATURE_INDEX})")
    parser.add_argument("--model", default=DEFAULT_MODEL,
                        help=f"Ollama embedding model (default {DEFAULT_MODEL})")
    parser.add_argument("-k", type=int, default=DEFAULT_K,
                        help=f"results per page (default {DEFAULT_K})")
    parser.add_argument("--mode", default="hybrid", choices=MODES)
    parser.add_argument("--max-per-doc", type=int, default=DEFAULT_PER_DOC,
                        help=f"passages per paper (default {DEFAULT_PER_DOC})")
    parser.add_argument("--once", metavar="QUERY",
                        help="answer one question and exit")
    parser.add_argument("--format", default="text",
                        choices=["text", "markdown", "json"],
                        help="output of --once (default text)")
    parser.add_argument("--no-color", action="store_true",
                        help="no highlighting (also: NO_COLOR is set)")
    args = parser.parse_args(argv)
    if not 1 <= args.k <= MAX_K or not 1 <= args.max_per_doc <= MAX_K:
        parser.error(f"-k and --max-per-doc must be between 1 and {MAX_K}")
    color = (sys.stdout.isatty() and not args.no_color
             and "NO_COLOR" not in os.environ)
    try:
        index = LiteratureIndex(args.index, readonly=True)
    except LiteratureError as error:
        sys.exit(f"ERROR: {error}")
    session = ChatSession(index, OllamaEmbedder(args.model), k=args.k,
                          mode=args.mode, max_per_document=args.max_per_doc)
    try:
        if args.once is not None:
            answer = session.ask(args.once)
            if args.format == "json":
                print(render_json([answer], str(index.path)))
            elif args.format == "markdown":
                print(render_markdown([answer], str(index.path)))
            else:
                print(render_answer(answer, color))
        else:
            run_chat(Shell(session, color))
    except LiteratureError as error:
        sys.exit(f"ERROR: {error}")
    finally:
        index.close()


if __name__ == "__main__":
    main()
