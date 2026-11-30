#!/usr/bin/env python3
"""Export a Markdown AI report as plain text (.txt) or PDF (.pdf).

The agents (triage_agent.py, and review.py for the expert answers, checks,
dialogue transcripts and review log) always write Markdown; code downstream
parses it. This module only adds a copy for reading, next to the .md:

  <name>.txt  plain text: headings underlined, tables as labelled records,
              no Markdown markup
  <name>.pdf  PDF with real tables (up to MAX_PDF_TABLE_COLUMNS columns;
              wider tables become labelled records)

Use it through --export on triage_agent.py and review.py, or on existing
reports:
  python -m stdiag.export_report triage_report_Iter0_vs_Iter1.md --to pdf
  python -m stdiag.export_report dialogue_*.md --to pdf --to txt

Needs the optional dependencies: pip install -e '.[report]'
(markdown-it-py; fpdf2 and matplotlib for PDF, whose bundled DejaVu fonts
cover symbols such as mu, sigma and +-).
"""

from __future__ import annotations

import argparse
import re
import sys
import textwrap
from pathlib import Path

FORMATS = ("txt", "pdf")
TEXT_WIDTH = 88
MAX_PDF_TABLE_COLUMNS = 6
INSTALL_HINT = "pip install -e '.[report]'"
BREAK_TAG = re.compile(r"<br\s*/?>", re.IGNORECASE)


class ExportError(RuntimeError):
    """The report could not be exported (missing dependency or bad input)."""


# --------------------------------------------------------------------------
# Markdown -> simple blocks

def inline_text(token) -> str:
    """Plain text of an inline token: markup removed, links as 'text (url)'."""
    parts: list[str] = []
    href, link_start = None, 0
    for child in token.children or []:
        if child.type in ("text", "code_inline"):
            parts.append(child.content)
        elif child.type == "html_inline":
            # Models break lines inside table cells with <br>; other inline
            # tags carry no text.
            if BREAK_TAG.fullmatch(child.content.strip()):
                parts.append("\n")
        elif child.type in ("softbreak", "hardbreak"):
            parts.append("\n")
        elif child.type == "link_open":
            href, link_start = child.attrs.get("href", ""), len(parts)
        elif child.type == "link_close":
            label = "".join(parts[link_start:])
            if href and href != label:
                parts.append(f" ({href})")
            href = None
        elif child.type == "image":
            parts.append(child.content or child.attrs.get("src", ""))
    return "".join(parts)


def parse_blocks(markdown: str) -> list[dict]:
    """Flatten Markdown into headings, paragraphs, tables, code and rules.

    Every block has an `indent` (list and quote nesting depth, for the PDF)
    and a `col` (text column, for plain text: nested items line up under
    the text of their parent item). The first paragraph of a list item
    carries its `marker` ("-" or "3.") and starts at the list's column.
    """
    try:
        from markdown_it import MarkdownIt
    except ImportError as error:
        raise ExportError(f"markdown-it-py is not installed ({INSTALL_HINT})"
                          ) from error
    tokens = MarkdownIt("commonmark").enable("table").parse(markdown)
    blocks: list[dict] = []
    lists: list[dict] = []   # open lists: {"ordered", "next", "base",
    #                          "content"} (marker and text columns)
    quote_depth = 0
    pending_marker = None
    table: dict | None = None
    row: list[str] | None = None
    index = 0
    while index < len(tokens):
        token = tokens[index]
        kind = token.type
        indent = len(lists) + quote_depth
        col = lists[-1]["content"] if lists else 2 * quote_depth
        if kind in ("bullet_list_open", "ordered_list_open"):
            start = int(token.attrs.get("start", 1) or 1)
            lists.append({"ordered": kind == "ordered_list_open",
                          "next": start, "base": col, "content": col})
        elif kind in ("bullet_list_close", "ordered_list_close"):
            lists.pop()
        elif kind == "list_item_open":
            current = lists[-1]
            if current["ordered"]:
                number = token.info or str(current["next"])
                pending_marker = f"{number}."
                current["next"] = int(number) + 1 if number.isdigit() else (
                    current["next"] + 1)
            else:
                pending_marker = "-"
            current["content"] = current["base"] + len(pending_marker) + 1
        elif kind == "blockquote_open":
            quote_depth += 1
        elif kind == "blockquote_close":
            quote_depth -= 1
        elif kind == "heading_open":
            blocks.append({"type": "heading", "level": int(token.tag[1]),
                           "text": inline_text(tokens[index + 1]),
                           "indent": 0, "col": 0})
            index += 2
        elif kind == "paragraph_open":
            blocks.append({"type": "para",
                           "text": inline_text(tokens[index + 1]),
                           "indent": max(indent - 1, 0) if lists else indent,
                           "col": (lists[-1]["base"] if pending_marker
                                   else col),
                           "marker": pending_marker, "tight": token.hidden,
                           "in_list": bool(lists), "quote": quote_depth > 0})
            pending_marker = None
            index += 2
        elif kind in ("fence", "code_block"):
            blocks.append({"type": "code", "text": token.content.rstrip("\n"),
                           "indent": indent, "col": col})
        elif kind == "html_block":
            blocks.append({"type": "para", "text": token.content.strip(),
                           "indent": indent, "col": col, "marker": None,
                           "tight": False,
                           "in_list": False, "quote": quote_depth > 0})
        elif kind == "hr":
            blocks.append({"type": "hr", "indent": 0, "col": 0})
        elif kind == "table_open":
            table = {"type": "table", "header": [], "rows": [],
                     "indent": indent, "col": col}
        elif kind == "tr_open":
            row = []
        elif kind in ("th_open", "td_open"):
            row.append(inline_text(tokens[index + 1]).strip())
            index += 2
        elif kind == "tr_close":
            if not table["header"]:
                table["header"] = row
            else:
                table["rows"].append(row)
            row = None
        elif kind == "table_close":
            blocks.append(table)
            table = None
        index += 1
    return blocks


def records(block: dict) -> list[list[tuple[str, str]]]:
    """Table rows as [(header, value), ...], padded to the header width."""
    header = block["header"]
    return [[(name or f"column {n + 1}", cells[n] if n < len(cells) else "")
             for n, name in enumerate(header)] for cells in block["rows"]]


# --------------------------------------------------------------------------
# Plain text

def wrap(text: str, first: str, rest: str, width: int = TEXT_WIDTH) -> list[str]:
    """Wrap each source line separately, keeping the author's line breaks."""
    lines: list[str] = []
    for n, source in enumerate(text.split("\n")):
        prefix = first if n == 0 else rest
        if not source.strip():
            lines.append(prefix.rstrip())
            continue
        lines.extend(textwrap.wrap(source, width=width, initial_indent=prefix,
                                   subsequent_indent=rest,
                                   break_long_words=False,
                                   break_on_hyphens=False) or [prefix])
    return lines


def to_text(markdown: str) -> str:
    """Render Markdown as plain text without Markdown markup."""
    out: list[str] = []
    previous = None
    for block in parse_blocks(markdown):
        pad = " " * block["col"]
        joined = (previous is not None and block["type"] == "para"
                  and previous["type"] == "para" and block["tight"]
                  and previous.get("tight") and previous.get("in_list"))
        if out and not joined:
            out.append("")
        if block["type"] == "heading":
            text = " ".join(block["text"].split())
            if block["level"] <= 2:
                text = text.upper()
            rule = "=" if block["level"] == 1 else "-"
            out += [text, rule * min(len(text), TEXT_WIDTH)]
        elif block["type"] == "para":
            marker = block["marker"]
            first = pad + (f"{marker} " if marker else "")
            rest = pad + (" " * (len(marker) + 1) if marker else "")
            out += wrap(block["text"], first, rest)
        elif block["type"] == "code":
            out += [pad + "    " + line for line in block["text"].split("\n")]
        elif block["type"] == "hr":
            out.append("-" * 40)
        elif block["type"] == "table":
            for n, fields in enumerate(records(block), start=1):
                if n > 1:
                    out.append("")
                out.append(f"{pad}[{n}]")
                width = max(len(name) for name, _ in fields) + 1
                for name, value in fields:
                    label = f"{pad}  {name + ':':<{width}} "
                    out += wrap(value, label, " " * len(label))
        previous = block
    return "\n".join(line.rstrip() for line in out).strip("\n") + "\n"


# --------------------------------------------------------------------------
# PDF

def pdf_fonts(pdf) -> None:
    """Register DejaVu Sans/Mono from matplotlib's bundled fonts."""
    try:
        import matplotlib
    except ImportError as error:
        raise ExportError("PDF export needs matplotlib for its DejaVu fonts "
                          f"({INSTALL_HINT})") from error
    ttf = Path(matplotlib.get_data_path()) / "fonts" / "ttf"
    files = {("Sans", ""): "DejaVuSans.ttf",
             ("Sans", "B"): "DejaVuSans-Bold.ttf",
             ("Mono", ""): "DejaVuSansMono.ttf",
             ("Mono", "B"): "DejaVuSansMono-Bold.ttf"}
    for (family, style), name in files.items():
        if not (ttf / name).exists():
            raise ExportError(f"font {ttf / name} not found")
        pdf.add_font(family, style, str(ttf / name))


def to_pdf(markdown: str, path: Path, title: str = "") -> None:
    """Render Markdown as a PDF at `path`."""
    try:
        from fpdf import FPDF
        from fpdf.enums import XPos, YPos
    except ImportError as error:
        raise ExportError(f"fpdf2 is not installed ({INSTALL_HINT})"
                          ) from error
    pdf = FPDF(format="A4")
    pdf.set_margins(18, 16, 18)
    pdf.set_auto_page_break(True, margin=16)
    pdf_fonts(pdf)
    pdf.set_title(title or path.stem)
    pdf.add_page()
    step, sizes = 5.0, {1: 15, 2: 12.5, 3: 11}
    next_line = {"new_x": XPos.LMARGIN, "new_y": YPos.NEXT, "align": "L"}

    def block_x(indent: int) -> float:
        return pdf.l_margin + step * indent

    def labelled(fields, indent: int) -> None:
        """One table row as 'name: value' lines with a hanging value."""
        x = block_x(indent)
        pdf.set_font("Sans", "B", 9)
        width = min(max(pdf.get_string_width(name + ": ")
                        for name, _ in fields) + 1, 55)
        for name, value in fields:
            pdf.set_x(x)
            pdf.set_font("Sans", "B", 9)
            label_lines = pdf.multi_cell(width, 4.6, name + ":", align="L",
                                         dry_run=True, output="LINES")
            label_bottom = pdf.get_y() + 4.6 * len(label_lines)
            pdf.multi_cell(width, 4.6, name + ":", align="L",
                           new_x=XPos.RIGHT, new_y=YPos.TOP)
            pdf.set_font("Sans", "", 9)
            pdf.multi_cell(pdf.w - pdf.r_margin - pdf.get_x(), 4.6,
                           value or " ", **next_line)
            pdf.set_y(max(pdf.get_y(), label_bottom))

    previous = None
    for block in parse_blocks(markdown):
        joined = (previous is not None and block["type"] == "para"
                  and previous["type"] == "para" and block["tight"]
                  and previous.get("tight") and previous.get("in_list"))
        if previous is not None and not joined:
            pdf.ln(2.2)
        x = block_x(block["indent"])
        pdf.set_text_color(0)
        if block["type"] == "heading":
            level = min(block["level"], 3)
            if previous is not None:
                pdf.ln(1.5)
            pdf.set_font("Sans", "B", sizes[level])
            pdf.multi_cell(0, sizes[level] * 0.5,
                           " ".join(block["text"].split()), **next_line)
            if level == 1:
                pdf.set_draw_color(150)
                pdf.line(pdf.l_margin, pdf.get_y() + 0.8,
                         pdf.w - pdf.r_margin, pdf.get_y() + 0.8)
                pdf.ln(1.5)
        elif block["type"] == "para":
            pdf.set_font("Sans", "", 10)
            if block["quote"]:
                pdf.set_text_color(90)
            pdf.set_x(x)
            if block["marker"]:
                marker = "•" if block["marker"] == "-" else block["marker"]
                width = max(pdf.get_string_width(marker) + 2, 5)
                pdf.cell(width, 5, marker)
            pdf.multi_cell(pdf.w - pdf.r_margin - pdf.get_x(), 5,
                           block["text"] or " ", **next_line)
        elif block["type"] == "code":
            pdf.set_font("Mono", "", 8.5)
            pdf.set_fill_color(242)
            pdf.set_x(x)
            pdf.multi_cell(pdf.w - pdf.r_margin - x, 4.2,
                           block["text"] or " ", fill=True, **next_line)
        elif block["type"] == "hr":
            pdf.set_draw_color(150)
            pdf.line(pdf.l_margin, pdf.get_y(), pdf.w - pdf.r_margin,
                     pdf.get_y())
        elif block["type"] == "table":
            rows = records(block)
            if len(block["header"]) <= MAX_PDF_TABLE_COLUMNS:
                pdf.set_font("Sans", "", 9)
                # Column widths follow the mean cell length, so a long
                # evidence column gets most of the page.
                lengths = [sum([len(block["header"][n])]
                               + [len(fields[n][1]) for fields in rows])
                           / (len(rows) + 1)
                           for n in range(len(block["header"]))]
                weights = [min(max(length, 6), 100) for length in lengths]
                pdf.set_x(x)
                with pdf.table(col_widths=weights, line_height=4.6,
                               text_align="LEFT", padding=1.2,
                               width=pdf.w - pdf.r_margin - x,
                               align="LEFT") as table:
                    header_row = table.row()
                    for name in block["header"]:
                        header_row.cell(name)
                    for fields in rows:
                        data_row = table.row()
                        for _, value in fields:
                            data_row.cell(value)
            else:
                for n, fields in enumerate(rows, start=1):
                    if n > 1:
                        pdf.ln(1.5)
                    pdf.set_x(x)
                    pdf.set_font("Sans", "B", 9.5)
                    pdf.cell(0, 5, f"[{n}]", **next_line)
                    labelled(fields, block["indent"] + 1)
        previous = block
    pdf.output(str(path))


# --------------------------------------------------------------------------
# Files

def output_path(md_path: Path, fmt: str, out_dir: Path | None = None) -> Path:
    """<name>.<fmt> next to the .md (labels may contain dots, so no
    with_suffix)."""
    name = md_path.name.removesuffix(".md") + f".{fmt}"
    return (out_dir or md_path.parent) / name


def export(md_path: Path, formats, out_dir: Path | None = None) -> list[Path]:
    """Write md_path as each of `formats` ("txt", "pdf"); return the paths."""
    md_path = Path(md_path)
    markdown = md_path.read_text()
    written = []
    for fmt in dict.fromkeys(formats):
        if fmt not in FORMATS:
            raise ExportError(f"unknown export format {fmt!r}")
        path = output_path(md_path, fmt, out_dir)
        if fmt == "txt":
            path.write_text(to_text(markdown))
        else:
            to_pdf(markdown, path, title=md_path.name.removesuffix(".md"))
        written.append(path)
    return written


def try_export(md_path: Path, formats) -> list[Path]:
    """export() for the agents: print what was written, and on failure only
    warn, because the .md (the record) has already been written."""
    if not formats:
        return []
    try:
        written = export(md_path, formats)
    except Exception as error:  # noqa: BLE001 - never lose the agent's run
        print(f"WARNING: could not export {md_path.name}: {error}",
              file=sys.stderr)
        return []
    for path in written:
        print(f"Wrote {path}")
    return written


def main() -> None:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("reports", type=Path, nargs="+",
                        help="Markdown report(s) to export")
    parser.add_argument("--to", action="append", choices=FORMATS,
                        help="output format, repeatable (default pdf)")
    parser.add_argument("--out-dir", type=Path,
                        help="write here instead of next to each report")
    args = parser.parse_args()
    if args.out_dir:
        args.out_dir.mkdir(parents=True, exist_ok=True)
    status = 0
    for report in args.reports:
        try:
            for path in export(report, args.to or ["pdf"], args.out_dir):
                print(f"Wrote {path}")
        except (ExportError, OSError) as error:
            print(f"ERROR: {report}: {error}", file=sys.stderr)
            status = 1
    sys.exit(status)


if __name__ == "__main__":
    main()
