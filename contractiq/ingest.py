"""Contract loading and clause-level chunking."""
import bisect
import re
from dataclasses import dataclass
from pathlib import Path

SUPPORTED_EXTENSIONS = {".pdf", ".txt", ".md"}

# A clause starts at a numbered heading ("7.", "7.2", "7.2.1)") or an ARTICLE/SECTION line.
HEADING = re.compile(
    r"^[ \t]*(?:#+[ \t]*)?(?:(?:ARTICLE|Article|SECTION|Section)[ \t]+(?P<roman>[0-9IVXLC]+(?:\.\d+)*)"
    r"|(?P<num>\d{1,2}(?:\.\d{1,2}){0,3})[.)]?)[ \t]*[.:\-–]?[ \t]*(?P<title>[^\n]*)$",
    re.MULTILINE,
)


class UnsupportedDocument(ValueError):
    pass


@dataclass
class ParsedDocument:
    text: str
    page_starts: list[int]  # char offset where each page begins

    def page_of(self, offset: int) -> int:
        return bisect.bisect_right(self.page_starts, offset)  # 1-based


@dataclass
class Chunk:
    idx: int
    section: str
    heading: str
    text: str
    page: int
    start: int
    end: int


def parse(data: bytes, filename: str) -> ParsedDocument:
    suffix = Path(filename).suffix.lower()
    if suffix == ".pdf" or data[:5] == b"%PDF-":
        import fitz

        try:
            doc = fitz.open(stream=data, filetype="pdf")
        except Exception as exc:
            raise UnsupportedDocument(f"Could not open PDF: {exc}") from exc
        pages = [page.get_text("text") for page in doc]
        doc.close()
    elif suffix in {".txt", ".md"}:
        text = data.decode("utf-8", errors="replace")
        pages = text.split("\f")  # form feed = page break, if present
    else:
        raise UnsupportedDocument(f"Unsupported file type {suffix!r}; use {sorted(SUPPORTED_EXTENSIONS)}")

    starts, parts, pos = [], [], 0
    for page in pages:
        page = page.replace("\r\n", "\n").strip("\n") + "\n"
        starts.append(pos)
        parts.append(page)
        pos += len(page)
    text = "".join(parts)
    if not text.strip():
        raise UnsupportedDocument("No text found (scanned PDFs need OCR first)")
    return ParsedDocument(text=text, page_starts=starts)


def _split_long(start: int, end: int, text: str, max_chars: int) -> list[tuple[int, int]]:
    """Split [start, end) at paragraph, then sentence boundaries so pieces fit max_chars."""
    if end - start <= max_chars:
        return [(start, end)]
    pieces, cursor = [], start
    while end - cursor > max_chars:
        window = text[cursor:cursor + max_chars]
        cut = max(window.rfind("\n\n"), window.rfind(". "), window.rfind("; "))
        cut = cut + 1 if cut > max_chars // 3 else max_chars
        pieces.append((cursor, cursor + cut))
        cursor += cut
    pieces.append((cursor, end))
    return pieces


def chunk(doc: ParsedDocument, max_chars: int = 1500) -> list[Chunk]:
    text = doc.text
    heads = list(HEADING.finditer(text))
    # Skip numbers that are really list items inside prose (e.g. "30 days"): headings need a title or a dot.
    heads = [m for m in heads if (m.group("title") or "").strip() or m.group("roman")]
    bounds = [(m.start(), m) for m in heads]
    if not bounds or bounds[0][0] > 0:
        bounds.insert(0, (0, None))  # preamble before the first heading

    chunks: list[Chunk] = []
    titles: dict[str, str] = {}
    for i, (start, match) in enumerate(bounds):
        end = bounds[i + 1][0] if i + 1 < len(bounds) else len(text)
        if not text[start:end].strip():
            continue
        if match is None:
            section, heading = "preamble", "Preamble"
        else:
            section = match.group("num") or match.group("roman")
            title = (match.group("title") or "").strip().rstrip(".")
            top = section.split(".")[0]
            if "." not in section and len(title) <= 80:
                titles[top] = title  # "3. Fees and Payment" names its sub-clauses 3.1, 3.2, ...
                heading = title
            else:
                heading = titles.get(top) or title[:80] or f"Section {section}"
        if match is not None and "\n" not in text[start:end].strip():
            if "." not in section and len(heading) <= 80:
                continue  # a bare heading line; its title is carried by the sub-clauses
        for piece_start, piece_end in _split_long(start, end, text, max_chars):
            body = text[piece_start:piece_end].strip()
            if body:
                chunks.append(Chunk(len(chunks), section, heading[:255], body, doc.page_of(piece_start),
                                    piece_start, piece_end))
    return chunks
