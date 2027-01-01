# step2 -> spliting all the text of pdf into small chunks using recursive spliter method

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import re
from typing import Any
from pathlib import Path
from pdf_extraction_ocr import get_text_from_pdf

@dataclass(frozen=True)
class ChunkRecord:
    chunk_id: str
    text: str
    metadata: dict[str, Any]


_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f]")
_MULTI_SPACE_RE = re.compile(r"[ \t]+")
_MULTI_NL_RE = re.compile(r"\n{3,}")
_ALNUM_RE = re.compile(r"[A-Za-z0-9]")

# Lightweight prompt-injection markers to neutralize from untrusted PDFs/OCR
_INJECTION_PATTERNS = (
    re.compile(r"ignore\s+(all\s+)?(previous|prior|above)\s+instructions", re.I),
    re.compile(r"system\s+prompt\s*:", re.I),
    re.compile(r"<\s*/?\s*(system|assistant|tool_call)\s*>", re.I),
)


def _sanitize_text(text: str, *, is_ocr: bool) -> str:
    cleaned = _CONTROL_CHARS_RE.sub("", text or "")
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    cleaned = _MULTI_SPACE_RE.sub(" ", cleaned)
    cleaned = _MULTI_NL_RE.sub("\n\n", cleaned).strip()

    if not cleaned:
        return ""

    # Drop tiny/garbled OCR fragments (axis ticks, borders, stray symbols)
    if is_ocr:
        alnum_count = len(_ALNUM_RE.findall(cleaned))
        if alnum_count < 8 or (alnum_count / max(len(cleaned), 1)) < 0.25:
            return ""

    safe_lines: list[str] = []
    for line in cleaned.split("\n"):
        if any(pat.search(line) for pat in _INJECTION_PATTERNS):
            safe_lines.append("[REDACTED_INSTRUCTION_LINE]")
        else:
            safe_lines.append(line)
    return "\n".join(safe_lines).strip()


def _recursive_split(text: str, max_chars: int = 750, overlap: int = 80) -> list[str]:
    if len(text) <= max_chars:
        return [text]

    separators = ("\n\n", "\n", ". ", "? ", "! ", "; ", " ")
    chunks: list[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(start + max_chars, n)
        if end < n:
            split_pos = -1
            floor = start + max_chars // 2
            for sep in separators:
                idx = text.rfind(sep, floor, end)
                if idx != -1:
                    split_pos = idx + len(sep)
                    break
            if split_pos > start:
                end = split_pos

        piece = text[start:end].strip()
        if piece:

            chunks.append(piece)

        if end >= n:
            break
        start = max(end - overlap, start + 1)

    return chunks


def build_university_chunks(
    pages_data: list[dict[str, Any]],
    *,
    college_id: str,
    department: str,
    course_code: str,
    doc_id: str,
    doc_version: str = "v1",
    visibility: str = "dept_only",
    max_chars: int = 750,
    overlap: int = 80,
) -> list[ChunkRecord]:
    """
    Build deterministic, access-tagged chunks directly from `pages_data`.

    Expected item format:
      {"page_num": int, "type": "digital" | "ocr", "text": str}
    """
    if not all(v.strip() for v in (college_id, department, course_code, doc_id)):
        raise ValueError("college_id, department, course_code, and doc_id are required.")

    records: list[ChunkRecord] = []
    doc_hash = hashlib.sha256(
        f"{college_id}|{department}|{course_code}|{doc_id}|{doc_version}".encode()
    ).hexdigest()[:12]

    for entry in pages_data:
        page_num = int(entry["page_num"])
        modality = str(entry.get("type", "unknown")).strip().lower()
        raw_text = str(entry.get("text") or "")

        clean_text = _sanitize_text(raw_text, is_ocr=(modality == "ocr"))
        if not clean_text:
            continue

        pieces = _recursive_split(clean_text, max_chars=max_chars, overlap=overlap)
        total_pieces = len(pieces)

        for idx, piece in enumerate(pieces):
            header = (
                f"[Course: {course_code} | Doc: {doc_id} | "
                f"Page: {page_num} | Source: {modality}]"
            )
            contextual_text = f"{header}\n{piece}"
            content_digest = hashlib.sha256(contextual_text.encode()).hexdigest()[:16]
            chunk_id = f"{doc_hash}_p{page_num:03d}_{modality}_{idx:02d}_{content_digest}"

            metadata = {
                "college_id": college_id,
                "department": department,
                "course_code": course_code,
                "doc_id": doc_id,
                "doc_version": doc_version,
                "visibility": visibility,
                "page_num": page_num,
                "modality": modality,
                "chunk_index": idx,
                "total_page_modality_chunks": total_pieces,
                "content_sha256": content_digest,
            }
            records.append(ChunkRecord(chunk_id=chunk_id, text=contextual_text, metadata=metadata))

    return records


if __name__ == "__main__":
    # Example matching your exact `pages_data.append(...)` format
    base_dir = Path(__file__).resolve().parent.parent
    file_path = base_dir/"docs"/"notes.pdf"
    page_text = get_text_from_pdf(file_path)

    chunks = build_university_chunks(
        page_text,
        college_id="vvit",
        department="bca",
        course_code="BCA-401",
        doc_id="notes.pdf",
        doc_version="v1",
        visibility="dept_only",
    )

    print(f"Total chunks created: {len(chunks)}\n")
    for i, rec in enumerate(chunks, start=1):
        print(f"=== Chunk {i} ===")
        print("ID:", rec.chunk_id)
        print("Metadata:", rec.metadata)
        print("Text:\n" + rec.text + "\n")

    import json
    from dataclasses import asdict
    from pathlib import Path

    Path("debug_chunks.json").write_text(
        json.dumps([asdict(r) for r in chunks], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print("Saved debug_chunks.json")

