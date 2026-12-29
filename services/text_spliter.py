# second step

from KeepGoing.services.pdf_extraction_ocr import get_text_from_pdf
from pathlib import Path

def chunk_pages(pages_data: list[dict], chunk_size: int = 800, overlap: int = 120,) -> list[dict]:
    if overlap >= chunk_size:
        raise ValueError("overlap must be smaller than chunk_size")

    chunks = []
    chunk_id = 0
    # step = chunk_size - overlap

    for page_item in pages_data:
        text = (page_item.get("text") or "").strip()
        if not text:
            continue

        start = 0
        text_len = len(text)

        while start < text_len:
            end = min(start + chunk_size, text_len)

            # Try not to cut right in the middle of a word if not at the end
            if end < text_len:
                space_pos = text.rfind(" ", start, end)
                if space_pos > start + (chunk_size // 2):
                    end = space_pos

            chunk_text = text[start:end].strip()
            if chunk_text:
                chunk_id += 1
                chunks.append({
                    "chunk_id": chunk_id,
                    "page_num": page_item["page_num"],
                    "source_type": page_item["type"],
                    "text": chunk_text,
                })

            if end >= text_len:
                break

            start = max(0, end - overlap)

    return chunks



if __name__ == "__main__":
    base_dir = Path(__file__).resolve().parent.parent # root
    file_path = base_dir / "docs" / "notes.pdf"

    text = get_text_from_pdf(file_path)

    chunks = chunk_pages(text)

    print(f"Total number of chunks: {len(chunks)}")
    print(f"Chunk content: ...............\n")
    for chunk in chunks:
        print(f"{chunk}\n*****************************************\n")
