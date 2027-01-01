# 3rf step -> converting chunks into vectors(embadding) + storing those vectors in chromadb's collection (both works are done in chromadb)

from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

from pdf_extraction_ocr import get_text_from_pdf
from chunking import build_university_chunks


from chunking import ChunkRecord


def store_records_in_chroma(
    records: list[ChunkRecord],
    persist_dir: str = "chroma_db",
    collection_name: str = "pdf_notes",
    model_name: str = "all-MiniLM-L6-v2",
    reset_collection: bool = False,
) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(Path(persist_dir)))
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)

    if reset_collection:
        try:
            client.delete_collection(name=collection_name)
        except Exception:
            pass

    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
    )

    ids = [r.chunk_id for r in records]
    documents = [r.text for r in records]
    metadatas = [r.metadata for r in records]

    batch_size = 64
    for start in range(0, len(records), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    return collection



if __name__ == "__main__":
    based_dic = Path(__file__).resolve().parent.parent
    file_path = based_dic / "docs" / "notes.pdf"
    pages_data = get_text_from_pdf(file_path)

    records = build_university_chunks(
        pages_data,
        college_id="vvit",
        department="bca",
        course_code="BCA-401",
        doc_id="notes.pdf",
        doc_version="v1",
        visibility="dept_only",
    )

    # First run with the new chunker: wipes old chunk_0, chunk_1 entries
    store_records_in_chroma(records, reset_collection=False)
