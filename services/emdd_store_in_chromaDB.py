# third step embadding + chromadb

from pathlib import Path
import chromadb
from chromadb.utils import embedding_functions

from KeepGoing.services.pdf_extraction_ocr import get_text_from_pdf
from KeepGoing.services.text_spliter import chunk_pages # Your untouched chunking output


def store_chunks_in_chroma(
    chunks: list,
    persist_dir: str = "chroma_db",
    collection_name: str = "pdf_notes",
    model_name: str = "all-MiniLM-L6-v2",
) -> chromadb.Collection:
    client = chromadb.PersistentClient(path=str(Path(persist_dir)))
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
    collection = client.get_or_create_collection(
        name=collection_name,
        embedding_function=embed_fn,
    )

    documents: list[str] = []
    metadatas: list[dict] = []
    ids: list[str] = []

    for i, chunk in enumerate(chunks):
        text = chunk["text"] if isinstance(chunk, dict) else chunk.text
        page_num = chunk["page_num"] if isinstance(chunk, dict) else chunk.page_num
        modality = (
            chunk.get("modality", "unknown")
            if isinstance(chunk, dict)
            else getattr(chunk, "modality", "unknown")
        )

        documents.append(text)
        metadatas.append({"page_num": int(page_num), "modality": str(modality)})
        ids.append(f"chunk_{i}")

    batch_size = 64
    for start in range(0, len(documents), batch_size):
        end = start + batch_size
        collection.upsert(
            ids=ids[start:end],
            documents=documents[start:end],
            metadatas=metadatas[start:end],
        )

    return collection


def query_chroma(collection: chromadb.Collection, question: str, n_results: int = 4) -> None:
    results = collection.query(query_texts=[question], n_results=n_results)
    for doc, meta, dist in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0],
    ):
        print(f"[page={meta['page_num']} modality={meta['modality']} dist={dist:.3f}]")
        print(doc[:200], "\n")




if __name__ == "__main__":
    based_dic = Path(__file__).resolve().parent.parent
    file_path = based_dic / "docs" / "notes.pdf"
    text = get_text_from_pdf(file_path)
    chunks = chunk_pages(text)
    
    col = store_chunks_in_chroma(chunks)
    query_chroma(col, "What does the diagram on page 74 show?")
