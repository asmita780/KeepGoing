#fourth step question embadding

import chromadb
from chromadb.utils import embedding_functions


def retrieve_context(
    question: str,
    persist_dir: str = "chroma_db",
    collection_name: str = "pdf_notes",
    model_name: str = "all-MiniLM-L6-v2",
    n_results: int = 4,
    page_num: int | None = None,
) -> list[dict]:
    client = chromadb.PersistentClient(path=persist_dir)
    embed_fn = embedding_functions.SentenceTransformerEmbeddingFunction(model_name=model_name)
    collection = client.get_collection(name=collection_name, embedding_function=embed_fn)

    where = {"page_num": page_num} if page_num is not None else None
    res = collection.query(query_texts=[question], n_results=n_results, where=where)

    hits = []
    for doc, meta, dist in zip(
        res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        hits.append({"text": doc, "metadata": meta, "distance": dist})
    return hits


def build_rag_prompt(question: str, hits: list[dict]) -> str:
    context_blocks = "\n\n".join(
    f"[page={h['metadata']['page_num']}, {h['metadata']['modality']}]\n{h['text']}"
    for h in hits
    )
    return (
        "Answer using ONLY the context below. Cite page numbers. "
        "If the answer is not in the context, say you do not know.\n\n"
        f"Context:\n{context_blocks}\n\n"
        f"Question: {question}"
    )
