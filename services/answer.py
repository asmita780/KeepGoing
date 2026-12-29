# connect to dummy_llm (print rag output)

from collections.abc import Callable
from KeepGoing.services.retriever import retrieve_context, build_rag_prompt


def format_citations(hits: list[dict]) -> list[str]:
    seen: set[tuple[int, str]] = set()
    citations: list[str] = []
    for h in hits:
        meta = h["metadata"]
        key = (int(meta["page_num"]), str(meta["modality"]))
        if key not in seen:
            seen.add(key)
            citations.append(f"p.{key[0]} ({key[1]})")
    return citations


def answer_question(
    question: str,
    llm_generate: Callable[[str], str],
    n_results: int = 4,
    page_num: int | None = None,
    max_distance: float | None = None,
) -> dict:
    hits = retrieve_context(
        question=question,
        n_results=n_results,
        page_num=page_num,
    )

    if max_distance is not None:
        hits = [h for h in hits if h["distance"] <= max_distance]

    if not hits:
        return {
            "answer": "I could not find relevant context in the indexed PDF.",
            "citations": [],
            "hits": [],
        }

    prompt = build_rag_prompt(question, hits)
    answer = llm_generate(prompt).strip()

    return {
        "answer": answer,
        "citations": format_citations(hits),
        "hits": hits,
    }


if __name__ == "__main__":
    question = "What does the scanned diagram on page 74 show?"

    def dummy_llm(prompt: str) -> str:
        print("\n=== PROMPT SENT TO LLM ===")
        print(prompt)
        return "Connect your LLM client inside llm_generate(prompt) to generate answers."

    result = answer_question(
        question=question,
        llm_generate=dummy_llm,
        n_results=4,
    )

    print("\n=== RETRIEVED CHUNKS ===")
    for i, h in enumerate(result["hits"], start=1):
        meta = h["metadata"]
        print(f"\n--- Chunk {i} | Page {meta['page_num']} | Distance: {h['distance']:.3f} ---")
        print(h["text"])

    print("\n=== FINAL ANSWER ===")
    print(result["answer"])
    print("Citations:", ", ".join(result["citations"]))
