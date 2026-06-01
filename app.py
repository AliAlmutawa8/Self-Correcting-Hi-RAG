from src.logging_config import setup_logging

setup_logging()

from src.retrieval.retriever import retrieve
from src.generation.generator import generate

from src.critique.critic import (
    critique,
    should_retry,
    improve_query
)

from src.config import (
    TOP_K_RETRIEVAL,
    TOP_K_RERANK,
    CONFIDENCE_THRESHOLD
)

RETRIEVAL_K = TOP_K_RETRIEVAL
RERANK_TOP = TOP_K_RERANK


def answer_question(question):
    """
    Hi-RAG pipeline.
    """

    print("\n[1] Retrieving documents...")

    docs = retrieve(
        question,
        k=RETRIEVAL_K
    )

    print("[2] Generating answer...")

    answer = generate(
        question,
        docs
    )

    print("[3] Critiquing answer...")

    evaluation = critique(
        question,
        answer,
        docs
    )

    print(f"Confidence: {evaluation['confidence']}")

    if not should_retry(evaluation, CONFIDENCE_THRESHOLD):
        return answer, evaluation

    print("\n[4] Low confidence. Retrying...")

    improved_query = improve_query(
        question,
        evaluation["reason"]
    )

    print(f"\nImproved Query:\n{improved_query}")

    docs_retry = retrieve(
        improved_query,
        k=RETRIEVAL_K
    )

    answer_retry = generate(
        improved_query,
        docs_retry
    )

    evaluation_retry = critique(
        improved_query,
        answer_retry,
        docs_retry
    )

    print(f"New Confidence: {evaluation_retry['confidence']}")

    if evaluation_retry["confidence"] > evaluation["confidence"]:
        return answer_retry, evaluation_retry

    return answer, evaluation


def display_sources(docs):
    print("\nSources Used:")

    seen = set()

    for doc in docs:
        key = (doc["source"], doc.get("page", -1))

        if key in seen:
            continue

        seen.add(key)

        print(f"- {doc['source']} (page {doc.get('page', -1)})")


def main():
    print("=" * 50)
    print("Hi-RAG")
    print("=" * 50)

    while True:
        question = input("\nQuestion (or 'quit'): ").strip()

        if question.lower() in {"quit", "exit", "q"}:
            break

        try:
            answer, evaluation = answer_question(question)

            print("\n" + "=" * 50)
            print("ANSWER")
            print("=" * 50)
            print(answer)

            print("\n" + "=" * 50)
            print("EVALUATION")
            print("=" * 50)

            print(f"Confidence: {evaluation['confidence']}")
            print(f"Supported: {evaluation.get('supported', None)}")
            print(f"Missing Info: {evaluation.get('missing_information', None)}")
            print(f"Reason: {evaluation.get('reason', '')}")

        except Exception as e:
            print(f"\nError: {e}")


if __name__ == "__main__":
    main()