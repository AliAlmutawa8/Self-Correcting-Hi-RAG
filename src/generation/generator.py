import ollama
from src.config import GENERATION_MODEL as MODEL


def build_context(chunks):
    """
    Build a single textual context from retrieved chunks.

    Accepts a list of dicts with keys 'source', 'page', 'text' and returns
    a plain string suitable for inclusion in a prompt.
    """

    context_parts = []

    for chunk in chunks:

        context_parts.append(
            f"""
SOURCE: {chunk['source']}
PAGE: {chunk['page']}

CONTENT:
{chunk['text']}
"""
        )

    return "\n\n".join(context_parts)


def generate(question, chunks):
    """
    Synthesize an answer from the question and provided context.

    - question: user query string
    - chunks: list of chunk dicts from retrieval
    Returns the assistant reply as a plain string.
    """

    context = build_context(chunks)

    prompt = f"""
You are a helpful assistant answering using provided context.

You MUST:
- Use all relevant information from the context
- Give detailed explanations when supported
- Combine information across chunks if needed
- Do NOT be unnecessarily brief
- Do NOT repeat the context verbatim

If the context fully supports the answer, be confident and thorough.

If partially supported, explain clearly what is known and unknown.

Context:
{context}

Question:
{question}

Answer:
"""

    response = ollama.chat(
        model=MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"]


if __name__ == "__main__":

    from retrieval.retriever import retrieve

    question = input("Question: ")

    docs = retrieve(
        question,
        k=10
    )

    answer = generate(
        question,
        docs
    )

    print("\nANSWER\n")
    print(answer)