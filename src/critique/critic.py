import json
import re
import ollama
from src.config import CRITIC_MODEL as MODEL
import logging

logger = logging.getLogger(__name__)


def build_context(chunks):
    """
    Create a short context summary from retrieved chunks for critique.

    Returns a human-readable string that the critic model will evaluate.
    """

    context_parts = []

    for chunk in chunks:
        # be explicit about expected keys to avoid KeyError later
        src = chunk.get("source", "unknown")
        page = chunk.get("page", -1)
        text = chunk.get("text", "")
        context_parts.append(f"SOURCE: {src} | PAGE: {page}\n{text}")

    return "\n\n".join(context_parts)


def critique(question, answer, chunks):
    """
    Call the critic model to evaluate how well `answer` is supported by `chunks`.

    Returns a dict:
    {
      "confidence": int(0-100),
      "supported": bool,
      "missing_information": bool,
      "needs_retry": bool,
      "reason": str
    }

    Falls back to a simple heuristic when the model call fails.
    """
    context = build_context(chunks)
    logger.debug("Critiquing answer for question: %s", question)

    prompt = f"""
You are an automated critic. Return ONLY valid JSON (no surrounding commentary).
Schema:
{{
  "confidence": integer between 0 and 100,
  "supported": boolean,
  "missing_information": boolean,
  "needs_retry": boolean,
  "reason": string (short explanation)
}}

Question:
{question}

Answer:
{answer}

Context (relevant retrieved chunks):
{context}

Please produce the JSON described above.
"""

    # Try model call first
    try:
        resp = ollama.chat(model=MODEL, messages=[{"role": "user", "content": prompt}])
        content = resp.get("message", {}).get("content", "")
        # try parse JSON directly, fallback to first {...} block
        try:
            data = json.loads(content)
        except Exception:
            m = re.search(r"\{.*\}", content, re.S)
            if m:
                data = json.loads(m.group(0))
            else:
                raise

        confidence = int(data.get("confidence", 50))
        supported = bool(data.get("supported", confidence >= 75))
        missing_information = bool(data.get("missing_information", not supported))
        needs_retry = bool(data.get("needs_retry", confidence < 75))
        reason = str(data.get("reason", "")).strip()

        result = {
            "confidence": max(0, min(100, confidence)),
            "supported": supported,
            "missing_information": missing_information,
            "needs_retry": needs_retry,
            "reason": reason or "No reason provided by critic"
        }
        logger.debug("Critique result (model): %s", result)
        return result

    except Exception as e:
        logger.exception("Critic model failed, falling back to heuristic: %s", e)

    # Heuristic fallback: check overlap of answer with context snippets
    snippets = [ (c.get("text") or "")[:200] for c in chunks ]
    overlap_count = sum(1 for s in snippets if s and s in (answer or ""))
    supported = overlap_count > 0
    confidence = 80 if supported else 30
    missing_information = not supported
    needs_retry = not supported
    reason = "Heuristic: matched context snippets" if supported else "Heuristic: no overlap with retrieved context"

    result = {
        "confidence": confidence,
        "supported": supported,
        "missing_information": missing_information,
        "needs_retry": needs_retry,
        "reason": reason
    }
    logger.debug("Critique result (heuristic): %s", result)
    return result


def should_retry(
    critique_result,
    threshold=75
):
    """
    Decide whether to perform a retry based on the critique result.

    Returns True when confidence is below threshold or critique indicates a retry.
    """

    if critique_result is None:
        return True
    confidence = critique_result.get("confidence", 0)
    return confidence < threshold or critique_result.get("needs_retry", False)


def improve_query(question, critique_reason):
    """
    Produce a slightly rewritten query intended to fetch better evidence.

    For now this does a simple heuristic rewrite; replace with model-based
    rewriting for better results.
    """

    return f"{question} — clarify: {critique_reason}"


if __name__ == "__main__":

    sample_question = (
        "How do transformers work?"
    )

    sample_answer = (
        "Transformers use self-attention."
    )

    sample_chunks = [
        {
            "source": "transformers.pdf",
            "page": 7,
            "text":
            "The Transformer architecture "
            "relies entirely on attention mechanisms."
        }
    ]

    result = critique(
        sample_question,
        sample_answer,
        sample_chunks
    )

    print(result)

    print(
        "\nRetry?",
        should_retry(result)
    )