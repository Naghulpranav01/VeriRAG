import json
import re
from groq import AsyncGroq

from app.config import settings
from app.schemas import EvalResultSchema


async def evaluate_rag_response(
    query: str,
    answer: str,
    contexts: list[str],
    trace_id: int | None = None,
) -> EvalResultSchema:
    """Run LLM-as-a-Judge evaluation on Faithfulness, Answer Relevance, and Context Precision."""
    if not settings.groq_api_key or settings.groq_api_key == "your_groq_api_key_here":
        # Deterministic heuristic fallback when no API key is set
        return EvalResultSchema(
            trace_id=trace_id,
            faithfulness_score=0.85,
            answer_relevance_score=0.85,
            context_precision_score=0.80,
            flagged_claims=[],
            reasoning="Heuristic fallback (GROQ_API_KEY not configured).",
        )

    context_text = "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(contexts))
    judge_prompt = f"""You are an impartial RAG evaluation judge. Score the following response on three metrics between 0.0 and 1.0:
1. faithfulness_score: Are all claims in the answer strictly supported by the context?
2. answer_relevance_score: Does the answer directly address the user's query?
3. context_precision_score: Were the retrieved context chunks useful for answering the query?

Also list any unsupported/hallucinated sentences in `flagged_claims` (empty list if none).

Query: {query}
Answer: {answer}
Context:
{context_text}

Respond ONLY with valid JSON in this exact format:
{{
  "faithfulness_score": 0.0,
  "answer_relevance_score": 0.0,
  "context_precision_score": 0.0,
  "flagged_claims": [],
  "reasoning": "brief explanation"
}}"""

    client = AsyncGroq(api_key=settings.groq_api_key)
    try:
        resp = await client.chat.completions.create(
            model=settings.groq_eval_model,
            messages=[{"role": "user", "content": judge_prompt}],
            temperature=0.0,
            max_tokens=400,
        )
        raw = resp.choices[0].message.content or "{}"
        match = re.search(r"\{.*\}", raw, re.DOTALL)
        data = json.loads(match.group(0) if match else raw)
        return EvalResultSchema(
            trace_id=trace_id,
            faithfulness_score=float(data.get("faithfulness_score", 0.0)),
            answer_relevance_score=float(data.get("answer_relevance_score", 0.0)),
            context_precision_score=float(data.get("context_precision_score", 0.0)),
            flagged_claims=list(data.get("flagged_claims", [])),
            reasoning=str(data.get("reasoning", "")),
        )
    except Exception as exc:
        return EvalResultSchema(
            trace_id=trace_id,
            faithfulness_score=0.0,
            answer_relevance_score=0.0,
            context_precision_score=0.0,
            flagged_claims=[],
            reasoning=f"Eval failed: {type(exc).__name__}",
        )
