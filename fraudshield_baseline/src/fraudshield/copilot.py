from __future__ import annotations

import json
import os
from typing import Any

from dotenv import load_dotenv


load_dotenv()


COPILOT_INSTRUCTIONS = """You are an assistant for a financial-fraud analyst.
Summarize only the evidence supplied in the case context. Do not claim that a
transaction or person is fraudulent. Do not infer the hidden meaning of
anonymized fields. Clearly distinguish model evidence from facts. Recommend
the next human investigation step, and state when evidence is insufficient.
Refer to the supplied model value as a model risk score, not a calibrated fraud
probability. Do not expose full card identifiers; use the masked values given.
Keep the response concise and use these sections: Assessment, Evidence,
Recommended next step, Caveat. Use plain Markdown headings and bullet lists.
Do not use HTML tags, HTML break tags, or Markdown tables."""

CARD_FIELDS = {"card1", "card2", "card3", "card5"}


def mask_card_identifier(value: Any) -> Any:
    """Mask a card-related identifier while retaining the final four characters."""
    if value is None or (isinstance(value, float) and value != value):
        return value
    text = str(int(value)) if isinstance(value, float) and value.is_integer() else str(value)
    return f"****{text[-4:]}" if len(text) >= 4 else "****"


def build_case_context(
    transaction: dict[str, Any],
    score: float,
    action: str,
    reasons: list[dict[str, Any]],
) -> dict[str, Any]:
    """Build the allow-listed context sent to a language model."""
    safe_transaction = {
        key: mask_card_identifier(value) if key in CARD_FIELDS else value
        for key, value in transaction.items()
        if key in {"TransactionID", "TransactionAmt", "TransactionDT", "card1", "card2", "card3", "card5", "addr1", "addr2", "dist1", "dist2", "C1", "C2", "C13", "D1", "D2", "V1", "V2"}
    }
    return {
        "transaction": safe_transaction,
        "model_score": round(float(score), 6),
        "recommended_action": action,
        "reason_codes": reasons,
    }


def local_case_summary(context: dict[str, Any]) -> str:
    """Safe offline fallback that does not require an API key."""
    action = context["recommended_action"]
    score = context["model_score"]
    reasons = context["reason_codes"]
    evidence = " ".join(reason["message"] for reason in reasons[:3])
    return (
        f"Assessment: {action} is recommended by the current risk policy; the model risk score is {score:.3f}.\n\n"
        f"Evidence: {evidence}\n\n"
        "Recommended next step: Compare this transaction with recent activity associated with the available card, address, and device or identity signals.\n\n"
        "Caveat: This is model evidence, not proof of fraud. Several features are anonymized and require human review."
    )


def clean_case_summary(summary: str) -> str:
    """Normalize common model formatting artifacts before rendering in Streamlit."""
    return (
        summary.replace("\\<br>", "\n")
        .replace("<br>", "\n")
        .replace("<br/>", "\n")
        .replace("<br />", "\n")
    )


def generate_case_summary(context: dict[str, Any], model: str | None = None) -> str:
    """Generate a grounded summary with Groq when configured."""
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        return local_case_summary(context)

    try:
        from groq import Groq

        client = Groq(api_key=api_key)
        response = client.chat.completions.create(
            model=model or os.getenv("FRAUDSHIELD_GROQ_MODEL", "openai/gpt-oss-120b"),
            messages=[
                {"role": "system", "content": COPILOT_INSTRUCTIONS},
                {"role": "user", "content": json.dumps(context, ensure_ascii=False, default=str)},
            ],
            temperature=0.2,
            max_completion_tokens=700,
        )
        content = response.choices[0].message.content
        return clean_case_summary(content) if content else local_case_summary(context)
    except Exception as error:  # Keep analyst workflow available if the API is unavailable.
        return local_case_summary(context) + f"\n\n[AI service unavailable: {type(error).__name__}]"
