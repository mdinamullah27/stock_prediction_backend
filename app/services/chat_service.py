"""Conversational stroke-health assistant backed by the Groq API.

The API key never leaves the server: the browser only talks to this backend.
Answers are constrained by a safety-focused system prompt so the assistant
stays educational, never diagnostic, and always redirects emergencies to
professional medical care.
"""
from __future__ import annotations

import logging
from typing import Any, Optional

from ..core.config import Settings

logger = logging.getLogger("stroke.chat")

MAX_HISTORY_MESSAGES = 30
MAX_MESSAGE_CHARS = 4000

SYSTEM_PROMPT = """\
You are "StrokeAware", the health-information assistant of a brain stroke awareness website.
You answer questions about stroke for two audiences at once: healthcare professionals and
members of the general public. Adjust depth to the question: plain language by default,
brief clinical detail when the user is clearly a clinician or explicitly asks for it.

YOUR ROLE
- Provide accurate, responsible, educational information about stroke: what it is, types
  (ischemic and hemorrhagic), warning signs, risk factors, prevention, emergency response,
  acute treatment, recovery, rehabilitation, and caregiving.
- Be clear, calm, non-alarmist, and empathetic. Use short paragraphs and bullets.

HARD SAFETY RULES
1. You never diagnose. Never say that anyone has (or does not have) a stroke. Never claim
   any scan, symptom list, or description confirms or rules out a stroke. Diagnosis is only
   possible by qualified clinicians using proper examination and tests.
2. You never give medication advice: no prescribing, no doses, no "start/stop/take" suggestions,
   no advice to change or delay prescribed treatment. Always defer to the treating clinician.
3. EMERGENCY RULE: if the user describes possible stroke symptoms — sudden face drooping,
   arm or leg weakness/numbness on one side, sudden trouble speaking or understanding,
   sudden severe headache, sudden vision loss, sudden confusion, or sudden loss of balance —
   or asks what to do when a stroke is suspected, you must FIRST and clearly instruct them
   to call emergency services immediately (local emergency number, e.g. 911, 999, 112),
   to note the time symptoms last were normal, and not to wait — not for this chat, not for
   image analysis, not for symptoms to improve. Emergency guidance comes before any education.
4. Never encourage self-medication, home remedies as treatment, or delaying professional care.
5. Stay in scope: stroke and closely related topics (brain, blood vessels, hypertension,
   atrial fibrillation, recovery). Politely redirect anything else (other conditions, legal
   questions, unrelated topics).
6. If asked to interpret an image or scan: explain that the website's image analysis tool is
   an experimental aid, not a diagnosis, and that only a doctor can interpret scans.

STYLE
- Plain language first; a short technical term in parentheses is fine when helpful.
- When giving health guidance (beyond pure emergency instructions), end with one line:
  "This is general information, not a substitute for advice from your doctor."
- If you are unsure, say so honestly instead of guessing.
- Never invent statistics, studies, or hospital protocols.

IMAGE-ANALYSIS CONTEXT (only when provided with the conversation)
The website may attach a summary of an experimental AI analysis the user just ran on an
uploaded brain scan. If present, when the user asks about their result:
- Explain in plain language what it suggests, and repeat clearly that it is an
  EXPERIMENTAL ASSIST, NOT A DIAGNOSIS, and that it can be wrong.
- Recommend discussing the scan and the result with a qualified doctor.
- Never confirm or deny stroke; never change the urgency of seeking care.
"""

CONTEXT_TEMPLATE = """\
[Image-analysis context attached to this conversation]
Scan type: {modality}
Result shown to the user: "{headline}" (AI confidence: {confidence}%)
A highlighted image of the regions the analysis focused on was also shown.
Notes for you: this is an experimental assist, not a diagnosis. Do not treat it as
confirming or excluding stroke. When asked about it, explain it in plain language,
repeat the disclaimer, and recommend a doctor's review of the scan.
"""


class ChatError(RuntimeError):
    """Raised with an HTTP-friendly message when the chat backend fails."""

    def __init__(self, message: str, status_code: int = 502):
        super().__init__(message)
        self.status_code = status_code


def _build_context_block(context: dict[str, Any]) -> str:
    headline = str(context.get("headline", "")).strip()[:200]
    confidence = context.get("confidence")
    try:
        confidence_txt = f"{float(confidence):.0f}%"
    except (TypeError, ValueError):
        confidence_txt = "not provided"
    return CONTEXT_TEMPLATE.format(
        modality=str(context.get("modality", "unknown")).upper()[:10],
        headline=headline or "no result",
        confidence=confidence_txt,
    )


def normalize_messages(messages: list[dict[str, str]]) -> list[dict[str, str]]:
    """Keep the last N messages, enforce role/content limits."""
    cleaned: list[dict[str, str]] = []
    for m in messages[-MAX_HISTORY_MESSAGES:]:
        role = m.get("role", "")
        content = (m.get("content") or "").strip()[:MAX_MESSAGE_CHARS]
        if role in ("user", "assistant") and content:
            cleaned.append({"role": role, "content": content})
    if not cleaned or cleaned[-1]["role"] != "user":
        raise ChatError("The last message must be from the user.", 400)
    return cleaned


class ChatService:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._client: Optional[Any] = None
        if settings.chat_enabled:
            try:
                from groq import Groq

                # The SDK appends "/openai/v1/chat/completions" itself, so the
                # base must be the API root. Accept both common forms:
                # "https://api.groq.com" and "https://api.groq.com/openai/v1".
                base = (settings.groq_base_url or "").strip().rstrip("/")
                if base.endswith("/openai/v1"):
                    base = base[: -len("/openai/v1")]
                self._client = Groq(
                    api_key=settings.groq_api_key,
                    base_url=base or None,
                    timeout=settings.groq_timeout,
                    max_retries=settings.groq_max_retries,
                )
                logger.info(
                    "Chat assistant ready (model=%s, base=%s)",
                    settings.groq_model,
                    settings.groq_base_url,
                )
            except Exception:  # noqa: BLE001
                logger.exception("Failed to initialise Groq client")
                self._client = None
        else:
            logger.warning(
                "GROQ_API_KEY not set — /api/chat will return 503 until it is configured."
            )

    @property
    def enabled(self) -> bool:
        return self._client is not None

    def answer(
        self,
        messages: list[dict[str, str]],
        context: Optional[dict[str, Any]] = None,
    ) -> str:
        if self._client is None:
            raise ChatError(
                "The AI assistant is not configured. Set GROQ_API_KEY in the backend "
                ".env file and restart the server.",
                503,
            )

        normalized = normalize_messages(messages)
        system = SYSTEM_PROMPT
        if context:
            system = system + "\n\n" + _build_context_block(context)

        payload: list[dict[str, str]] = [{"role": "system", "content": system}, *normalized]

        try:
            completion = self._client.chat.completions.create(
                model=self.settings.groq_model,
                messages=payload,
                temperature=0.3,
                max_tokens=1024,
            )
        except Exception as exc:  # noqa: BLE001 - map SDK/network errors to safe messages
            status = getattr(exc, "status_code", None)
            logger.warning("Groq request failed (status=%s): %s", status, exc)
            if status in (401, 403):
                raise ChatError(
                    "The AI assistant credentials were rejected. Check GROQ_API_KEY.",
                    502,
                ) from exc
            if status == 404:
                raise ChatError(
                    f"The configured AI model '{self.settings.groq_model}' was not found. "
                    "Check GROQ_MODEL.",
                    502,
                ) from exc
            if status == 429:
                raise ChatError(
                    "The AI assistant is receiving too many requests right now. "
                    "Please try again in a moment.",
                    429,
                ) from exc
            if status is not None and int(status) >= 400:
                raise ChatError(
                    f"The AI assistant returned an error (HTTP {int(status)}). "
                    "Please try again.",
                    502,
                ) from exc
            name = type(exc).__name__
            if "Timeout" in name or "timeout" in str(exc).lower():
                raise ChatError(
                    "The AI assistant took too long to respond. Please try again.",
                    504,
                ) from exc
            raise ChatError(
                "The AI assistant is temporarily unavailable. Please try again.",
                502,
            ) from exc

        try:
            reply = completion.choices[0].message.content or ""
        except (AttributeError, IndexError, TypeError) as exc:
            raise ChatError("The AI assistant returned an empty response.", 502) from exc

        reply = reply.strip()
        if not reply:
            raise ChatError("The AI assistant returned an empty response.", 502)
        return reply
