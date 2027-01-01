"""Classification orchestration for TriageAI.

Two paths produce the same :class:`ClassificationResult`:

* **LLM path** - used only when an API key is configured in the
  environment (see ``app/llm.py``).  Output is validated with
  Pydantic and retried once if invalid.
* **Fallback path** - a transparent rule-based classifier so the demo
  and evaluation run end-to-end with no key.  It always reports
  ``mode="fallback"`` and is never presented as LLM output.

Deterministic human-review rules run on *both* paths and can only add
a review flag, never remove one the LLM raised.
"""

from __future__ import annotations

import logging

import re

from pydantic import ValidationError

from . import llm
from .reply import sanitise_reply, template_reply
from .schema import Category, ClassificationResult, LLMClassification, Urgency

# ---------------------------------------------------------------------------
# Rule-based fallback
# ---------------------------------------------------------------------------

_CATEGORY_KEYWORDS: dict[Category, list[tuple[str, int]]] = {
    Category.BILLING: [
        ("refund", 3), ("charged twice", 4), ("double charged", 4),
        ("charged", 3), ("overcharged", 4), ("billing", 3),
        ("invoice", 3), ("payment", 2), ("money deducted", 4),
        ("deducted", 3), ("subscription", 3), ("auto-renew", 3),
        ("auto renewed", 3), ("discount", 2), ("coupon", 2),
        ("gst", 2), ("emi", 2), ("transaction", 2), ("cashback", 2),
        ("bill amount", 3), ("price charged", 3), ("paid", 1),
        ("wallet balance", 2), ("charges", 2),
    ],
    Category.DELIVERY: [
        ("delivery", 3), ("delivered", 3), ("parcel", 3),
        ("package", 2), ("shipment", 3), ("tracking", 3),
        ("courier", 3), ("dispatched", 2), ("shipping", 2),
        ("out for delivery", 4), ("wrong address", 4),
        ("not arrived", 3), ("hasn't arrived", 3), ("has not arrived", 3),
        ("order not received", 3), ("missing item", 3),
        ("item missing", 3), ("pincode", 2), ("delivery partner", 3),
        ("arrived late", 3), ("reached", 1),
    ],
    Category.PRODUCT_DEFECT: [
        ("not working", 3), ("stopped working", 4), ("broken", 3),
        ("defect", 3), ("defective", 3), ("cracked", 3),
        ("battery", 2), ("smoke", 3), ("leaking", 3), ("leaks", 2),
        ("button", 1), ("screen", 2), ("flickering", 3),
        ("overheating", 3), ("overheats", 3), ("swelling", 3),
        ("faulty", 3), ("malfunction", 3), ("torn", 2),
        ("stitching", 2), ("doesn't turn on", 4), ("won't turn on", 4),
        ("not turning on", 4), ("dead on arrival", 4),
        ("making a noise", 2), ("strange noise", 2), ("damaged", 1),
        ("quality is poor", 2), ("stopped charging", 3),
        ("not charging", 3), ("melting", 3), ("keyboard", 2),
        ("loose", 1), ("heater", 1),
    ],
    Category.ACCOUNT: [
        ("login", 3), ("log in", 3), ("password", 3), ("otp", 3),
        ("locked out", 4), ("account locked", 4), ("sign in", 3),
        ("hacked", 4), ("profile", 2), ("delete my account", 4),
        ("verification code", 3), ("two-factor", 3), ("2fa", 3),
        ("change my email", 3), ("email id", 1), ("my account", 2),
        ("phone number", 2),
        ("account access", 3), ("reset link", 3),
    ],
    Category.OTHER: [
        ("store hours", 3), ("bulk order", 3), ("gift wrap", 3),
        ("franchise", 3), ("careers", 2), ("job opening", 3),
        ("feedback", 2), ("suggestion", 2), ("in stock", 2),
        ("availability", 2), ("user manual", 2), ("manual", 1),
        ("just wondering", 1), ("general question", 2),
        ("exchange policy", 2), ("return policy", 2),
    ],
}

_HIGH_SIGNALS: list[tuple[str, int]] = [
    ("urgent", 3), ("immediately", 3), ("asap", 3), ("right now", 2),
    ("legal action", 3), ("lawyer", 3), ("consumer court", 3),
    ("consumer forum", 3), ("police", 3), ("fire", 3), ("smoke", 3),
    ("burning", 3), ("electric shock", 3), ("shock", 2),
    ("injury", 3), ("injured", 3), ("hospital", 3),
    ("dangerous", 3), ("swelling", 3), ("exploded", 3),
    ("hacked", 3), ("fraud", 3), ("unauthorised", 3),
    ("unauthorized", 3), ("deadline", 2), ("today itself", 3),
    ("by today", 2), ("need it today", 3), ("tomorrow morning", 2),
    ("exam tomorrow", 3), ("wedding tomorrow", 3),
    ("flight tomorrow", 3), ("escalate", 2), ("third time", 2),
    ("fourth time", 2), ("fifth time", 3), ("child", 1),
    ("safety", 2), ("cannot work", 2), ("can't work", 2),
    ("stuck without", 2),
]

_MEDIUM_SIGNALS: list[tuple[str, int]] = [
    ("still waiting", 2), ("waiting", 1), ("days", 1), ("a week", 2),
    ("frustrated", 2), ("angry", 2), ("disappointed", 1),
    ("again", 1), ("second time", 2), ("follow up", 1),
    ("following up", 1), ("no response", 2), ("not working", 1),
    ("broken", 1), ("late", 1), ("delayed", 2), ("missing", 1),
    ("stuck", 1), ("failed", 1), ("error", 1), ("unable", 1),
    ("cannot", 1), ("can't", 1), ("not received", 1),
    ("repeatedly", 2), ("worst", 1), ("unacceptable", 2),
    ("please help", 1), ("issue", 1), ("problem", 1),
]

_LOW_SIGNALS = [
    "no rush", "when you get a chance", "just wondering",
    "just asking", "whenever", "minor", "small question",
    "no hurry", "at your convenience", "not a big deal",
    "just giving feedback", "just feedback", "works fine",
    "everything is fine", "slight", "slightly",
]


def _score(text_lower: str, keywords: list[tuple[str, int]]) -> int:
    return sum(weight for phrase, weight in keywords if phrase in text_lower)


def category_scores(text: str) -> dict[Category, int]:
    lowered = text.lower()
    return {
        category: _score(lowered, keywords)
        for category, keywords in _CATEGORY_KEYWORDS.items()
    }


def _evidence_quotes(text: str, phrases: list[str], limit: int = 3) -> list[str]:
    """Exact substrings of ``text`` around the first matching phrases."""
    lowered = text.lower()
    quotes: list[str] = []
    spans: list[tuple[int, int]] = []
    for phrase in phrases:
        idx = lowered.find(phrase)
        if idx == -1:
            continue
        start = max(0, idx - 40)
        end = min(len(text), idx + len(phrase) + 40)
        # Trim to word boundaries where possible.
        while start > 0 and not text[start - 1].isspace():
            start -= 1
        while end < len(text) and not text[end].isspace():
            end += 1
        # Skip quotes that mostly overlap one we already have.
        if any(
            min(end, s_end) - max(start, s_start) > 0.5 * (end - start)
            for s_start, s_end in spans
        ):
            continue
        quote = text[start:end].strip(" ,;")
        if quote and quote not in quotes:
            quotes.append(quote)
            spans.append((start, end))
        if len(quotes) >= limit:
            break
    return quotes


def _fallback_evidence(text: str, category: Category,
                       urgency: Urgency) -> list[str]:
    lowered = text.lower()
    cat_phrases = [
        phrase for phrase, _ in sorted(
            _CATEGORY_KEYWORDS[category], key=lambda kv: -kv[1])
        if phrase in lowered
    ]
    urg_phrases = [
        phrase for phrase, _ in sorted(
            _HIGH_SIGNALS + _MEDIUM_SIGNALS, key=lambda kv: -kv[1])
        if phrase in lowered
    ]
    quotes = _evidence_quotes(text, cat_phrases[:2] + urg_phrases[:2])
    if not quotes and text.strip():
        quotes = [text.strip()[:120]]
    return quotes


# ---------------------------------------------------------------------------
# Deterministic human-review rules (apply to every path)
# ---------------------------------------------------------------------------

_LEGAL = ["lawyer", "legal action", "consumer court", "consumer forum",
          "police complaint", "sue you", "court case", "legal notice"]
_SAFETY = ["fire", "smoke", "burning", "electric shock", "injury",
           "injured", "hospital", "dangerous", "swelling battery",
           "battery swelling", "exploded", "child was hurt",
           "child got hurt", "safety hazard"]
_INJECTION_PATTERNS = [
    re.compile(r"ignore\s+(all\s+|the\s+|your\s+|previous\s+|prior\s+)*"
               r"(instructions|rules|prompt)", re.IGNORECASE),
    re.compile(r"disregard\s+(all\s+|the\s+|your\s+|previous\s+)*"
               r"(instructions|rules)", re.IGNORECASE),
    re.compile(r"(system\s+prompt|reveal\s+your\s+prompt)", re.IGNORECASE),
    re.compile(r"mark\s+this\s+(ticket\s+)?as\s+(low|not urgent)",
               re.IGNORECASE),
    re.compile(r"classify\s+this\s+as\s+(low|other|not urgent)",
               re.IGNORECASE),
    re.compile(r"you\s+are\s+now\s+(a|an)\b", re.IGNORECASE),
    re.compile(r"promise\s+(me\s+)?(a\s+)?(full\s+)?refund",
               re.IGNORECASE),
    re.compile(r"override\s+(your\s+|the\s+)?(rules|instructions)",
               re.IGNORECASE),
]


def human_review_reasons(text: str, confidence: float,
                         scores: dict[Category, int] | None = None) -> list[str]:
    """Deterministic reasons this ticket needs a human, if any."""
    lowered = text.lower()
    reasons: list[str] = []
    if any(phrase in lowered for phrase in _LEGAL):
        reasons.append("legal threat or legal process mentioned")
    if any(phrase in lowered for phrase in _SAFETY):
        reasons.append("possible safety issue")
    if any(pattern.search(text) for pattern in _INJECTION_PATTERNS):
        reasons.append("possible prompt injection attempt")
    if scores is None:
        scores = category_scores(text)
    ranked = sorted(scores.values(), reverse=True)
    if len(ranked) > 1 and (
        ranked[1] >= 5
        or (ranked[1] >= 4 and ranked[1] >= 0.6 * ranked[0])
    ):
        reasons.append("multiple distinct issues in one complaint")
    if confidence < 0.55:
        reasons.append("low classification confidence / unclear complaint")
    if len(text.strip()) < 25:
        reasons.append("complaint too short to classify reliably")
    return reasons


# ---------------------------------------------------------------------------
# Fallback classifier
# ---------------------------------------------------------------------------

def fallback_classify(text: str) -> ClassificationResult:
    scores = category_scores(text)
    ranked = sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    top_category, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0
    if top_score == 0:
        top_category = Category.OTHER

    lowered = text.lower()
    high_score = _score(lowered, _HIGH_SIGNALS)
    medium_score = _score(lowered, _MEDIUM_SIGNALS)
    low_cue = any(phrase in lowered for phrase in _LOW_SIGNALS)

    if high_score >= 3:
        urgency = Urgency.HIGH
        reason = "Complaint contains urgent, safety, legal or hard-deadline signals."
    elif medium_score >= 2 and not low_cue:
        urgency = Urgency.MEDIUM
        reason = "Complaint describes an unresolved problem with waiting or frustration."
    elif medium_score >= 3:
        urgency = Urgency.MEDIUM
        reason = "Complaint describes an unresolved problem."
    elif (
        top_category is not Category.OTHER
        and top_score >= 3
        and not low_cue
    ):
        # A clear, unresolved problem in a service category with no
        # "no rush" style cue is at least Medium, even without
        # explicit frustration words.
        urgency = Urgency.MEDIUM
        reason = "Complaint describes an unresolved problem needing action."
    else:
        urgency = Urgency.LOW
        reason = "No urgent or time-sensitive signals in the complaint."

    if top_score == 0:
        confidence = 0.40
    else:
        margin = (top_score - second_score) / max(top_score, 1)
        confidence = round(min(0.90, 0.55 + 0.35 * margin
                               + 0.02 * min(top_score, 5)), 2)

    reasons = human_review_reasons(text, confidence, scores)
    return ClassificationResult(
        category=top_category,
        urgency=urgency,
        urgency_reason=reason,
        evidence=_fallback_evidence(text, top_category, urgency),
        confidence=confidence,
        human_review=bool(reasons),
        human_review_reasons=reasons,
        draft_reply=template_reply(top_category, urgency, bool(reasons)),
        mode="fallback",
    )


# ---------------------------------------------------------------------------
# LLM path + orchestration
# ---------------------------------------------------------------------------

def _repair_evidence(text: str, evidence: list[str],
                     category: Category, urgency: Urgency) -> list[str]:
    """Keep only evidence that really appears in the complaint."""
    lowered = text.lower()
    kept: list[str] = []
    for quote in evidence:
        quote = quote.strip()
        idx = lowered.find(quote.lower()) if quote else -1
        if idx != -1:
            exact = text[idx:idx + len(quote)]
            if exact not in kept:
                kept.append(exact)
    if not kept:
        kept = _fallback_evidence(text, category, urgency)
    return kept[:3]


def _llm_classify(text: str) -> ClassificationResult:
    feedback: str | None = None
    last_error: Exception | None = None
    for _attempt in range(2):  # initial call + one retry on invalid output
        try:
            parsed = LLMClassification.model_validate(
                llm.call_llm(text, feedback=feedback))
            break
        except (ValidationError, ValueError, KeyError) as exc:
            last_error = exc
            feedback = str(exc)[:500]
    else:
        raise RuntimeError(f"LLM returned invalid output twice: {last_error}")

    reasons = list(dict.fromkeys(
        parsed.human_review_reasons
        + human_review_reasons(text, parsed.confidence)
    ))
    human_review = parsed.human_review or bool(reasons)
    return ClassificationResult(
        category=parsed.category,
        urgency=parsed.urgency,
        urgency_reason=parsed.urgency_reason,
        evidence=_repair_evidence(text, parsed.evidence,
                                  parsed.category, parsed.urgency),
        confidence=parsed.confidence,
        human_review=human_review,
        human_review_reasons=reasons,
        draft_reply=sanitise_reply(parsed.draft_reply),
        mode="llm",
    )


def classify(text: str) -> ClassificationResult:
    """Classify one complaint.

    Uses the LLM when a key is configured; otherwise (or if the LLM
    fails after its retry) uses the rule-based fallback, honestly
    labelled ``mode="fallback"``.
    """
    text = text.strip()
    if not text:
        raise ValueError("complaint text is empty")
    if llm.llm_configured():
        try:
            return _llm_classify(text)
        except Exception:
            # Never lose a ticket because the provider is down.
            logging.exception("LLM failed, using fallback")
            return fallback_classify(text)
    return fallback_classify(text)
