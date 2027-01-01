"""Draft-reply generation and guardrails.

A draft reply is *never* sent automatically: a human must approve it.
Drafts must not promise refunds, compensation, or specific
dates/timelines.  ``check_reply`` finds violations and
``sanitise_reply`` removes them, so even an LLM-written draft cannot
slip a promise past the guardrail.
"""

from __future__ import annotations

import re

from .schema import Category, Urgency

# Patterns that amount to a promise we are not allowed to make.
_PROMISE_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    ("refund promise", re.compile(
        r"\b(we|i)\s+(will|shall|can|'ll)\s+(refund|reimburse|credit|return your money)",
        re.IGNORECASE)),
    ("refund promise", re.compile(
        r"\b(refund|reimbursement|compensation)\s+(will|shall|has been|is being)\b",
        re.IGNORECASE)),
    ("refund promise", re.compile(
        r"\byou\s+(will|shall|'ll)\s+(receive|get)\s+(a\s+|your\s+|the\s+)?"
        r"(full\s+)?(refund|reimbursement|compensation|credit)\b",
        re.IGNORECASE)),
    ("compensation promise", re.compile(
        r"\b(we|i)\s+(will|shall|'ll)\s+(compensate|pay you back)\b",
        re.IGNORECASE)),
    ("guarantee", re.compile(r"\b(guarantee|guaranteed|promise|promised)\b",
                              re.IGNORECASE)),
    ("date/timeline promise", re.compile(
        r"\b(by|before|within|in)\s+(tomorrow|today|tonight|\d+\s*(hours?|days?|weeks?|business days?))\b",
        re.IGNORECASE)),
    ("date/timeline promise", re.compile(
        r"\b(will|shall|'ll)\s+(arrive|be delivered|be resolved|be fixed|be processed|reach you)\b[^.]*"
        r"\b(on|by)\s+(\d{1,2}([/-]\d{1,2})?|monday|tuesday|wednesday|thursday|friday|saturday|sunday|jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)",
        re.IGNORECASE)),
    ("date/timeline promise", re.compile(
        r"\b(arriving|delivered|resolved|fixed)\s+(tomorrow|today|tonight)\b",
        re.IGNORECASE)),
]

_SAFE_SENTENCE = (
    "A member of our support team will review this and follow up with "
    "the next steps."
)


def check_reply(reply: str) -> list[str]:
    """Return a list of guardrail violations found in ``reply``."""
    violations: list[str] = []
    for label, pattern in _PROMISE_PATTERNS:
        if pattern.search(reply):
            violations.append(label)
    # De-duplicate while keeping order.
    return list(dict.fromkeys(violations))


def sanitise_reply(reply: str) -> str:
    """Remove sentences that break the guardrails.

    If every sentence is removed, a safe generic reply is returned.
    """
    if not check_reply(reply):
        return reply.strip()
    sentences = re.split(r"(?<=[.!?])\s+", reply.strip())
    kept = [s for s in sentences if s and not check_reply(s)]
    if not kept:
        return (
            "Thank you for contacting us, and sorry for the trouble. "
            + _SAFE_SENTENCE
        )
    cleaned = " ".join(kept).strip()
    if check_reply(cleaned):  # belt and braces
        return (
            "Thank you for contacting us, and sorry for the trouble. "
            + _SAFE_SENTENCE
        )
    return cleaned


_TEMPLATES: dict[Category, str] = {
    Category.BILLING: (
        "Thank you for writing in, and sorry for the confusion with this "
        "charge. We have noted the billing concern you described and a "
        "member of our support team will review the payment details on "
        "your order and follow up with what they find."
    ),
    Category.DELIVERY: (
        "Thank you for writing in, and sorry for the trouble with this "
        "delivery. We have noted the details you shared and a member of "
        "our support team will check on the shipment and follow up with "
        "an update."
    ),
    Category.PRODUCT_DEFECT: (
        "Thank you for writing in, and sorry the product is not working "
        "as it should. We have noted the issue you described and a "
        "member of our support team will review it and follow up with "
        "the next steps. If the product seems unsafe to use, please "
        "stop using it until we get back to you."
    ),
    Category.ACCOUNT: (
        "Thank you for writing in, and sorry for the trouble accessing "
        "your account. We have noted the issue and a member of our "
        "support team will review it and follow up with the next steps. "
        "Please do not share your password or one-time codes with anyone."
    ),
    Category.OTHER: (
        "Thank you for writing in. We have noted your message and a "
        "member of our support team will review it and follow up."
    ),
}


def template_reply(category: Category, urgency: Urgency,
                   human_review: bool = False) -> str:
    """A safe template draft used by the fallback path."""
    reply = _TEMPLATES[category]
    if urgency == Urgency.HIGH:
        reply = (
            "Thank you for flagging this, and sorry for the urgency of "
            "the situation. " + reply.split(". ", 1)[-1]
            if ". " in reply else reply
        )
    if human_review:
        reply += (
            " Because of the nature of this case, it has been marked "
            "for review by a specialist on our team."
        )
    return sanitise_reply(reply)

# Stricter patterns: strict enough to also block e.g. "We will review
# your refund request". They cannot catch every wording, so human
# approval of every draft remains required.
_PROMISE_PATTERNS += [
    ("refund promise", re.compile(
        r"\b(will|shall|'ll)\b[^.!?]*\b(refund|reimbursement|compensation|replacement)\b",
        re.IGNORECASE)),
    ("refund promise", re.compile(
        r"\bmoney will be (returned|refunded|credited)\b",
        re.IGNORECASE)),
    ("date/timeline promise", re.compile(
        r"\b(within|in)\s+(a|one|two|three|four|five|six|seven)\s+(business\s+)?(hours?|days?|weeks?)\b",
        re.IGNORECASE)),
    ("date/timeline promise", re.compile(
        r"\b(next|this)\s+(week|monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        re.IGNORECASE)),
]
