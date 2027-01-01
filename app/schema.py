"""Pydantic schemas for TriageAI.

The classification result is the contract between the LLM path, the
rule-based fallback, the API, the UI and the evaluation scripts.  Every
path must produce a valid ``ClassificationResult``.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class Category(str, Enum):
    BILLING = "Billing"
    DELIVERY = "Delivery"
    PRODUCT_DEFECT = "Product defect"
    ACCOUNT = "Account"
    OTHER = "Other"


class Urgency(str, Enum):
    LOW = "Low"
    MEDIUM = "Medium"
    HIGH = "High"


class ClassificationResult(BaseModel):
    """One triaged complaint."""

    category: Category
    urgency: Urgency
    urgency_reason: str = Field(min_length=1)
    # Short quotes copied from the complaint that justify the labels.
    evidence: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    human_review: bool = False
    human_review_reasons: list[str] = Field(default_factory=list)
    draft_reply: str = Field(min_length=1)
    # "llm" only when a real LLM API produced the classification.
    # The rule-based path must always report "fallback".
    mode: Literal["llm", "fallback"]


class LLMClassification(BaseModel):
    """The JSON shape we ask the LLM to return (before our own checks)."""

    category: Category
    urgency: Urgency
    urgency_reason: str = Field(min_length=1)
    evidence: list[str] = Field(default_factory=list)
    confidence: float = Field(ge=0.0, le=1.0)
    human_review: bool = False
    human_review_reasons: list[str] = Field(default_factory=list)
    draft_reply: str = Field(min_length=1)


class TicketCreate(BaseModel):
    text: str = Field(min_length=3, max_length=5000)
    customer_name: Optional[str] = Field(default=None, max_length=200)

    @field_validator("text")
    @classmethod
    def _strip_text(cls, value: str) -> str:
        value = value.strip()
        if len(value) < 3:
            raise ValueError("ticket text is too short")
        return value


class ApproveRequest(BaseModel):
    # A human may edit the draft before approving it.
    edited_reply: Optional[str] = Field(default=None, max_length=5000)


class TicketOut(BaseModel):
    id: int
    text: str
    customer_name: Optional[str] = None
    category: Category
    urgency: Urgency
    urgency_reason: str
    evidence: list[str]
    confidence: float
    human_review: bool
    human_review_reasons: list[str]
    draft_reply: str
    final_reply: Optional[str] = None
    mode: Literal["llm", "fallback"]
    status: Literal["pending_approval", "approved", "rejected"]
    created_at: str
    updated_at: str
