import csv
from pathlib import Path

from app import classify as classify_module
from app.classify import classify

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
CATEGORIES = {"Billing", "Delivery", "Product defect", "Account", "Other"}
URGENCIES = {"Low", "Medium", "High"}


def _load(name):
    with (DATA_DIR / name).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def test_dataset_shape_and_no_overlap():
    train, test = _load("train.csv"), _load("test.csv")
    assert len(train) == 100
    assert len(test) == 50
    assert {r["category"] for r in train + test} == CATEGORIES
    assert {r["urgency"] for r in train + test} <= URGENCIES
    train_texts = {r["text"] for r in train}
    test_texts = {r["text"] for r in test}
    assert not (train_texts & test_texts)
    assert len(train_texts | test_texts) == 150


def test_llm_path_retries_once_on_invalid_output(monkeypatch):
    calls = {"n": 0}

    def fake_call_llm(text, feedback=None):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"category": "Shipping", "urgency": "High"}  # invalid
        return {
            "category": "Billing",
            "urgency": "High",
            "urgency_reason": "duplicate charge with a deadline",
            "evidence": ["charged twice", "not in the complaint"],
            "confidence": 0.92,
            "human_review": False,
            "human_review_reasons": [],
            "draft_reply": "We will refund you by tomorrow. "
                           "Sorry for the trouble, our team will review it.",
        }

    monkeypatch.setattr(classify_module.llm, "llm_configured", lambda: True)
    monkeypatch.setattr(classify_module.llm, "call_llm", fake_call_llm)

    result = classify("I was charged twice and need help today itself.")
    assert calls["n"] == 2
    assert result.mode == "llm"
    assert result.category.value == "Billing"
    # Evidence repaired to real substrings only.
    assert result.evidence == ["charged twice"]
    # Guardrail stripped the refund/date promise from the LLM draft.
    assert "refund you" not in result.draft_reply


def test_llm_failure_falls_back_honestly(monkeypatch):
    def broken_call_llm(text, feedback=None):
        raise RuntimeError("provider down")

    monkeypatch.setattr(classify_module.llm, "llm_configured", lambda: True)
    monkeypatch.setattr(classify_module.llm, "call_llm", broken_call_llm)

    result = classify("My parcel delivery is delayed by 5 days, still waiting.")
    assert result.mode == "fallback"
    assert result.category.value == "Delivery"
