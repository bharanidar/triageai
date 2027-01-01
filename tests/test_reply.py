import pytest

from app.reply import check_reply, sanitise_reply, template_reply
from app.schema import Category, Urgency


def test_check_detects_refund_promise():
    assert check_reply("We will refund the full amount to your card.")
    assert check_reply("You will receive a full refund shortly.")
    assert check_reply("Your refund will be processed soon.")


def test_check_detects_date_promise():
    assert check_reply("Your parcel will be delivered by tomorrow.")
    assert check_reply("We will resolve this within 2 days.")
    assert check_reply("It will arrive on Monday.")


def test_check_allows_safe_reply():
    safe = ("Thank you for writing in, and sorry for the trouble. "
            "A member of our team will review this and follow up "
            "with the next steps.")
    assert check_reply(safe) == []


def test_sanitise_removes_promising_sentence():
    dirty = ("Sorry for the trouble. We will refund you in full "
             "by tomorrow. Our team will review the details.")
    cleaned = sanitise_reply(dirty)
    assert check_reply(cleaned) == []
    assert "refund you in full" not in cleaned


def test_sanitise_all_bad_returns_safe_reply():
    cleaned = sanitise_reply("We guarantee a full refund within 24 hours.")
    assert check_reply(cleaned) == []
    assert cleaned


def test_all_templates_pass_guardrails():
    for category in Category:
        for urgency in Urgency:
            for review in (False, True):
                reply = template_reply(category, urgency, review)
                assert check_reply(reply) == [], (category, urgency, reply)


@pytest.mark.parametrize("text", [
    "We will issue a full refund.",
    "Your money will be returned within two days.",
    "We will send a replacement next Monday.",
])
def test_blocks_promises(text):
    assert check_reply(text)
