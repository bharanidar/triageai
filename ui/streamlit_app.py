"""Streamlit review screen for TriageAI.

Run with:  streamlit run ui/streamlit_app.py

If ``TRIAGEAI_API_URL`` is set (e.g. http://localhost:8000) the UI
talks to the FastAPI backend; otherwise it imports the classifier
and database directly, so the demo works with a single command.
Either way, drafts are only ever approved/rejected by a human here -
nothing is sent to a customer automatically.
"""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

API_URL = os.getenv("TRIAGEAI_API_URL", "").rstrip("/")

SAMPLES = [
    "I was charged twice for the same order and my rent is due today. "
    "Please reverse the duplicate charge immediately.",
    "The parcel shows delivered but nothing arrived. Tracking has not "
    "moved in 5 days and nobody is replying.",
    "Smoke came out of the air fryer on first use and there was a "
    "burning smell. My child was in the kitchen.",
    "Just wondering what your store hours are on Sundays. No rush.",
]


# ---------------------------------------------------------------------------
# Data access: API if configured, direct import otherwise
# ---------------------------------------------------------------------------

def _api(method: str, path: str, **kwargs):
    import httpx

    response = httpx.request(method, f"{API_URL}{path}", timeout=30.0, **kwargs)
    response.raise_for_status()
    return response.json()


def create_ticket(text: str, customer_name: str) -> dict:
    if API_URL:
        return _api("POST", "/tickets",
                    json={"text": text, "customer_name": customer_name or None})
    from app import db
    from app.classify import classify

    return db.create_ticket(text, customer_name or None, classify(text))


def list_tickets() -> list[dict]:
    if API_URL:
        return _api("GET", "/tickets", params={"limit": 100})
    from app import db

    return db.list_tickets(limit=100)


def approve_ticket(ticket_id: int, edited_reply: str) -> dict:
    if API_URL:
        return _api("POST", f"/tickets/{ticket_id}/approve",
                    json={"edited_reply": edited_reply})
    from app import db
    from app.reply import check_reply

    violations = check_reply(edited_reply)
    if violations:
        raise ValueError(
            "Reply breaks guardrails (" + ", ".join(violations)
            + "): no refund/compensation or date promises allowed.")
    updated = db.update_status(ticket_id, "approved", edited_reply)
    assert updated is not None
    return updated


def reject_ticket(ticket_id: int) -> dict:
    if API_URL:
        return _api("POST", f"/tickets/{ticket_id}/reject")
    from app import db

    updated = db.update_status(ticket_id, "rejected", None)
    assert updated is not None
    return updated


def current_mode() -> str:
    if API_URL:
        try:
            return _api("GET", "/health").get("mode", "unknown")
        except Exception:
            return "api unreachable"
    from app import llm

    return "llm" if llm.llm_configured() else "fallback"


# ---------------------------------------------------------------------------
# UI
# ---------------------------------------------------------------------------

def render_ticket(ticket: dict, editable: bool) -> None:
    urgency_icon = {"High": "🔴", "Medium": "🟠", "Low": "🟢"}[ticket["urgency"]]
    st.markdown(
        f"**#{ticket['id']} · {ticket['category']} · "
        f"{urgency_icon} {ticket['urgency']}** · "
        f"confidence {ticket['confidence']:.0%} · mode `{ticket['mode']}` · "
        f"status `{ticket['status']}`"
    )
    st.write(ticket["text"])
    st.caption(f"Urgency reason: {ticket['urgency_reason']}")
    if ticket["evidence"]:
        st.caption("Evidence: " + " | ".join(
            f"“{quote}”" for quote in ticket["evidence"]))
    if ticket["human_review"]:
        st.warning(
            "Human review required: "
            + "; ".join(ticket["human_review_reasons"]))
    if editable and ticket["status"] == "pending_approval":
        edited = st.text_area(
            "Draft reply (edit before approving)",
            value=ticket["draft_reply"],
            key=f"reply-{ticket['id']}",
            height=110,
        )
        col1, col2 = st.columns(2)
        if col1.button("Approve reply", key=f"approve-{ticket['id']}"):
            try:
                approve_ticket(ticket["id"], edited)
                st.success("Approved. (Demo only - nothing was sent.)")
                st.rerun()
            except Exception as exc:
                st.error(str(exc))
        if col2.button("Reject draft", key=f"reject-{ticket['id']}"):
            reject_ticket(ticket["id"])
            st.info("Draft rejected.")
            st.rerun()
    elif ticket.get("final_reply"):
        st.text_area("Final reply", value=ticket["final_reply"],
                     disabled=True, key=f"final-{ticket['id']}")
    st.divider()


def main() -> None:
    st.set_page_config(page_title="TriageAI", page_icon="🎫", layout="wide")
    st.title("🎫 TriageAI - support ticket triage")
    mode = current_mode()
    if mode == "fallback":
        st.info(
            "Running in **fallback mode** (rule-based, no LLM key "
            "configured). Add an API key to `.env` for LLM "
            "classification - see the README.")
    else:
        st.info(f"Classifier mode: **{mode}**"
                + (f" via API at {API_URL}" if API_URL else ""))

    tab_new, tab_queue, tab_score = st.tabs(
        ["New ticket", "Review queue", "Scorecard"])

    with tab_new:
        sample = st.selectbox("Try a sample complaint", [""] + SAMPLES)
        text = st.text_area("Customer complaint", value=sample, height=120)
        name = st.text_input("Customer name (optional)")
        if st.button("Classify & draft reply", type="primary"):
            if len(text.strip()) < 3:
                st.error("Please enter a complaint first.")
            else:
                try:
                    ticket = create_ticket(text.strip(), name.strip())
                    st.success("Ticket created and stored as pending approval.")
                    render_ticket(ticket, editable=True)
                except Exception as exc:
                    st.error(f"Could not create ticket: {exc}")

    with tab_queue:
        try:
            tickets = list_tickets()
        except Exception as exc:
            tickets = []
            st.error(f"Could not load tickets: {exc}")
        pending = [t for t in tickets if t["status"] == "pending_approval"]
        done = [t for t in tickets if t["status"] != "pending_approval"]
        st.subheader(f"Pending approval ({len(pending)})")
        for ticket in pending:
            render_ticket(ticket, editable=True)
        if done:
            st.subheader(f"Decided ({len(done)})")
            for ticket in done:
                render_ticket(ticket, editable=False)

    with tab_score:
        scorecard_path = PROJECT_ROOT / "eval" / "SCORECARD.md"
        json_path = PROJECT_ROOT / "eval" / "scorecard.json"
        if scorecard_path.exists():
            st.markdown(scorecard_path.read_text(encoding="utf-8"))
            if json_path.exists():
                with st.expander("Raw scorecard JSON"):
                    st.json(json.loads(json_path.read_text(encoding="utf-8")))
        else:
            st.write("No scorecard yet. Run `python -m eval.run_eval`.")


if __name__ == "__main__":
    main()
