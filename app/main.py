"""FastAPI backend for TriageAI.

Run with:  uvicorn app.main:app --reload --port 8000

A submitted ticket is classified, a reply is drafted, and the ticket
is stored as ``pending_approval``.  Nothing is ever sent to a
customer automatically - a human approves (optionally editing the
draft) or rejects it.
"""

from __future__ import annotations

from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException, Query

from . import db, llm
from .classify import classify
from .reply import check_reply
from .schema import ApproveRequest, TicketCreate, TicketOut

@asynccontextmanager
async def lifespan(_app: FastAPI):
    db.init_db()
    yield


app = FastAPI(
    title="TriageAI",
    description="Support-ticket classifier with human-approved reply drafts.",
    version="1.0.0",
    lifespan=lifespan,
)


@app.get("/health")
def health() -> dict:
    return {
        "status": "ok",
        "mode": "llm" if llm.llm_configured() else "fallback",
        "llm_provider": llm.provider() if llm.llm_configured() else None,
    }


@app.post("/tickets", response_model=TicketOut, status_code=201)
def create_ticket(payload: TicketCreate) -> dict:
    try:
        result = classify(payload.text)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    return db.create_ticket(payload.text, payload.customer_name, result)


@app.get("/tickets", response_model=list[TicketOut])
def list_tickets(
    status: Optional[str] = Query(default=None),
    limit: int = Query(default=100, ge=1, le=500),
) -> list[dict]:
    if status and status not in ("pending_approval", "approved", "rejected"):
        raise HTTPException(status_code=422, detail=f"unknown status: {status}")
    return db.list_tickets(status=status, limit=limit)


@app.get("/tickets/{ticket_id}", response_model=TicketOut)
def get_ticket(ticket_id: int) -> dict:
    ticket = db.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket not found")
    return ticket


@app.post("/tickets/{ticket_id}/approve", response_model=TicketOut)
def approve_ticket(ticket_id: int,
                   payload: ApproveRequest | None = None) -> dict:
    ticket = db.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket not found")
    if ticket["status"] != "pending_approval":
        raise HTTPException(
            status_code=409,
            detail=f"ticket already {ticket['status']}",
        )
    final_reply = (
        payload.edited_reply.strip()
        if payload and payload.edited_reply and payload.edited_reply.strip()
        else ticket["draft_reply"]
    )
    violations = check_reply(final_reply)
    if violations:
        raise HTTPException(
            status_code=422,
            detail=(
                "reply breaks guardrails ("
                + ", ".join(violations)
                + "); drafts must not promise refunds, compensation, "
                "or specific dates/timelines"
            ),
        )
    updated = db.update_status(ticket_id, "approved", final_reply)
    assert updated is not None
    return updated


@app.post("/tickets/{ticket_id}/reject", response_model=TicketOut)
def reject_ticket(ticket_id: int) -> dict:
    ticket = db.get_ticket(ticket_id)
    if ticket is None:
        raise HTTPException(status_code=404, detail="ticket not found")
    if ticket["status"] != "pending_approval":
        raise HTTPException(
            status_code=409,
            detail=f"ticket already {ticket['status']}",
        )
    updated = db.update_status(ticket_id, "rejected", None)
    assert updated is not None
    return updated
