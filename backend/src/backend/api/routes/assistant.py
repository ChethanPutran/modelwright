"""Assistant (d21 "Assistant"): conversations bound to a pipeline draft or a model graph, Claude's replies with their
draft proposals, and the user's decisions on them. HTTP only; the logic is in the plugin
``plugins/modelwright-assistant``, and without it every route answers 501 naming it.

Every route acts in the caller's project (another project's conversation is a 404). The auth middleware maps them to
the ``write`` action (they store messages); starting a conversation and deciding a proposal are audited. The assistant
reads the project through read-only tools and never applies, runs or deploys anything: the builder applies accepted
steps itself.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator

from fastapi import APIRouter, Depends, HTTPException, Request
from fastapi.responses import StreamingResponse

from backend.api.schemas.assistant import (
    ASSISTANT_CONVERSATION_EXAMPLE,
    AssistantConversation,
    AssistantConversationInput,
    AssistantMessage,
    AssistantMessageInput,
    AssistantProposal,
    AssistantProposalPatch,
)
from backend.core.features.assistant import (
    AssistantNotConfiguredError,
    AssistantService,
    AssistantUnavailableError,
    ConversationNotFoundError,
    ProposalNotFoundError,
)
from backend.core.tenancy.audit.events import annotate
from backend.core.tenancy.identity.auth import current_principal, current_project
from backend.dependencies.assistant import get_assistant_service

router = APIRouter(prefix="/assistant", tags=["assistant"])

ERRORS = (ConversationNotFoundError, ProposalNotFoundError, AssistantNotConfiguredError, AssistantUnavailableError)


def _error(exc: Exception) -> HTTPException:
    if isinstance(exc, ConversationNotFoundError | ProposalNotFoundError):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, AssistantNotConfiguredError):
        return HTTPException(status_code=503, detail=str(exc))
    return HTTPException(status_code=502, detail=str(exc))


@router.post("/conversations", response_model=AssistantConversation, status_code=201)
async def start_conversation(
    body: AssistantConversationInput,
    request: Request,
    service: AssistantService = Depends(get_assistant_service),
) -> AssistantConversation:
    """Start a conversation bound to a pipeline draft or a model graph."""
    created = await service.start(
        current_project(request), body.context.model_dump(), current_principal(request).subject or None
    )
    annotate(request, resource_id=created["id"], resource_label=created["title"])
    return AssistantConversation.model_validate(created)


@router.get(
    "/conversations/{conversation_id}",
    response_model=AssistantConversation,
    responses={200: {"content": {"application/json": {"example": ASSISTANT_CONVERSATION_EXAMPLE}}}},
)
async def get_conversation(
    conversation_id: str, request: Request, service: AssistantService = Depends(get_assistant_service)
) -> AssistantConversation:
    """A conversation with its messages and proposals."""
    try:
        return AssistantConversation.model_validate(await service.get(current_project(request), conversation_id))
    except ERRORS as exc:
        raise _error(exc) from exc


@router.post("/conversations/{conversation_id}/messages", response_model=AssistantMessage, status_code=201)
async def send_message(
    conversation_id: str,
    body: AssistantMessageInput,
    request: Request,
    service: AssistantService = Depends(get_assistant_service),
) -> AssistantMessage:
    """Send a user message with the current canvas state; returns the assistant's reply (503 when no Claude API key
    is set, 502 when the Claude API cannot answer)."""
    try:
        reply = await service.send(
            current_project(request), conversation_id, body.text, body.context.model_dump(), body.focus_step
        )
    except ERRORS as exc:
        raise _error(exc) from exc
    return AssistantMessage.model_validate(reply)


def _sse(event: str, data: dict[str, object]) -> str:
    """One server-sent event (``json.dumps`` keeps the data on one line)."""
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


@router.post("/conversations/{conversation_id}/messages/stream")
async def stream_message(
    conversation_id: str,
    body: AssistantMessageInput,
    request: Request,
    service: AssistantService = Depends(get_assistant_service),
) -> StreamingResponse:
    """``send_message`` as server-sent events: ``text`` (a piece of the reply), ``tool`` (a tool started), then one
    ``message`` (the stored AssistantMessage) or ``error`` ({status, detail}). 503 and 404 are answered as usual,
    before the stream opens; the message is stored only when the reply completes."""
    try:
        events = await service.stream(
            current_project(request), conversation_id, body.text, body.context.model_dump(), body.focus_step
        )
    except ERRORS as exc:
        raise _error(exc) from exc

    async def frames() -> AsyncIterator[str]:
        async for kind, payload in events:
            if kind == "message":
                payload = AssistantMessage.model_validate(payload).model_dump(mode="json")
            yield _sse(kind, payload)

    return StreamingResponse(
        frames(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"}
    )


@router.patch("/conversations/{conversation_id}/proposals/{proposal_id}", response_model=AssistantProposal)
async def decide_proposal(
    conversation_id: str,
    proposal_id: str,
    body: AssistantProposalPatch,
    request: Request,
    service: AssistantService = Depends(get_assistant_service),
) -> AssistantProposal:
    """Record that a proposal (or some of its steps) was applied or discarded."""
    try:
        saved = await service.decide(
            current_project(request), conversation_id, proposal_id, body.status, body.applied_step_ids
        )
    except ERRORS as exc:
        raise _error(exc) from exc
    annotate(request, resource_label=saved["title"], summary=body.status.replace("_", " "))
    return AssistantProposal.model_validate(saved)
