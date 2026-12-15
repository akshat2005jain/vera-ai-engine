"""FastAPI HTTP server implementing the magicpin Vera AI Challenge contract."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse

from vera.composer import MessageComposer
from vera.config import Settings, get_settings
from vera.decision import select_candidates
from vera.enricher import build_fact_sheet
from vera.llm import LLMClient
from vera.models import (
    VALID_SCOPES,
    CandidateTrigger,
    ContextPushRequest,
    ReplyRequest,
    ReplyResponse,
    TickAction,
    TickRequest,
    TickResponse,
)
from vera.reply_engine import ReplyEngine
from vera.store import StateStore

logger = logging.getLogger("vera.app")


def _extract_context_validation_error(exc: RequestValidationError) -> tuple[str, str]:
    """Map Pydantic validation errors on /v1/context to contract error reason codes."""
    errors = exc.errors()
    for err in errors:
        loc = err.get("loc") or ()
        if "scope" in loc:
            return ("invalid_scope", f"scope must be one of {sorted(VALID_SCOPES)}")
        if "version" in loc:
            return ("invalid_version", str(err.get("msg") or "version must be an integer >= 1"))
    details = "; ".join(f"{'.'.join(str(x) for x in e.get('loc', ()))}: {e.get('msg', '')}" for e in errors)
    return ("malformed_payload", details or "Malformed context request")


def create_app(
    settings: Settings | None = None,
    store: StateStore | None = None,
    llm_client: LLMClient | None = None,
) -> FastAPI:
    """Create and wire a complete Vera AI Engine FastAPI application."""
    cfg = settings or get_settings()
    state_store = store or StateStore()
    client = llm_client or LLMClient(cfg)
    composer = MessageComposer(client, cfg)
    reply_engine = ReplyEngine(client, cfg)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        try:
            await client.close()
        except Exception:  # pragma: no cover - defensive shutdown
            logger.exception("Error closing LLMClient during shutdown")

    application = FastAPI(
        title="Vera AI Engine",
        version=cfg.version,
        lifespan=lifespan,
    )

    application.state.settings = cfg
    application.state.store = state_store
    application.state.llm_client = client
    application.state.composer = composer
    application.state.reply_engine = reply_engine

    @application.exception_handler(RequestValidationError)
    async def validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
        if request.url.path == "/v1/context":
            reason, details = _extract_context_validation_error(exc)
            return JSONResponse(
                status_code=400,
                content={"accepted": False, "reason": reason, "details": details},
            )
        return JSONResponse(
            status_code=400,
            content={
                "error": "bad_request",
                "details": exc.errors(),
            },
        )

    # -------------------------------------------------------------------------
    # GET /v1/healthz — Lock-free liveness & loaded context counts
    # -------------------------------------------------------------------------
    @application.get("/v1/healthz")
    async def healthz() -> dict[str, Any]:
        return {
            "status": "ok",
            "uptime_seconds": state_store.uptime_seconds(),
            "contexts_loaded": state_store.get_counts(),
        }

    # -------------------------------------------------------------------------
    # GET /v1/metadata — Bot identity
    # -------------------------------------------------------------------------
    @application.get("/v1/metadata")
    async def metadata() -> dict[str, Any]:
        active_model = (
            client.model_name
            if client.is_configured
            else (cfg.llm_model or "deterministic-hybrid-v1")
        )
        return {
            "team_name": cfg.team_name,
            "team_members": cfg.team_members,
            "model": active_model,
            "approach": cfg.approach,
            "contact_email": cfg.contact_email,
            "version": cfg.version,
            "submitted_at": cfg.submitted_at,
        }

    # -------------------------------------------------------------------------
    # POST /v1/context — Atomic versioned context upsert (500 KB cap, 400/409)
    # -------------------------------------------------------------------------
    @application.post("/v1/context")
    async def push_context(request: Request) -> JSONResponse:
        content_length_hdr = request.headers.get("content-length")
        if content_length_hdr:
            try:
                if int(content_length_hdr) > cfg.max_context_bytes:
                    return JSONResponse(
                        status_code=413,
                        content={
                            "accepted": False,
                            "reason": "payload_too_large",
                            "details": f"Payload exceeds max limit of {cfg.max_context_bytes} bytes",
                        },
                    )
            except ValueError:
                pass

        raw_body = await request.body()
        if len(raw_body) > cfg.max_context_bytes:
            return JSONResponse(
                status_code=413,
                content={
                    "accepted": False,
                    "reason": "payload_too_large",
                    "details": f"Payload size {len(raw_body)} exceeds max limit of {cfg.max_context_bytes} bytes",
                },
            )

        try:
            data = json.loads(raw_body.decode("utf-8"))
        except Exception:
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "malformed_payload",
                    "details": "Request body is not valid UTF-8 JSON",
                },
            )

        if not isinstance(data, dict):
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "malformed_payload",
                    "details": "Request body must be a JSON object",
                },
            )

        scope = data.get("scope")
        if not isinstance(scope, str) or scope not in VALID_SCOPES:
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "invalid_scope",
                    "details": f"scope must be one of {sorted(VALID_SCOPES)}, got {scope!r}",
                },
            )

        context_id = data.get("context_id")
        if not isinstance(context_id, str) or not context_id.strip():
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "malformed_payload",
                    "details": "context_id must be a non-empty string",
                },
            )

        version = data.get("version")
        if isinstance(version, bool) or not isinstance(version, int) or version < 1:
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "invalid_version",
                    "details": "version must be a positive integer >= 1",
                },
            )

        payload = data.get("payload")
        if not isinstance(payload, dict):
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "malformed_payload",
                    "details": "payload must be a JSON object",
                },
            )

        delivered_at = data.get("delivered_at")
        if delivered_at is not None and not isinstance(delivered_at, str):
            return JSONResponse(
                status_code=400,
                content={
                    "accepted": False,
                    "reason": "malformed_payload",
                    "details": "delivered_at must be an ISO-8601 string or null",
                },
            )

        req = ContextPushRequest(
            scope=scope,  # type: ignore[arg-type]
            context_id=context_id.strip(),
            version=version,
            payload=payload,
            delivered_at=delivered_at,
        )

        accepted, rec = state_store.upsert_context(
            scope=req.scope,
            context_id=req.context_id,
            version=req.version,
            payload=req.payload,
            delivered_at=req.delivered_at,
        )
        if not accepted:
            return JSONResponse(
                status_code=409,
                content={
                    "accepted": False,
                    "reason": "stale_version",
                    "current_version": rec.version,
                },
            )

        return JSONResponse(
            status_code=200,
            content={
                "accepted": True,
                "ack_id": f"ack_{req.context_id}_v{req.version}",
                "stored_at": rec.stored_at,
            },
        )

    # -------------------------------------------------------------------------
    # POST /v1/tick — Concurrent proactive decision & composition under budget
    # -------------------------------------------------------------------------
    @application.post("/v1/tick", response_model=TickResponse)
    async def tick(body: TickRequest) -> TickResponse:
        state_store.mark_tick(body.now)
        candidates = select_candidates(
            store=state_store,
            available_triggers=body.available_triggers,
            now_iso=body.now,
            max_actions=cfg.max_actions_per_tick,
        )
        if not candidates:
            return TickResponse(actions=[])

        deadline = time.monotonic() + cfg.tick_deadline_seconds
        conv_pairs: list[tuple[CandidateTrigger, str]] = [
            (
                cand,
                state_store.next_conversation_id(
                    merchant_id=cand.merchant_id,
                    trigger_id=cand.trigger_id,
                    customer_id=cand.customer_id,
                ),
            )
            for cand in candidates
        ]

        async def _compose_safe(
            cand: CandidateTrigger, conv_id: str
        ) -> tuple[CandidateTrigger, TickAction, str, dict[str, Any]]:
            fact_sheet = build_fact_sheet(cand, body.now)
            remaining = deadline - time.monotonic()
            try:
                if remaining > 0.4:
                    action = await asyncio.wait_for(
                        composer.compose_action(cand, conv_id, body.now, deadline),
                        timeout=max(0.4, remaining),
                    )
                else:
                    action = composer.compose_deterministic(fact_sheet, cand, conv_id)
            except Exception:
                logger.exception("Falling back to deterministic composer for trigger=%s", cand.trigger_id)
                action = composer.compose_deterministic(fact_sheet, cand, conv_id)
            meta = {
                "archetype": fact_sheet.archetype,
                "trigger_summary": fact_sheet.trigger_summary,
                "required_citation": fact_sheet.required_citation,
                "matched_digest": fact_sheet.matched_digest,
                "matched_patient_content": fact_sheet.matched_patient_content,
                "concrete_slots": list(fact_sheet.concrete_slots),
                "active_offers": list(fact_sheet.active_offers),
                "salutation": fact_sheet.salutation,
                "recipient_salutation": fact_sheet.recipient_salutation,
                "strategic_flags": list(fact_sheet.strategic_flags),
            }
            return (cand, action, fact_sheet.target_language, meta)

        results = await asyncio.gather(
            *(_compose_safe(cand, conv_id) for cand, conv_id in conv_pairs),
            return_exceptions=True,
        )

        actions: list[TickAction] = []
        for idx, item in enumerate(results):
            if isinstance(item, BaseException):
                cand, conv_id = conv_pairs[idx]
                logger.exception("Unexpected tick gather error for %s: %s", cand.trigger_id, item)
                try:
                    fact_sheet = build_fact_sheet(cand, body.now)
                    action = composer.compose_deterministic(fact_sheet, cand, conv_id)
                    lang = fact_sheet.target_language
                    meta = {
                        "archetype": fact_sheet.archetype,
                        "trigger_summary": fact_sheet.trigger_summary,
                        "required_citation": fact_sheet.required_citation,
                        "matched_digest": fact_sheet.matched_digest,
                        "concrete_slots": list(fact_sheet.concrete_slots),
                        "active_offers": list(fact_sheet.active_offers),
                        "salutation": fact_sheet.salutation,
                        "recipient_salutation": fact_sheet.recipient_salutation,
                    }
                except Exception:
                    continue
            else:
                cand, action, lang, meta = item

            state_store.record_proactive_send(
                action=action,
                trigger_version=cand.trigger_version,
                trigger=cand.trigger,
                category_slug=cand.category_slug,
                now_iso=body.now,
                language=lang,
                metadata=meta,
            )
            actions.append(action)
            if len(actions) >= cfg.max_actions_per_tick:
                break

        return TickResponse(actions=actions)

    # -------------------------------------------------------------------------
    # POST /v1/reply — Synchronous multi-turn reply handler
    # -------------------------------------------------------------------------
    @application.post("/v1/reply")
    async def reply(body: ReplyRequest) -> JSONResponse:
        if body.received_at:
            state_store.advance_sim_now(body.received_at)

        deadline = time.monotonic() + cfg.reply_deadline_seconds
        try:
            resp: ReplyResponse = await asyncio.wait_for(
                reply_engine.handle_reply(state_store, body, deadline),
                timeout=max(1.0, cfg.reply_deadline_seconds + 1.5),
            )
        except Exception:
            logger.exception("Reply handler fallback triggered for conv=%s", body.conversation_id)
            resp = ReplyResponse(
                action="wait",
                wait_seconds=1800,
                rationale="Temporary processing fallback; backing off 30 minutes to protect responsiveness.",
            )

        return JSONResponse(status_code=200, content=resp.to_wire_dict())

    # -------------------------------------------------------------------------
    # POST /v1/teardown — Optional post-test state wipe (testing-brief §11)
    # -------------------------------------------------------------------------
    @application.post("/v1/teardown")
    async def teardown() -> dict[str, Any]:
        state_store.teardown()
        return {"status": "ok", "wiped": True}

    return application


app = create_app()
