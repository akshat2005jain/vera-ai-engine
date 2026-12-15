"""Thread/async-safe in-memory state store with atomic versioning and diff tracking."""

from __future__ import annotations

import copy
import re
import time
from datetime import datetime, timedelta, timezone
from typing import Any

from vera.models import (
    VALID_SCOPES,
    ContextRecord,
    ConversationRecord,
    ConversationTurn,
    TickAction,
)


def utc_now_iso() -> str:
    """Return current wall-clock UTC time as ISO-8601 string with millisecond precision."""
    return datetime.now(timezone.utc).isoformat(timespec="milliseconds").replace("+00:00", "Z")


def parse_iso_dt(value: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp (Z, +00:00, +05:30, or naive) into timezone-aware UTC datetime."""
    if not value or not isinstance(value, str):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        # Try date-only fallback (YYYY-MM-DD)
        try:
            dt = datetime.strptime(text[:10], "%Y-%m-%d")
        except ValueError:
            return None
    if dt.tzinfo is None:
        return dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def add_seconds_iso(ts_iso: str | None, seconds: int) -> str:
    """Add seconds to a simulated ISO-8601 timestamp (fallback to UTC now)."""
    base = parse_iso_dt(ts_iso) or datetime.now(timezone.utc)
    target = base + timedelta(seconds=max(0, int(seconds)))
    return target.isoformat(timespec="seconds").replace("+00:00", "Z")


def _short_slug(raw: str, max_len: int = 24) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9]+", "_", raw).strip("_")
    return cleaned[:max_len] or "id"


def _compute_context_diff(
    scope: str,
    old_payload: dict[str, Any] | None,
    new_payload: dict[str, Any],
    is_midtest: bool,
) -> dict[str, Any]:
    """Compute structured Phase 3 version-diff metadata between old and new context payloads."""
    diff: dict[str, Any] = {}

    if old_payload is None:
        if is_midtest:
            if scope == "customer":
                diff["is_new_midtest_customer"] = True
            elif scope == "merchant":
                diff["is_new_midtest_merchant"] = True
            elif scope == "category":
                diff["is_new_midtest_category"] = True
            elif scope == "trigger":
                diff["is_new_midtest_trigger"] = True
        return diff

    if scope == "category":
        old_digests = {
            str(d.get("id")): d
            for d in (old_payload.get("digest") or [])
            if isinstance(d, dict) and d.get("id")
        }
        new_digest_ids: list[str] = []
        updated_digest_ids: list[str] = []
        for item in new_payload.get("digest") or []:
            if not isinstance(item, dict):
                continue
            did = str(item.get("id") or "")
            if not did:
                continue
            if did not in old_digests:
                new_digest_ids.append(did)
            elif old_digests[did] != item:
                updated_digest_ids.append(did)
        if new_digest_ids:
            diff["new_digest_ids"] = new_digest_ids
        if updated_digest_ids:
            diff["updated_digest_ids"] = updated_digest_ids

        old_trends = {
            str(t.get("query", "")).lower()
            for t in (old_payload.get("trend_signals") or [])
            if isinstance(t, dict)
        }
        new_trends = [
            t
            for t in (new_payload.get("trend_signals") or [])
            if isinstance(t, dict) and str(t.get("query", "")).lower() not in old_trends
        ]
        if new_trends:
            diff["new_trend_signals"] = new_trends

        old_beats = {
            (str(b.get("month_range", "")), str(b.get("note", "")))
            for b in (old_payload.get("seasonal_beats") or [])
            if isinstance(b, dict)
        }
        new_beats = [
            b
            for b in (new_payload.get("seasonal_beats") or [])
            if isinstance(b, dict)
            and (str(b.get("month_range", "")), str(b.get("note", ""))) not in old_beats
        ]
        if new_beats:
            diff["new_seasonal_beats"] = new_beats

        old_offers = {
            str(o.get("id") or o.get("title") or "")
            for o in (old_payload.get("offer_catalog") or [])
            if isinstance(o, dict)
        }
        new_offer_ids = [
            str(o.get("id") or o.get("title") or "")
            for o in (new_payload.get("offer_catalog") or [])
            if isinstance(o, dict)
            and str(o.get("id") or o.get("title") or "") not in old_offers
        ]
        if new_offer_ids:
            diff["new_offer_catalog_ids"] = new_offer_ids

        old_pc = {
            str(p.get("id") or p.get("title") or "")
            for p in (old_payload.get("patient_content_library") or [])
            if isinstance(p, dict)
        }
        new_pc = [
            str(p.get("id") or p.get("title") or "")
            for p in (new_payload.get("patient_content_library") or [])
            if isinstance(p, dict)
            and str(p.get("id") or p.get("title") or "") not in old_pc
        ]
        if new_pc:
            diff["new_patient_content_ids"] = new_pc

    elif scope == "merchant":
        old_perf = old_payload.get("performance") or {}
        new_perf = new_payload.get("performance") or {}
        perf_changes: dict[str, dict[str, Any]] = {}
        if isinstance(old_perf, dict) and isinstance(new_perf, dict):
            for k, new_val in new_perf.items():
                if k == "delta_7d" and isinstance(new_val, dict):
                    old_d7 = old_perf.get("delta_7d") if isinstance(old_perf.get("delta_7d"), dict) else {}
                    for dk, dval in new_val.items():
                        if old_d7.get(dk) != dval:
                            perf_changes[f"delta_7d.{dk}"] = {"old": old_d7.get(dk), "new": dval}
                elif old_perf.get(k) != new_val:
                    perf_changes[k] = {"old": old_perf.get(k), "new": new_val}
        if perf_changes:
            diff["perf_changes"] = perf_changes

        old_signals = set(str(s) for s in (old_payload.get("signals") or []))
        new_signals = [str(s) for s in (new_payload.get("signals") or []) if str(s) not in old_signals]
        if new_signals:
            diff["new_signals"] = new_signals

        old_offers = {
            str(o.get("id") or o.get("title") or ""): o
            for o in (old_payload.get("offers") or [])
            if isinstance(o, dict)
        }
        new_offers = [
            o
            for o in (new_payload.get("offers") or [])
            if isinstance(o, dict)
            and old_offers.get(str(o.get("id") or o.get("title") or "")) != o
        ]
        if new_offers:
            diff["new_offers"] = new_offers

        old_themes = {
            (str(t.get("theme", "")), str(t.get("sentiment", ""))): t
            for t in (old_payload.get("review_themes") or [])
            if isinstance(t, dict)
        }
        new_themes = [
            t
            for t in (new_payload.get("review_themes") or [])
            if isinstance(t, dict)
            and old_themes.get((str(t.get("theme", "")), str(t.get("sentiment", "")))) != t
        ]
        if new_themes:
            diff["new_review_themes"] = new_themes

        old_hist = old_payload.get("conversation_history") or []
        new_hist = new_payload.get("conversation_history") or []
        if isinstance(old_hist, list) and isinstance(new_hist, list) and len(new_hist) > len(old_hist):
            diff["new_conversation_turns"] = new_hist[len(old_hist) :]

        old_sub = old_payload.get("subscription") or {}
        new_sub = new_payload.get("subscription") or {}
        if isinstance(old_sub, dict) and isinstance(new_sub, dict) and old_sub != new_sub:
            diff["subscription_changed"] = {"old": old_sub, "new": new_sub}

        old_agg = old_payload.get("customer_aggregate") or {}
        new_agg = new_payload.get("customer_aggregate") or {}
        if isinstance(old_agg, dict) and isinstance(new_agg, dict):
            agg_changes = {
                k: {"old": old_agg.get(k), "new": v}
                for k, v in new_agg.items()
                if old_agg.get(k) != v
            }
            if agg_changes:
                diff["customer_aggregate_changes"] = agg_changes

        old_ver = (old_payload.get("identity") or {}).get("verified")
        new_ver = (new_payload.get("identity") or {}).get("verified")
        if old_ver != new_ver:
            diff["verified_changed"] = {"old": old_ver, "new": new_ver}

    elif scope == "customer":
        if old_payload.get("state") != new_payload.get("state"):
            diff["state_change"] = {"old": old_payload.get("state"), "new": new_payload.get("state")}
        if old_payload.get("consent") != new_payload.get("consent"):
            diff["consent_change"] = {
                "old": old_payload.get("consent"),
                "new": new_payload.get("consent"),
            }
        old_svcs = list((old_payload.get("relationship") or {}).get("services_received") or [])
        new_svcs = list((new_payload.get("relationship") or {}).get("services_received") or [])
        if len(new_svcs) > len(old_svcs):
            diff["new_services"] = new_svcs[len(old_svcs) :]
        if old_payload.get("preferences") != new_payload.get("preferences"):
            diff["preferences_changed"] = {
                "old": old_payload.get("preferences"),
                "new": new_payload.get("preferences"),
            }

    elif scope == "trigger":
        if old_payload != new_payload:
            diff["trigger_updated"] = True
            if old_payload.get("urgency") != new_payload.get("urgency"):
                diff["urgency_changed"] = {
                    "old": old_payload.get("urgency"),
                    "new": new_payload.get("urgency"),
                }

    return diff


class StateStore:
    """In-memory state store for contexts, conversations, suppressions, and auto-reply streaks."""

    def __init__(self) -> None:
        self._start_monotonic: float = time.monotonic()
        self._contexts: dict[tuple[str, str], ContextRecord] = {}
        self._counts: dict[str, int] = {
            "category": 0,
            "merchant": 0,
            "customer": 0,
            "trigger": 0,
        }
        self._conversations: dict[str, ConversationRecord] = {}
        self._acted_triggers: dict[str, int] = {}  # trigger_id -> version
        self._suppression_ledger: dict[tuple[str, str | None, str], str] = {}
        self._opted_out_merchants: dict[str, str] = {}  # merchant_id -> reason
        self._opted_out_customers: dict[tuple[str, str], str] = {}  # (merchant_id, customer_id) -> reason
        self._merchant_auto_msg_counts: dict[tuple[str, str], int] = {}
        self._merchant_auto_consecutive: dict[str, int] = {}
        self._merchant_recent_inbound: dict[tuple[str, str], int] = {}
        self._conv_seq: int = 0
        self._tick_seq: int = 0
        self._has_ticked: bool = False
        self.sim_now: str | None = None

    # -------------------------------------------------------------------------
    # Healthz & Clock
    # -------------------------------------------------------------------------

    def uptime_seconds(self) -> int:
        """Lock-free integer uptime in seconds."""
        return max(0, int(time.monotonic() - self._start_monotonic))

    def get_counts(self) -> dict[str, int]:
        """Lock-free exact loaded context counts across all 4 required scopes."""
        return {
            "category": self._counts["category"],
            "merchant": self._counts["merchant"],
            "customer": self._counts["customer"],
            "trigger": self._counts["trigger"],
        }

    def advance_sim_now(self, ts_iso: str | None) -> str:
        """Update simulated clock if ts_iso is valid (returns effective ISO timestamp)."""
        if ts_iso:
            parsed = parse_iso_dt(ts_iso)
            if parsed is not None:
                cur = parse_iso_dt(self.sim_now)
                if cur is None or parsed >= cur:
                    self.sim_now = ts_iso
                return ts_iso
        return self.sim_now or utc_now_iso()

    def mark_tick(self, now_iso: str) -> int:
        """Record a /v1/tick invocation, advancing simulated time and tick sequence."""
        self._has_ticked = True
        self._tick_seq += 1
        self.advance_sim_now(now_iso)
        return self._tick_seq

    @property
    def has_ticked(self) -> bool:
        return self._has_ticked

    @property
    def tick_seq(self) -> int:
        return self._tick_seq

    # -------------------------------------------------------------------------
    # Context Management (Atomic Versioned Upsert)
    # -------------------------------------------------------------------------

    def upsert_context(
        self,
        scope: str,
        context_id: str,
        version: int,
        payload: dict[str, Any],
        delivered_at: str | None = None,
    ) -> tuple[bool, ContextRecord]:
        """Atomically store or replace a versioned context.

        Returns (accepted, record):
        - If existing.version >= version: returns (False, existing) without mutating state.
        - If new or version > existing.version: computes diff, atomically replaces, returns (True, new_record).
        """
        if scope not in VALID_SCOPES:
            raise ValueError(f"Invalid scope: {scope!r}")

        key = (scope, context_id)
        existing = self._contexts.get(key)
        if existing is not None and version <= existing.version:
            return (False, existing)

        stored_at = utc_now_iso()
        effective_delivered = delivered_at or self.sim_now or stored_at
        if delivered_at:
            self.advance_sim_now(delivered_at)

        payload_copy = copy.deepcopy(payload)
        diff = _compute_context_diff(
            scope=scope,
            old_payload=existing.payload if existing is not None else None,
            new_payload=payload_copy,
            is_midtest=self._has_ticked,
        )

        record = ContextRecord(
            scope=scope,
            context_id=context_id,
            version=version,
            payload=payload_copy,
            delivered_at=effective_delivered,
            stored_at=stored_at,
            diff=diff,
            updated_at_sim=effective_delivered if (existing is not None or self._has_ticked) else None,
        )

        self._contexts[key] = record
        if existing is None:
            self._counts[scope] += 1

        return (True, record)

    def get_context(self, scope: str, context_id: str) -> ContextRecord | None:
        """Retrieve a stored ContextRecord by (scope, context_id)."""
        return self._contexts.get((scope, context_id))

    def get_payload(self, scope: str, context_id: str) -> dict[str, Any] | None:
        """Retrieve stored payload dict by (scope, context_id)."""
        rec = self._contexts.get((scope, context_id))
        return rec.payload if rec is not None else None

    def list_contexts(self, scope: str) -> list[ContextRecord]:
        """List all stored ContextRecords for a given scope."""
        return [rec for (sc, _), rec in self._contexts.items() if sc == scope]

    # -------------------------------------------------------------------------
    # Suppression, Dedup & Opt-Out Ledgers
    # -------------------------------------------------------------------------

    def has_acted_on_trigger(self, trigger_id: str, version: int) -> bool:
        """Check whether (trigger_id, version) has already produced an outbound action."""
        acted_v = self._acted_triggers.get(trigger_id)
        return acted_v is not None and acted_v >= version

    def is_suppression_key_used(
        self,
        merchant_id: str,
        customer_id: str | None,
        suppression_key: str,
    ) -> bool:
        """Scoped deduplication check on (merchant_id, customer_id, suppression_key)."""
        if not suppression_key:
            return False
        return (merchant_id, customer_id, suppression_key) in self._suppression_ledger

    def mark_opt_out(
        self,
        merchant_id: str | None,
        customer_id: str | None = None,
        reason: str = "explicit_opt_out",
    ) -> None:
        """Record hard opt-out suppression for a merchant or specific customer."""
        if merchant_id and customer_id:
            self._opted_out_customers[(merchant_id, customer_id)] = reason
        elif merchant_id:
            self._opted_out_merchants[merchant_id] = reason

    def is_opted_out(
        self,
        merchant_id: str | None,
        customer_id: str | None = None,
    ) -> bool:
        """Check if target recipient has opted out."""
        if not merchant_id:
            return False
        if customer_id:
            return (merchant_id, customer_id) in self._opted_out_customers
        return merchant_id in self._opted_out_merchants

    # -------------------------------------------------------------------------
    # Conversation Lifecycle & Dual Auto-Reply Tracking
    # -------------------------------------------------------------------------

    def next_conversation_id(
        self,
        merchant_id: str,
        trigger_id: str,
        customer_id: str | None = None,
    ) -> str:
        """Generate a unique, deterministic, human-readable conversation_id for /v1/tick."""
        m_part = _short_slug(merchant_id, 16)
        t_part = _short_slug(trigger_id, 22)
        c_part = f"_{_short_slug(customer_id, 12)}" if customer_id else ""
        while True:
            self._conv_seq += 1
            cid = f"conv_{m_part}_{t_part}{c_part}_{self._conv_seq}"
            if cid not in self._conversations:
                return cid

    def get_conversation(self, conversation_id: str) -> ConversationRecord | None:
        """Fetch an existing conversation record if present."""
        return self._conversations.get(conversation_id)

    def record_proactive_send(
        self,
        action: TickAction,
        trigger_version: int,
        trigger: dict[str, Any],
        category_slug: str,
        now_iso: str,
        language: str = "en",
        metadata: dict[str, Any] | None = None,
    ) -> ConversationRecord:
        """Persist state for a proactive message sent during /v1/tick."""
        self._acted_triggers[action.trigger_id] = trigger_version
        if action.suppression_key:
            self._suppression_ledger[
                (action.merchant_id, action.customer_id, action.suppression_key)
            ] = action.conversation_id

        conv = ConversationRecord(
            conversation_id=action.conversation_id,
            merchant_id=action.merchant_id,
            customer_id=action.customer_id,
            category_slug=category_slug,
            send_as=action.send_as,
            trigger_id=action.trigger_id,
            trigger_kind=str(trigger.get("kind") or ""),
            trigger_payload=copy.deepcopy(trigger.get("payload") or {}),
            status="active",
            intent_stage="opened",
            language=language,
            turns=[
                ConversationTurn(
                    turn_number=1,
                    role="bot",
                    text=action.body,
                    ts=now_iso,
                    action="send",
                    cta=action.cta,
                )
            ],
            bot_sent_bodies=[action.body],
            created_at=now_iso,
            updated_at=now_iso,
            metadata=dict(metadata or {}),
        )
        self._conversations[action.conversation_id] = conv
        return conv

    def get_or_hydrate_conversation(
        self,
        conversation_id: str,
        merchant_id: str | None = None,
        customer_id: str | None = None,
        from_role: str = "merchant",
        now_iso: str | None = None,
    ) -> ConversationRecord:
        """Return existing ConversationRecord or hydrate a fresh one for cold /v1/reply calls."""
        effective_now = self.advance_sim_now(now_iso)
        existing = self._conversations.get(conversation_id)
        if existing is not None:
            if merchant_id and not existing.merchant_id:
                existing.merchant_id = merchant_id
            if customer_id and not existing.customer_id:
                existing.customer_id = customer_id
            if existing.merchant_id and not existing.category_slug:
                m_payload = self.get_payload("merchant", existing.merchant_id)
                if m_payload:
                    existing.category_slug = str(m_payload.get("category_slug") or "")
            existing.updated_at = effective_now
            return existing

        # Cold hydration (e.g. judge_simulator.py calling /v1/reply directly)
        category_slug = ""
        language = "en"
        send_as = "merchant_on_behalf" if (from_role == "customer" or customer_id) else "vera"

        m_payload = self.get_payload("merchant", merchant_id) if merchant_id else None
        if m_payload:
            category_slug = str(m_payload.get("category_slug") or "")
            langs = (m_payload.get("identity") or {}).get("languages") or []
            if isinstance(langs, list) and langs:
                if "hi" in langs and "en" in langs:
                    language = "hi-en mix"
                elif "hi" in langs:
                    language = "hi"
                else:
                    language = str(langs[0])

        c_payload = self.get_payload("customer", customer_id) if customer_id else None
        if c_payload:
            pref = (c_payload.get("identity") or {}).get("language_pref")
            if pref:
                language = str(pref)
            if not merchant_id and c_payload.get("merchant_id"):
                merchant_id = str(c_payload["merchant_id"])
                m_payload = self.get_payload("merchant", merchant_id)
                if m_payload:
                    category_slug = str(m_payload.get("category_slug") or "")

        # Try attaching the most recent stored trigger for this merchant if available
        trigger_id: str | None = None
        trigger_kind: str | None = None
        trigger_payload: dict[str, Any] = {}
        if merchant_id:
            matching_triggers = [
                rec
                for rec in self.list_contexts("trigger")
                if (rec.payload.get("merchant_id") or (rec.payload.get("payload") or {}).get("merchant_id"))
                == merchant_id
            ]
            if matching_triggers:
                latest_trg = matching_triggers[-1].payload
                trigger_id = str(latest_trg.get("id") or matching_triggers[-1].context_id)
                trigger_kind = str(latest_trg.get("kind") or "")
                trigger_payload = copy.deepcopy(latest_trg.get("payload") or {})

        conv = ConversationRecord(
            conversation_id=conversation_id,
            merchant_id=merchant_id,
            customer_id=customer_id,
            category_slug=category_slug or None,
            send_as=send_as,
            trigger_id=trigger_id,
            trigger_kind=trigger_kind,
            trigger_payload=trigger_payload,
            status="active",
            intent_stage="opened",
            language=language,
            created_at=effective_now,
            updated_at=effective_now,
        )
        self._conversations[conversation_id] = conv
        return conv

    def has_active_or_waiting_conflict(
        self,
        merchant_id: str,
        customer_id: str | None,
        trigger_kind: str | None,
        now_iso: str,
    ) -> tuple[bool, str]:
        """Check if an open/waiting conversation blocks initiating a new proactive message."""
        now_dt = parse_iso_dt(now_iso)
        for conv in self._conversations.values():
            if conv.merchant_id != merchant_id:
                continue
            if conv.customer_id != customer_id:
                continue
            if conv.status == "ended":
                continue

            if conv.status == "waiting" and conv.wait_until:
                wait_dt = parse_iso_dt(conv.wait_until)
                if wait_dt is not None and now_dt is not None:
                    if now_dt < wait_dt:
                        return (True, f"recipient_in_wait_backoff_until_{conv.wait_until}")
                    # Wait expired -> lift wait state
                    conv.wait_until = None
                    conv.status = "active"
                else:
                    return (True, "recipient_in_wait_backoff")

            if conv.status == "active" and trigger_kind and conv.trigger_kind == trigger_kind:
                return (True, f"active_conversation_same_kind:{conv.conversation_id}")

        return (False, "")

    def record_inbound_fingerprint(self, conv: ConversationRecord, normalized_msg: str) -> int:
        """Track repeated identical inbound messages across both conversation and merchant."""
        if not normalized_msg:
            return 0
        conv_count = sum(
            1
            for t in conv.turns
            if t.role in {"merchant", "customer"} and self._norm_key(t.text) == normalized_msg
        )
        key_id = conv.merchant_id or conv.conversation_id
        m_key = (key_id, normalized_msg)
        self._merchant_recent_inbound[m_key] = self._merchant_recent_inbound.get(m_key, 0) + 1
        return max(conv_count, self._merchant_recent_inbound[m_key])

    def record_auto_reply_hit(self, conv: ConversationRecord, normalized_msg: str) -> int:
        """Record an auto-reply hit on BOTH conversation and merchant scopes.

        Crucially handles judge_simulator.py rotating conv_auto_1..4 for the same merchant_id.
        Returns the effective consecutive auto-reply hit count (1, 2, 3...).
        """
        conv.auto_reply_count += 1
        msg_key = normalized_msg or "__auto__"
        eff_count = conv.auto_reply_count

        if conv.merchant_id:
            pair_key = (conv.merchant_id, msg_key)
            self._merchant_auto_msg_counts[pair_key] = (
                self._merchant_auto_msg_counts.get(pair_key, 0) + 1
            )
            self._merchant_auto_consecutive[conv.merchant_id] = (
                self._merchant_auto_consecutive.get(conv.merchant_id, 0) + 1
            )
            eff_count = max(
                eff_count,
                self._merchant_auto_msg_counts[pair_key],
                self._merchant_auto_consecutive[conv.merchant_id],
            )

        return eff_count

    def reset_auto_reply_streak(self, conv: ConversationRecord) -> None:
        """Reset auto-reply streak when a genuine human reply arrives."""
        conv.auto_reply_count = 0
        if conv.merchant_id:
            self._merchant_auto_consecutive.pop(conv.merchant_id, None)
            stale_keys = [k for k in self._merchant_auto_msg_counts if k[0] == conv.merchant_id]
            for k in stale_keys:
                self._merchant_auto_msg_counts.pop(k, None)

    @staticmethod
    def _norm_key(text: str) -> str:
        return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", "", text.lower())).strip()

    # -------------------------------------------------------------------------
    # Teardown
    # -------------------------------------------------------------------------

    def teardown(self) -> None:
        """Atomically wipe all state per testing-brief §11."""
        self._contexts.clear()
        self._counts = {
            "category": 0,
            "merchant": 0,
            "customer": 0,
            "trigger": 0,
        }
        self._conversations.clear()
        self._acted_triggers.clear()
        self._suppression_ledger.clear()
        self._opted_out_merchants.clear()
        self._opted_out_customers.clear()
        self._merchant_auto_msg_counts.clear()
        self._merchant_auto_consecutive.clear()
        self._merchant_recent_inbound.clear()
        self._conv_seq = 0
        self._tick_seq = 0
        self._has_ticked = False
        self.sim_now = None
