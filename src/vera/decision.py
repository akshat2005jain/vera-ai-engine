"""Deterministic 6-gate Decision Engine for POST /v1/tick candidate selection."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from vera.models import CandidateTrigger
from vera.store import StateStore, parse_iso_dt


_RX_CORPUS_TOKENS = (
    "rx",
    "refill",
    "prescription",
    "molecule",
    "pharma",
    "pharmac",
    "medicine",
    "medication",
    "tablet",
    "capsule",
    "dispens",
    "schedule h",
    "cdsco",
    "dcgi",
    "chronic",
    "drug",
)

_RECALL_CORPUS_TOKENS = (
    "recall",
    "checkup",
    "check-up",
    "cleaning",
    "patient",
    "dental",
    "clinic",
    "clinical",
    "fluoride",
    "service",
    "maintenance",
    "optical",
    "eye test",
    "vet",
    "vaccin",
    "pharma",
    "rx",
    "prescription",
)


def _extract_merchant_id(trigger: dict[str, Any]) -> str | None:
    mid = trigger.get("merchant_id")
    if mid:
        return str(mid)
    payload = trigger.get("payload")
    if isinstance(payload, dict) and payload.get("merchant_id"):
        return str(payload["merchant_id"])
    return None


def _extract_customer_id(trigger: dict[str, Any]) -> str | None:
    cid = trigger.get("customer_id")
    if cid:
        return str(cid)
    payload = trigger.get("payload")
    if isinstance(payload, dict) and payload.get("customer_id"):
        return str(payload["customer_id"])
    return None


def _synthesize_suppression_key(
    trigger: dict[str, Any],
    merchant_id: str,
    customer_id: str | None,
    now_dt: datetime | None,
) -> str:
    raw = str(trigger.get("suppression_key") or "").strip()
    if raw:
        return raw
    kind = str(trigger.get("kind") or "trigger").strip()
    if now_dt is not None:
        iso_year, iso_week, _ = now_dt.isocalendar()
        window = f"{iso_year}-W{iso_week:02d}"
    else:
        window = "active"
    target = customer_id or merchant_id
    return f"{kind}:{target}:{window}"


def _build_category_corpus(category: dict[str, Any], merchant: dict[str, Any], customer: dict[str, Any] | None) -> str:
    """Dynamically flatten category + merchant + customer schema text (zero hardcoded slugs)."""
    parts: list[str] = [
        str(category.get("slug") or ""),
        str(category.get("display_name") or ""),
        json.dumps(category.get("voice") or {}, ensure_ascii=False),
        json.dumps(category.get("offer_catalog") or [], ensure_ascii=False),
        json.dumps(category.get("regulatory_authorities") or [], ensure_ascii=False),
        json.dumps(category.get("professional_journals") or [], ensure_ascii=False),
        json.dumps(list((merchant.get("customer_aggregate") or {}).keys()), ensure_ascii=False),
    ]
    if customer:
        rel = customer.get("relationship") or {}
        parts.append(json.dumps(rel, ensure_ascii=False))
        parts.append(json.dumps(customer.get("consent") or {}, ensure_ascii=False))
    return " ".join(parts).lower()


def _check_customer_consent_and_reachability(
    trigger: dict[str, Any],
    merchant: dict[str, Any],
    customer: dict[str, Any],
) -> tuple[bool, str]:
    """Gate 4: Verify customer reachability, opt-in status, and consent-scope compatibility."""
    identity = customer.get("identity") or {}
    prefs = customer.get("preferences") or {}
    consent = customer.get("consent") or {}
    payload = trigger.get("payload") or {}
    kind = str(trigger.get("kind") or "").lower()
    is_placeholder = bool(payload.get("placeholder"))

    # Hard reachability & opt-in checks
    phone = identity.get("phone_redacted")
    if phone is None or (isinstance(phone, str) and not phone.strip()):
        return (False, "customer_no_phone")

    channel = str(prefs.get("channel") or "").lower().strip()
    if channel == "none_recorded":
        return (False, "customer_unreachable_channel")

    # Strict `is False` check: Phase 3 minimal customer payloads may omit `reminder_opt_in`
    if prefs.get("reminder_opt_in") is False:
        return (False, "customer_reminder_opt_out")

    if not consent.get("opted_in_at"):
        return (False, "customer_not_opted_in")

    raw_scopes = consent.get("scope") or []
    scopes = [str(s).lower().strip() for s in raw_scopes if str(s).strip()]
    if not scopes:
        return (False, "customer_empty_consent_scope")

    scope_blob = " ".join(scopes)
    c_state = str(customer.get("state") or "").lower()
    sub_status = str((merchant.get("subscription") or {}).get("status") or "active").lower()

    # Consent-scope compatibility matrix
    if "chronic" in kind or "refill" in kind:
        valid_tokens = ("refill", "delivery", "recall", "rx", "prescription", "reminder", "chronic", "medication")
        if not any(tok in scope_blob for tok in valid_tokens):
            return (False, "consent_scope_mismatch_refill")

    elif "recall" in kind:
        direct_tokens = ("recall", "appointment", "reminder", "treatment", "checkup", "service", "visit")
        promo_tokens = ("promotional", "winback", "offers", "renewal")
        has_direct = any(tok in scope_blob for tok in direct_tokens)
        has_promo = any(tok in scope_blob for tok in promo_tokens)
        if not has_direct:
            if is_placeholder or not (has_promo and c_state in {"lapsed_soft", "lapsed_hard"}):
                return (False, "consent_scope_mismatch_recall")

    elif "appointment" in kind:
        appt_tokens = ("appointment", "reminder", "booking", "visit")
        has_appt = any(tok in scope_blob for tok in appt_tokens)
        has_concrete_slot = any(
            payload.get(k) for k in ("slot", "slots", "appointment_time", "time", "date", "available_slots")
        )
        if not has_appt:
            if is_placeholder and (not has_concrete_slot or sub_status == "expired"):
                return (False, "consent_scope_mismatch_appointment")
        elif is_placeholder and not has_concrete_slot and sub_status == "expired":
            return (False, "ungrounded_placeholder_appointment_expired_merchant")

    elif any(k in kind for k in ("wedding", "bridal", "trial")):
        valid_tokens = ("bridal", "wedding", "trial", "program", "appointment", "followup", "follow_up", "promotional", "offers", "reminder")
        if not any(tok in scope_blob for tok in valid_tokens):
            return (False, "consent_scope_mismatch_followup")

    elif "lapsed" in kind or "winback" in kind:
        valid_tokens = ("winback", "renewal", "recall", "promotional", "offers", "reminder", "appointment")
        if not any(tok in scope_blob for tok in valid_tokens):
            return (False, "consent_scope_mismatch_winback")

    return (True, "")


def _check_semantic_coherence_and_horizon(
    trigger: dict[str, Any],
    category: dict[str, Any],
    merchant: dict[str, Any],
    customer: dict[str, Any] | None,
) -> tuple[bool, str]:
    """Gate 5: Suppress cross-vertical placeholder corruptions and premature low-urgency horizons."""
    payload = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}
    kind = str(trigger.get("kind") or "").lower()
    urgency = int(trigger.get("urgency") or 1)
    is_placeholder = bool(payload.get("placeholder"))

    # 1. Cross-vertical placeholder coherence check (schema-driven, zero hardcoded slugs)
    if is_placeholder:
        corpus = _build_category_corpus(category, merchant, customer)

        if "chronic" in kind or "refill" in kind:
            if not any(tok in corpus for tok in _RX_CORPUS_TOKENS):
                return (False, "cross_vertical_placeholder_mismatch_refill")

        if "recall" in kind and str(trigger.get("scope") or "").lower() == "customer":
            if not any(tok in corpus for tok in _RECALL_CORPUS_TOKENS):
                return (False, "cross_vertical_placeholder_mismatch_recall")

        # Placeholder appointment_tomorrow with no slot time on a lapsed_hard/churned customer
        if "appointment_tomorrow" in kind:
            has_concrete_slot = any(
                payload.get(k) for k in ("slot", "slots", "appointment_time", "time", "date")
            )
            c_state = str((customer or {}).get("state") or "").lower()
            if not has_concrete_slot and c_state in {"lapsed_hard", "churned"}:
                return (False, "ungrounded_placeholder_appointment_lapsed")

    # 2. Premature horizon trap (e.g., Diwali 188 days away at urgency 1)
    days_until = payload.get("days_until")
    if isinstance(days_until, (int, float)) and days_until > 45 and urgency <= 1:
        return (False, f"premature_horizon_{int(days_until)}d_low_urgency")

    return (True, "")


def _compute_priority(
    trigger: dict[str, Any],
    merchant: dict[str, Any],
    trigger_diff: dict[str, Any],
    merchant_diff: dict[str, Any],
    category_diff: dict[str, Any],
    customer_diff: dict[str, Any],
    now_dt: datetime | None,
) -> tuple[float, bool, list[str]]:
    """Compute deterministic priority score with Phase 3 adaptive-injection recency boost."""
    urgency = max(1, min(5, int(trigger.get("urgency") or 2)))
    payload = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}
    kind = str(trigger.get("kind") or "").lower()

    score = float(urgency * 10)
    reasons: list[str] = [f"urgency={urgency}"]
    has_fresh_update = False

    # Phase 3 adaptive recency boosts
    if customer_diff.get("is_new_midtest_customer") or customer_diff.get("state_change"):
        score += 15.0
        has_fresh_update = True
        reasons.append("fresh_customer_injection")

    if category_diff.get("new_digest_ids") or category_diff.get("updated_digest_ids"):
        score += 12.0
        has_fresh_update = True
        reasons.append("fresh_category_digest")

    if any(
        merchant_diff.get(k)
        for k in ("perf_changes", "new_signals", "new_review_themes", "new_conversation_turns", "new_offers")
    ):
        score += 12.0
        has_fresh_update = True
        reasons.append("fresh_merchant_update")

    if trigger_diff.get("trigger_updated"):
        score += 8.0
        has_fresh_update = True
        reasons.append("fresh_trigger_update")
    elif trigger_diff.get("is_new_midtest_trigger"):
        score += 4.0
        reasons.append("newly_arrived_trigger")

    # Active planning / live merchant intent boost
    history = merchant.get("conversation_history") or []
    last_engagement = ""
    if isinstance(history, list) and history and isinstance(history[-1], dict):
        last_engagement = str(history[-1].get("engagement") or "")
    if "planning" in kind or "intent" in kind or last_engagement.startswith("intent_"):
        score += 8.0
        reasons.append("active_merchant_intent")

    # Grounded richness boost over placeholder triggers
    if not payload.get("placeholder"):
        score += 5.0
        reasons.append("rich_payload")

    # Expiry proximity boost
    exp_dt = parse_iso_dt(trigger.get("expires_at"))
    if exp_dt is not None and now_dt is not None:
        hours_left = (exp_dt - now_dt).total_seconds() / 3600.0
        if 0 < hours_left <= 24.0:
            score += 4.0
            reasons.append("expiring_within_24h")
        elif 24.0 < hours_left <= 72.0:
            score += 2.0
            reasons.append("expiring_within_72h")

    return (score, has_fresh_update, reasons)


def hydrate_candidate(
    store: StateStore,
    trigger_id: str,
    now_iso: str,
) -> tuple[CandidateTrigger | None, str]:
    """Hydrate a single trigger from store without applying tick-wide caps (useful for offline export/tests)."""
    trg_rec = store.get_context("trigger", trigger_id)
    if trg_rec is None:
        return (None, "trigger_not_found")
    trigger = trg_rec.payload

    merchant_id = _extract_merchant_id(trigger)
    if not merchant_id:
        return (None, "missing_merchant_id")
    m_rec = store.get_context("merchant", merchant_id)
    if m_rec is None:
        return (None, "merchant_not_found")
    merchant = m_rec.payload

    category_slug = str(merchant.get("category_slug") or "").strip()
    if not category_slug:
        return (None, "missing_category_slug")
    cat_rec = store.get_context("category", category_slug)
    if cat_rec is None:
        return (None, "category_not_found")
    category = cat_rec.payload

    scope = str(trigger.get("scope") or "merchant").lower().strip()
    customer_id: str | None = None
    c_rec = None
    customer: dict[str, Any] | None = None
    send_as = "vera"

    if scope == "customer":
        customer_id = _extract_customer_id(trigger)
        if not customer_id:
            return (None, "missing_customer_id")
        c_rec = store.get_context("customer", customer_id)
        if c_rec is None:
            return (None, "customer_not_found")
        customer = c_rec.payload
        if customer.get("merchant_id") and str(customer["merchant_id"]) != merchant_id:
            return (None, "customer_merchant_mismatch")
        send_as = "merchant_on_behalf"

    now_dt = parse_iso_dt(now_iso)
    suppression_key = _synthesize_suppression_key(trigger, merchant_id, customer_id, now_dt)
    priority, has_fresh, reasons = _compute_priority(
        trigger=trigger,
        merchant=merchant,
        trigger_diff=trg_rec.diff,
        merchant_diff=m_rec.diff,
        category_diff=cat_rec.diff,
        customer_diff=c_rec.diff if c_rec is not None else {},
        now_dt=now_dt,
    )

    candidate = CandidateTrigger(
        trigger_id=trigger_id,
        trigger_version=trg_rec.version,
        trigger=trigger,
        merchant_id=merchant_id,
        merchant=merchant,
        merchant_version=m_rec.version,
        merchant_diff=dict(m_rec.diff),
        category_slug=category_slug,
        category=category,
        category_version=cat_rec.version,
        category_diff=dict(cat_rec.diff),
        customer_id=customer_id,
        customer=customer,
        customer_version=c_rec.version if c_rec is not None else None,
        customer_diff=dict(c_rec.diff) if c_rec is not None else {},
        send_as=send_as,
        suppression_key=suppression_key,
        priority_score=priority,
        has_fresh_update=has_fresh,
        selection_reasons=reasons,
    )
    return (candidate, "")


def evaluate_candidates(
    store: StateStore,
    available_triggers: list[str],
    now_iso: str,
    max_actions: int = 20,
) -> tuple[list[CandidateTrigger], dict[str, str]]:
    """Run all 6 pre-composition gates and return (selected_candidates, suppressed_reasons)."""
    now_dt = parse_iso_dt(now_iso)
    suppressed: dict[str, str] = {}
    survivors: list[CandidateTrigger] = []
    seen_trigger_ids: set[str] = set()

    for tid in available_triggers:
        if not tid or tid in seen_trigger_ids:
            continue
        seen_trigger_ids.add(tid)

        # Gate 1: Hydration
        candidate, err = hydrate_candidate(store, tid, now_iso)
        if candidate is None:
            suppressed[tid] = err
            continue

        trigger = candidate.trigger
        kind = str(trigger.get("kind") or "")

        # Gate 2: Simulated-clock expiry & scoped dedup
        exp_dt = parse_iso_dt(trigger.get("expires_at"))
        if exp_dt is not None and now_dt is not None and exp_dt <= now_dt:
            suppressed[tid] = "expired_trigger"
            continue

        if store.has_acted_on_trigger(tid, candidate.trigger_version):
            suppressed[tid] = "trigger_already_acted"
            continue

        if store.is_suppression_key_used(
            candidate.merchant_id, candidate.customer_id, candidate.suppression_key
        ):
            suppressed[tid] = "suppression_key_duplicate"
            continue

        # Gate 3: Opt-out & active/waiting conflict
        if store.is_opted_out(candidate.merchant_id, candidate.customer_id):
            suppressed[tid] = "recipient_opted_out"
            continue

        has_conflict, conflict_reason = store.has_active_or_waiting_conflict(
            merchant_id=candidate.merchant_id,
            customer_id=candidate.customer_id,
            trigger_kind=kind,
            now_iso=now_iso,
        )
        if has_conflict:
            suppressed[tid] = conflict_reason
            continue

        # Gate 4: Customer reachability & consent-scope gate
        if candidate.send_as == "merchant_on_behalf" and candidate.customer is not None:
            ok_consent, consent_reason = _check_customer_consent_and_reachability(
                trigger=trigger,
                merchant=candidate.merchant,
                customer=candidate.customer,
            )
            if not ok_consent:
                suppressed[tid] = consent_reason
                continue

        # Gate 5: Semantic coherence & premature horizon gate
        ok_sem, sem_reason = _check_semantic_coherence_and_horizon(
            trigger=trigger,
            category=candidate.category,
            merchant=candidate.merchant,
            customer=candidate.customer,
        )
        if not ok_sem:
            suppressed[tid] = sem_reason
            continue

        survivors.append(candidate)

    # Gate 6: Deterministic priority ranking + anti-spam per-recipient caps + 20/tick hard cap
    far_future = datetime(9999, 12, 31, tzinfo=timezone.utc)

    def _sort_key(c: CandidateTrigger) -> tuple[float, datetime, str]:
        exp_dt = parse_iso_dt(c.trigger.get("expires_at")) or far_future
        return (-c.priority_score, exp_dt, c.trigger_id)

    survivors.sort(key=_sort_key)

    selected: list[CandidateTrigger] = []
    used_merchant_vera: set[str] = set()
    used_recipient_pair: set[tuple[str, str | None]] = set()
    used_scoped_suppression: set[tuple[str, str | None, str]] = set()
    hard_cap = max(0, min(20, int(max_actions)))

    for c in survivors:
        if len(selected) >= hard_cap:
            suppressed[c.trigger_id] = "tick_action_cap_reached"
            continue

        # Scoped suppression dedup within the same tick batch
        sk_tuple = (c.merchant_id, c.customer_id, c.suppression_key)
        if sk_tuple in used_scoped_suppression:
            suppressed[c.trigger_id] = "same_tick_suppression_key_duplicate"
            continue

        # Max 1 proactive merchant-facing blast per merchant per tick
        if c.send_as == "vera":
            if c.merchant_id in used_merchant_vera:
                suppressed[c.trigger_id] = "max_one_merchant_action_per_tick"
                continue

        # Max 1 action per (merchant_id, customer_id) per tick
        pair = (c.merchant_id, c.customer_id)
        if pair in used_recipient_pair:
            suppressed[c.trigger_id] = "max_one_recipient_action_per_tick"
            continue

        selected.append(c)
        used_scoped_suppression.add(sk_tuple)
        used_recipient_pair.add(pair)
        if c.send_as == "vera":
            used_merchant_vera.add(c.merchant_id)

    return (selected, suppressed)


def select_candidates(
    store: StateStore,
    available_triggers: list[str],
    now_iso: str,
    max_actions: int = 20,
) -> list[CandidateTrigger]:
    """Run all 6 pre-composition gates and return the prioritized list of CandidateTriggers."""
    selected, _ = evaluate_candidates(
        store=store,
        available_triggers=available_triggers,
        now_iso=now_iso,
        max_actions=max_actions,
    )
    return selected
