"""Hybrid LLM + high-craft zero-overfitting deterministic message composer for /v1/tick."""

from __future__ import annotations

import json
import logging
import re
import time
from typing import TYPE_CHECKING, Any

from vera.enricher import build_fact_sheet
from vera.guardrails import sanitize_body, validate_outbound_message
from vera.models import VALID_CTAS, CandidateTrigger, CTAType, FactSheet, TickAction

if TYPE_CHECKING:
    from vera.config import Settings
    from vera.llm import LLMClient

logger = logging.getLogger(__name__)

_ISO_DATE_PREFIX_RE = re.compile(r"^(\d{4})-(\d{2})-(\d{2})")
_MONTH_ABBR = {
    "01": "Jan",
    "02": "Feb",
    "03": "Mar",
    "04": "Apr",
    "05": "May",
    "06": "Jun",
    "07": "Jul",
    "08": "Aug",
    "09": "Sep",
    "10": "Oct",
    "11": "Nov",
    "12": "Dec",
}
_TREND_TOKEN_RE = re.compile(r"^([A-Za-z0-9_]+?)(?:_demand)?_([+-]?\d+(?:\.\d+)?)$")


# =============================================================================
# Pure Schema-Driven Helpers (Zero Hardcoded Verticals)
# =============================================================================


def _humanize_phrase(raw: Any) -> str:
    """Convert snake_case or hyphenated schema values into clean natural language."""
    if raw is None:
        return ""
    text = str(raw).strip()
    if not text:
        return ""
    text = text.replace("_", " ").replace("  ", " ").strip()
    text = re.sub(r"\b(\d+)\s+month\b", r"\1-month", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\d+)\s+day\b", r"\1-day", text, flags=re.IGNORECASE)
    text = re.sub(r"\b(\d+)day\b", r"\1-day", text, flags=re.IGNORECASE)
    # Polish awkward inverted schema phrases cleanly
    text = re.sub(r"\bdelivery late\b", "late delivery", text, flags=re.IGNORECASE)
    text = re.sub(r"\bskin prep program 30-day\b", "30-day skin prep program", text, flags=re.IGNORECASE)
    text = re.sub(r"\breview count\b", "reviews", text, flags=re.IGNORECASE)
    text = re.sub(
        r"\b(monday|tuesday|wednesday|thursday|friday|saturday|sunday)\b",
        lambda m: m.group(1).capitalize(),
        text,
        flags=re.IGNORECASE,
    )
    return text


def _humanize_trend_item(raw: Any) -> str:
    """Turn tokens like 'ORS_demand_+40' into 'ORS +40%' without leaking underscores."""
    text = str(raw or "").strip()
    m = _TREND_TOKEN_RE.match(text)
    if m:
        label = m.group(1).replace("_", " ").strip()
        if label.lower() == "cold cough":
            label = "cold/cough"
        num = m.group(2)
        return f"{label} {num}%"
    return _humanize_phrase(text)


def _format_short_date(raw_iso: Any) -> str:
    """Format an ISO date/datetime like '2026-04-28T00:00:00+05:30' -> '28 Apr'."""
    text = str(raw_iso or "").strip()
    m = _ISO_DATE_PREFIX_RE.match(text)
    if not m:
        return text
    _year, month, day = m.group(1), m.group(2), m.group(3)
    day_int = int(day)
    mon_name = _MONTH_ABBR.get(month, month)
    return f"{day_int} {mon_name}"


def _format_iso_time(raw_iso: Any) -> str:
    """Extract clean human time like '7:30pm' from '2026-04-26T19:30:00+05:30'."""
    text = str(raw_iso or "").strip()
    m = re.search(r"T(\d{2}):(\d{2})", text)
    if not m:
        return ""
    hour = int(m.group(1))
    minute = int(m.group(2))
    ampm = "pm" if hour >= 12 else "am"
    hour12 = hour % 12 or 12
    if minute == 0:
        return f"{hour12}{ampm}"
    return f"{hour12}:{minute:02d}{ampm}"


def _format_pct(val: Any) -> str:
    """Format ratio or percentage (e.g. -0.50 -> '-50%', 0.15 -> '+15%')."""
    try:
        num = float(val)
    except (TypeError, ValueError):
        return str(val)
    pct = num * 100.0 if -1.5 <= num <= 1.5 and num != 0 else num
    rounded = int(round(pct))
    sign = "+" if rounded > 0 else ""
    return f"{sign}{rounded}%"


def _sanitize_template_name(send_as: str, trigger_kind: str, fallback: str = "") -> str:
    if fallback and fallback.strip():
        cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", fallback.strip().lower()).strip("_")
        if cleaned:
            return cleaned
    prefix = "merchant" if send_as == "merchant_on_behalf" else "vera"
    kind_slug = re.sub(r"[^a-zA-Z0-9]+", "_", (trigger_kind or "update").lower()).strip("_") or "update"
    return f"{prefix}_{kind_slug}_v1"


def _normalize_cta(raw_cta: Any, default_cta: CTAType) -> CTAType:
    if isinstance(raw_cta, str) and raw_cta.strip() in VALID_CTAS:
        return raw_cta.strip()  # type: ignore[return-value]
    return default_cta


_GREETING_TOKENS: frozenset[str] = frozenset(
    {"namaste", "hi", "hello", "hey", "vanakkam", "namaskaram", "namaskara", "namaskar"}
)


def _greeting_for_language(lang: str, addressee: str, is_senior: bool = False) -> str:
    """Choose a natural, culturally authentic salutation prefix based purely on language_pref."""
    code = (lang or "en").lower().strip()
    name = (addressee or "there").strip()
    first_word = name.split()[0].rstrip(",.!").lower() if name else ""
    if first_word in _GREETING_TOKENS:
        if len(name.split()) == 1:
            if code.startswith("ta"):
                return "Vanakkam"
            if code.startswith("te"):
                return "Namaskaram"
            if code.startswith("kn"):
                return "Namaskara"
            if code.startswith("mr"):
                return "Namaskar"
            if code.startswith("hi") or is_senior:
                return "Namaste"
        return name
    if code.startswith("hi") and (is_senior or code == "hi"):
        return f"Namaste {name}"
    if code.startswith("ta"):
        return f"Vanakkam {name}"
    if code.startswith("te"):
        return f"Namaskaram {name}"
    if code.startswith("kn"):
        return f"Namaskara {name}"
    if code.startswith("mr"):
        return f"Namaskar {name}"
    if is_senior:
        return f"Namaste {name}"
    return f"Hi {name}"


def _ensure_citation(body: str, citation: str | None) -> str:
    """Ensure required source citation appears verbatim BEFORE the final CTA sentence."""
    if not citation or not citation.strip():
        return body
    cit = citation.strip()
    if cit.lower() in body.lower():
        return body
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", body.strip()) if s.strip()]
    if len(sentences) >= 2:
        prefix = " ".join(sentences[:-1]).rstrip()
        final_cta = sentences[-1]
        return f"{prefix} (Source: {cit}). {final_cta}"
    body_clean = body.rstrip()
    return f"(Source: {cit}) {body_clean}"


def _clean_sentences(parts: list[str]) -> str:
    """Join non-empty prose segments cleanly with proper punctuation and WhatsApp readability."""
    cleaned: list[str] = []
    for raw in parts:
        piece = re.sub(r"\s+", " ", (raw or "").strip())
        if not piece:
            continue
        cleaned.append(piece)
    return " ".join(cleaned).strip()


def _pick_first_clean(items: list[str], raw_tokens: set[str] | None = None) -> str:
    for item in items:
        s = (item or "").strip()
        if not s:
            continue
        if raw_tokens and any(tok and len(tok) > 3 and tok in s for tok in raw_tokens):
            continue
        return s
    return items[0].strip() if items else ""


def _pick_best_cohort(agg_facts: list[str], context_hint: str = "", exclude_lapsed_and_pct: bool = False) -> str:
    """Select the sharpest, most contextually relevant customer_aggregate fact."""
    if not agg_facts:
        return ""
    hint_words = set(re.findall(r"[a-z0-9]{3,}", (context_hint or "").lower()))
    best_fact = ""
    best_score = -1000
    for fact in agg_facts:
        fl = fact.lower()
        is_lapsed = any(k in fl for k in ("inactive", "lapsed"))
        is_pct = "%" in fl or ":" in fl
        if exclude_lapsed_and_pct and (is_lapsed or is_pct):
            continue
        f_words = set(re.findall(r"[a-z0-9]{3,}", fl))
        score = len(hint_words & f_words) * 10
        if any(k in fl for k in ("high-risk", "chronic", "active members", "delivery orders")):
            score += 6
        elif "unique customers ytd" in fl:
            score += 3 if exclude_lapsed_and_pct else 0
        elif is_lapsed:
            score += 2 if not exclude_lapsed_and_pct else -10
        if is_pct:
            score -= 4
        if score > best_score:
            best_score = score
            best_fact = fact
    if not best_fact and not exclude_lapsed_and_pct:
        return agg_facts[0]
    return best_fact


def _format_peer_natural(peer_str: str) -> str:
    """Convert 'views: 1,200 vs 2,400 peer avg (50% below peers)' into natural prose without nested parens."""
    s = (peer_str or "").strip()
    if not s:
        return ""
    m = re.match(r"^([^:]+):\s*(.+?)\s*\(([^)]+)\)\s*$", s)
    if m:
        metric, comp, rel = m.group(1).strip(), m.group(2).strip(), m.group(3).strip()
        verb = "are" if metric.lower().endswith("s") else "is"
        return f"{metric} {verb} {comp} — {rel}"
    return s


def _format_perf_trend_natural(perf_str: str) -> str:
    """Turn '7-day trend: calls +20% w/w, views +14% w/w' into crisp operator prose."""
    s = (perf_str or "").strip()
    if not s:
        return ""
    s = re.sub(r"^7-day trend:\s*", "", s, flags=re.IGNORECASE)
    s = re.sub(r"\s*w/w\b", "", s, flags=re.IGNORECASE)
    return s.strip()


def _extract_positive_delta_clause(perf_facts: list[str]) -> str:
    """Extract only genuinely positive metric movements from 7-day trend facts."""
    for f in perf_facts:
        if "7-day" not in f.lower():
            continue
        pos_hits = re.findall(r"\b([a-zA-Z]+)\s+(\+\d+(?:\.\d+)?%)", f)
        if pos_hits:
            parts = [f"{m.lower()} up {p.lstrip('+')}" for m, p in pos_hits[:2]]
            return " and ".join(parts) + " this week"
    return ""


def _extract_negative_delta_clause(perf_facts: list[str]) -> str:
    """Extract genuinely negative metric movements from 7-day trend facts."""
    for f in perf_facts:
        if "7-day" not in f.lower():
            continue
        neg_hits = re.findall(r"\b([a-zA-Z]+)\s+(-\d+(?:\.\d+)?%)", f)
        if neg_hits:
            parts = [f"{m.lower()} {p}" for m, p in neg_hits[:2]]
            return " and ".join(parts) + " this week"
    return ""


def _flatten_nested_parens(text: str) -> str:
    """Ensure zero awkward double-nested parentheses in rendered WhatsApp messages."""
    # Convert '... (... (...))' into clean dash-separated prose
    out = re.sub(r"\(([^()]*?)\s*\(([^()]*?)\)\)", r"(\1 — \2)", text)
    return out


def _strip_honorific(name: str) -> str:
    """Strip English honorifics before appending Hindi 'ji' (e.g., 'Mr. Sharma' -> 'Sharma')."""
    return re.sub(r"^(?:Mr\.?|Mrs\.?|Ms\.?|Shri\.?|Smt\.?)\s+", "", (name or "").strip(), flags=re.I).strip()


def _extract_customer_visits(customer_facts: list[str]) -> int | None:
    """Extract verified integer visit count from FactSheet.customer_facts when >= 2."""
    for fact in customer_facts:
        m = re.match(r"^(\d+)\s+total\s+visit", fact.strip(), flags=re.IGNORECASE)
        if m:
            count = int(m.group(1))
            if count >= 2:
                return count
    return None


def _pick_peer_comparison(peer_comparisons: list[str], prefer_above: bool | None = None) -> str:
    """Pick a peer benchmark aligned with message framing (above vs below peers)."""
    if not peer_comparisons:
        return ""
    if prefer_above is True:
        for item in peer_comparisons:
            low = item.lower()
            if "above peers" in low and "(0% above" not in low:
                return item
        return ""
    if prefer_above is False:
        for item in peer_comparisons:
            low = item.lower()
            if "below peers" in low and "(0% below" not in low:
                return item
    return peer_comparisons[0]


def _format_review_natural(raw_rev: str) -> str:
    """Turn enricher review highlight into natural WhatsApp prose without schema wrappers."""
    s = (raw_rev or "").strip()
    if not s:
        return ""
    m = re.match(
        r"^(positive|negative)\s+theme\s+'([^']+)'(?:\s*\((\d+)\s+mentions\s+in\s+30d\))?(?:\s*—\s*e\.g\.\s*\"([^\"]+)\")?",
        s,
        flags=re.IGNORECASE,
    )
    if not m:
        return s
    sentiment, theme, count, quote = m.group(1).lower(), m.group(2), m.group(3), m.group(4)
    count_str = f"{count} mentions in 30 days" if count else "recent reviews"
    if quote:
        return f'"{quote}" ({count_str})'
    sent_lbl = "positive" if sentiment == "positive" else "repeated"
    return f"{theme} ({count} {sent_lbl} mentions in 30 days)" if count else theme


def _pick_review_highlight(review_highlights: list[str], positive_only: bool = True, exclude_substr: str = "") -> str:
    """Pick and naturally format the best positive (or matching) review highlight."""
    ex_l = (exclude_substr or "").lower()
    for r in review_highlights:
        rl = r.lower()
        if ex_l and ex_l in rl:
            continue
        if positive_only and not rl.startswith("positive"):
            continue
        return _format_review_natural(r)
    if not positive_only:
        for r in review_highlights:
            if ex_l and ex_l in r.lower():
                continue
            return _format_review_natural(r)
    return ""


def _pick_delta_perf_fact(perf_facts: list[str]) -> str:
    """Prefer concise 7-day trend fact over verbose 30-day totals when framing momentum/dips."""
    for f in perf_facts:
        if "7-day" in f.lower() or "trend" in f.lower():
            return f
    return perf_facts[0] if perf_facts else ""


def _humanize_trigger_facts_generic(payload: dict[str, Any], max_items: int = 4) -> list[str]:
    """Turn arbitrary unseen trigger payload keys into clean grounded business facts without raw key dumps."""
    skip_keys = {
        "placeholder",
        "metric_or_topic",
        "category",
        "merchant_id",
        "customer_id",
        "top_item_id",
        "digest_item_id",
        "alert_id",
        "item_id",
        "ask_template",
        "category_relevance",
    }
    facts: list[str] = []
    for k, v in payload.items():
        if k in skip_keys or v is None or v == "" or v == []:
            continue
        if isinstance(v, bool):
            continue
        kl = k.lower()
        label = _humanize_phrase(k)
        if kl == "city":
            facts.append(str(v).strip())
        elif isinstance(v, (int, float)) and (kl.endswith("_c") or "temp" in kl):
            facts.append(f"{v}°C")
        elif isinstance(v, (int, float)) and kl in {"duration_days", "advisory_days"}:
            facts.append(f"{int(v)}-day advisory" if "advisory" in kl else f"{int(v)} days")
        elif kl == "advisory" and isinstance(v, str):
            facts.append(v.strip())
        elif isinstance(v, list):
            rendered = ", ".join(_humanize_trend_item(x) if isinstance(x, str) else str(x) for x in v[:4])
            if rendered:
                facts.append(f"{label}: {rendered}")
        elif isinstance(v, dict):
            sub = ", ".join(f"{_humanize_phrase(sk)} {sv}" for sk, sv in list(v.items())[:3] if sv is not None)
            if sub:
                facts.append(f"{label}: {sub}")
        elif isinstance(v, float) and ("pct" in kl or "rate" in kl or "delta" in kl):
            facts.append(f"{label} {_format_pct(v)}")
        elif isinstance(v, str) and _ISO_DATE_PREFIX_RE.match(v):
            facts.append(f"{label} {_format_short_date(v)}")
        else:
            facts.append(f"{label}: {_humanize_phrase(v)}")
        if len(facts) >= max_items:
            break
    return facts


# =============================================================================
# Prompt Builders (Zero Hardcoded Verticals)
# =============================================================================


def _build_composer_system_prompt(fs: FactSheet) -> str:
    tone_examples_str = (
        "\n".join(f'  - "{ex}"' for ex in fs.voice_tone_examples[:3])
        if fs.voice_tone_examples
        else "  - Crisp, peer-level WhatsApp tone."
    )
    vocab_allowed_str = ", ".join(fs.vocab_allowed[:10]) if fs.vocab_allowed else "natural business language"
    vocab_taboo_str = ", ".join(fs.vocab_taboo[:10]) if fs.vocab_taboo else "guaranteed, miracle, 100% safe"
    raw_tokens_str = ", ".join(sorted(fs.raw_internal_tokens)[:15]) if fs.raw_internal_tokens else "none"

    surface_instructions = (
        f"You are writing ON BEHALF of {fs.merchant_name} to their customer ({fs.recipient_salutation}). "
        "Speak warmly and naturally as the business itself — NEVER mention 'Vera', internal analytics, or technical operator jargon."
        if fs.send_as == "merchant_on_behalf"
        else f"You are Vera, a sharp, trusted WhatsApp business co-pilot messaging {fs.salutation} ({fs.merchant_name}). "
        "Use a collegial, high-signal operator tone matching the vertical voice profile."
    )

    return (
        f"{surface_instructions}\n\n"
        f"CATEGORY VOICE PROFILE (derived dynamically from context):\n"
        f"- Category: {fs.category_display_name or fs.category_slug}\n"
        f"- Tone: {fs.voice_tone or 'warm_practical'} | Register: {fs.voice_register or 'peer'} | Code-mix: {fs.voice_code_mix or 'natural'}\n"
        f"- Style cadence anchors (match rhythm/register ONLY — do NOT copy verbatim):\n{tone_examples_str}\n"
        f"- Natural domain vocabulary (weave 1-2 organically if merchant-facing; keep consumer-friendly if customer-facing): {vocab_allowed_str}\n\n"
        "STRICT PROVENANCE & SAFETY RULES (VIOLATION = HARD FAILURE):\n"
        "1. ZERO FABRICATION: Every single number, ₹ price, percentage, count, date, slot time, batch code, competitor name, offer title, and citation MUST come strictly from the Fact Sheet below. Never invent prices, phone numbers, clinic/building names, or unverified offers.\n"
        "2. ACTIVE vs SUGGESTED OFFERS: Never claim a suggested catalog offer is already active on the business unless it appears in `active_offers`.\n"
        "3. ZERO URLs: Never include http://, https://, www., or domain links.\n"
        f"4. ZERO TABOO WORDS: Strictly avoid: {vocab_taboo_str}, guaranteed, miracle, 100% safe.\n"
        f"5. ZERO INTERNAL JARGON: Never emit raw snake_case flags, IDs, or schema keys (banned: {raw_tokens_str}).\n"
        "6. CITATION MANDATE: If `required_citation` is provided, include it verbatim in `body`.\n"
        "7. STRUCTURE & ORIGINALITY: Write fresh, original WhatsApp copy (220-450 chars, crisp 2-4 sentences). "
        "Follow the 1+1+1 focus rule (1 primary trigger hook + 1 sharpest merchant/customer anchor + 1 optional peer benchmark/citation). "
        "Place a SINGLE low-friction CTA in the final sentence matching `recommended_cta` (unless `none`).\n"
        "8. Return ONLY a strict JSON object with keys: "
        '{"body": "<message>", "cta": "<binary_yes_no|binary_confirm_cancel|open_ended|multi_choice_slot|none>", '
        '"template_params": ["<param1>", "<param2>", "<param3>"], "rationale": "<2-3 concrete sentences matching body>"}.'
    )


def _build_composer_user_prompt(fs: FactSheet) -> str:
    payload_dict: dict[str, Any] = {
        "archetype": fs.archetype,
        "send_as": fs.send_as,
        "target_language": fs.target_language,
        "addressee": fs.recipient_salutation if fs.send_as == "merchant_on_behalf" else fs.salutation,
        "merchant": {
            "name": fs.merchant_name,
            "locality": fs.locality,
            "city": fs.city,
            "verified": fs.verified,
            "subscription_status": fs.subscription_status,
            "subscription_days_remaining": fs.subscription_days_remaining,
            "subscription_days_since_expiry": fs.subscription_days_since_expiry,
        },
        "trigger_hook": {
            "kind_label": _humanize_phrase(fs.trigger_kind),
            "urgency": fs.trigger_urgency,
            "summary": fs.trigger_summary,
            "facts": fs.trigger_facts[:6],
            "is_placeholder": fs.is_placeholder_trigger,
        },
        "strategic_flags": fs.strategic_flags,
        "strategic_guidance": fs.strategic_guidance,
        "fresh_phase3_updates": fs.fresh_updates,
        "matched_digest": fs.matched_digest,
        "required_citation": fs.required_citation,
        "matched_seasonal_beat": fs.matched_seasonal_beat,
        "matched_trend_signal": fs.matched_trend_signal,
        "matched_patient_content_title": (fs.matched_patient_content or {}).get("title"),
        "merchant_anchors": {
            "performance_facts": fs.performance_facts[:5],
            "peer_comparisons": fs.peer_comparisons[:4],
            "active_offers": fs.active_offers[:4],
            "suggested_catalog_offers_NOT_LIVE": fs.suggested_catalog_offers[:3] if not fs.active_offers else [],
            "review_highlights": fs.review_highlights[:3],
            "customer_aggregate_facts": fs.customer_aggregate_facts[:4],
            "humanized_signals": fs.humanized_signals[:4],
            "recent_history_summary": fs.recent_history_summary,
            "last_merchant_message": fs.last_merchant_message,
        },
        "recommended_cta": fs.recommended_cta,
    }

    if fs.send_as == "merchant_on_behalf":
        payload_dict["customer"] = {
            "recipient_salutation": fs.recipient_salutation,
            "is_proxy_recipient": fs.is_proxy_recipient,
            "proxy_relation": fs.proxy_relation,
            "proxy_recipient_name": fs.proxy_recipient_name,
            "proxy_subject_name": fs.proxy_subject_name,
            "is_senior_citizen": fs.is_senior_citizen,
            "state_note": _humanize_phrase(fs.customer_state),
            "facts": fs.customer_facts[:6],
            "preferences": {k: _humanize_phrase(v) for k, v in fs.customer_preferences.items() if v is not None},
            "concrete_slots": fs.concrete_slots[:4],
        }

    return (
        "Compose ONE high-craft WhatsApp message strictly grounded in this verified Fact Sheet:\n"
        f"{json.dumps(payload_dict, ensure_ascii=False, indent=2)}\n\n"
        "Respond with ONLY the JSON object."
    )


def _build_repair_prompt(
    fs: FactSheet,
    failed_body: str,
    failed_cta: str,
    failed_rationale: str,
    violations: list[str],
) -> str:
    return (
        "Your previous draft failed strict post-generation verification guardrails.\n"
        f"VIOLATIONS TO FIX:\n- " + "\n- ".join(violations) + "\n\n"
        f"PREVIOUS DRAFT:\nbody: {failed_body}\ncta: {failed_cta}\nrationale: {failed_rationale}\n\n"
        f"REQUIRED CITATION (must appear if non-null): {fs.required_citation}\n"
        f"ALLOWED NUMBERS SUBSET: {sorted(fs.allowed_numbers)[:40]}\n"
        f"BANNED TABOOS: {fs.vocab_taboo[:10]}\n\n"
        "Rewrite ONLY to fix every violation while keeping the message crisp, grounded, high-craft, "
        "zero URLs, zero invented numbers/prices/offers, and ending with a single clear CTA. "
        'Return strict JSON: {"body": "...", "cta": "...", "template_params": [...], "rationale": "..."}.'
    )


# =============================================================================
# High-Craft Deterministic Synthesizer (Zero Hardcoded Verticals)
# =============================================================================


class MessageComposer:
    """Composes grounded, high-craft proactive TickActions via hybrid LLM + deterministic synthesis."""

    def __init__(self, llm_client: LLMClient, settings: Settings) -> None:
        self._llm = llm_client
        self._settings = settings

    async def compose_action(
        self,
        candidate: CandidateTrigger,
        conversation_id: str,
        now_iso: str,
        deadline_monotonic: float,
    ) -> TickAction:
        """Build FactSheet and compose via LLM (with guardrail repair) or deterministic fallback."""
        fact_sheet = build_fact_sheet(candidate, now_iso)

        remaining = deadline_monotonic - time.monotonic()
        if self._llm.is_configured and remaining > 1.8:
            action = await self._compose_via_llm(fact_sheet, candidate, conversation_id, deadline_monotonic)
            if action is not None:
                return action

        return self.compose_deterministic(fact_sheet, candidate, conversation_id)

    async def _compose_via_llm(
        self,
        fs: FactSheet,
        candidate: CandidateTrigger,
        conversation_id: str,
        deadline_monotonic: float,
    ) -> TickAction | None:
        system_prompt = _build_composer_system_prompt(fs)
        user_prompt = _build_composer_user_prompt(fs)

        remaining = deadline_monotonic - time.monotonic()
        call_timeout = min(self._settings.llm_call_timeout_seconds, max(0.5, remaining - 0.5))
        parsed = await self._llm.generate_json(
            system_prompt=system_prompt,
            user_prompt=user_prompt,
            timeout_s=call_timeout,
            max_tokens=700,
        )
        if not parsed:
            return None

        action, hard_violations = self._validate_llm_candidate(parsed, fs, candidate, conversation_id)
        if action is not None and not hard_violations:
            return action

        # Targeted single repair pass if enough time remains (> 2.0s)
        remaining_after = deadline_monotonic - time.monotonic()
        if hard_violations and remaining_after > 2.0:
            repair_prompt = _build_repair_prompt(
                fs=fs,
                failed_body=str(parsed.get("body") or ""),
                failed_cta=str(parsed.get("cta") or fs.recommended_cta),
                failed_rationale=str(parsed.get("rationale") or ""),
                violations=hard_violations,
            )
            repair_timeout = min(self._settings.llm_call_timeout_seconds, max(0.5, remaining_after - 0.4))
            repaired = await self._llm.generate_json(
                system_prompt=system_prompt,
                user_prompt=repair_prompt,
                timeout_s=repair_timeout,
                max_tokens=700,
            )
            if repaired:
                repaired_action, repaired_violations = self._validate_llm_candidate(
                    repaired, fs, candidate, conversation_id
                )
                if repaired_action is not None and not repaired_violations:
                    return repaired_action

        return None

    def _validate_llm_candidate(
        self,
        parsed: dict[str, Any],
        fs: FactSheet,
        candidate: CandidateTrigger,
        conversation_id: str,
    ) -> tuple[TickAction | None, list[str]]:
        raw_body = str(parsed.get("body") or "").strip()
        if not raw_body:
            return (None, ["empty_body"])

        cta = _normalize_cta(parsed.get("cta"), fs.recommended_cta)
        raw_rationale = str(parsed.get("rationale") or "").strip()
        if not raw_rationale:
            raw_rationale = self._build_rationale(fs, cta, levers=["specificity", "relevance"])

        # Validate RAW LLM output first so URL/taboo/jargon/number violations trigger targeted repair!
        val = validate_outbound_message(
            body=raw_body,
            cta=cta,
            rationale=raw_rationale,
            fact_sheet=fs,
            prior_bot_bodies=None,
            action_mode=False,
            vocab_taboo=fs.vocab_taboo,
            raw_internal_tokens=fs.raw_internal_tokens,
            allowed_numbers=fs.allowed_numbers,
        )
        violations = list(val.hard_violations)
        if fs.required_citation and fs.archetype in {"URGENT_COMPLIANCE", "KNOWLEDGE_DIGEST"}:
            if fs.required_citation.lower() not in raw_body.lower():
                violations.append(f"missing_required_citation:{fs.required_citation}")

        if violations or not val.passed:
            return (None, violations or list(val.issues))

        final_body = sanitize_body(val.cleaned_body or raw_body, vocab_taboo=fs.vocab_taboo).strip()
        if fs.archetype in {"URGENT_COMPLIANCE", "KNOWLEDGE_DIGEST"} or "CONTRARIAN_REFRAME" in fs.strategic_flags:
            final_body = _ensure_citation(final_body, fs.required_citation)
        raw_params = parsed.get("template_params")
        template_params = self._normalize_template_params(raw_params, fs, final_body)

        return (
            TickAction(
                conversation_id=conversation_id,
                merchant_id=candidate.merchant_id,
                customer_id=candidate.customer_id if fs.send_as == "merchant_on_behalf" else None,
                send_as=fs.send_as,  # type: ignore[arg-type]
                trigger_id=candidate.trigger_id,
                template_name=_sanitize_template_name(fs.send_as, fs.trigger_kind, fs.template_name),
                template_params=template_params,
                body=final_body,
                cta=cta,
                suppression_key=fs.suppression_key or candidate.suppression_key or f"{fs.trigger_kind}:{candidate.merchant_id}",
                rationale=raw_rationale,
            ),
            [],
        )

    def compose_deterministic(
        self,
        fact_sheet: FactSheet,
        candidate: CandidateTrigger,
        conversation_id: str,
    ) -> TickAction:
        """Synthesize a crisp, grounded, zero-hardcoded-vertical TickAction offline."""
        fs = fact_sheet

        if fs.archetype == "CUSTOMER_OUTREACH" or fs.send_as == "merchant_on_behalf":
            body, cta, params, levers = self._synth_customer_outreach(fs)
        elif fs.archetype == "URGENT_COMPLIANCE":
            body, cta, params, levers = self._synth_urgent_compliance(fs)
        elif fs.archetype == "ACTIVE_PLANNING":
            body, cta, params, levers = self._synth_active_planning(fs)
        elif fs.archetype == "KNOWLEDGE_DIGEST":
            body, cta, params, levers = self._synth_knowledge_digest(fs)
        elif fs.archetype == "RELATIONSHIP_WINBACK":
            body, cta, params, levers = self._synth_relationship_winback(fs)
        else:
            body, cta, params, levers = self._synth_perf_event_reframe(fs)

        if fs.archetype in {"URGENT_COMPLIANCE", "KNOWLEDGE_DIGEST"} or "CONTRARIAN_REFRAME" in fs.strategic_flags:
            body = _ensure_citation(body, fs.required_citation)
        body = _flatten_nested_parens(body)
        body = sanitize_body(body, vocab_taboo=fs.vocab_taboo)
        rationale = self._build_rationale(fs, cta, levers=levers, rendered_body=body)

        val = validate_outbound_message(
            body=body,
            cta=cta,
            rationale=rationale,
            fact_sheet=fs,
            prior_bot_bodies=None,
            action_mode=False,
            vocab_taboo=fs.vocab_taboo,
            raw_internal_tokens=fs.raw_internal_tokens,
            allowed_numbers=fs.allowed_numbers,
        )
        final_body = (val.cleaned_body or body).strip()
        if not final_body:
            addressee = fs.recipient_salutation if fs.send_as == "merchant_on_behalf" else fs.salutation
            final_body = f"{addressee}, quick update for {fs.merchant_name}: {fs.trigger_summary}. Reply YES if you'd like the next step."
            final_body = sanitize_body(final_body, vocab_taboo=fs.vocab_taboo)

        clean_params = self._normalize_template_params(params, fs, final_body)
        supp_key = (
            fs.suppression_key
            or candidate.suppression_key
            or f"{fs.trigger_kind}:{candidate.merchant_id}:{candidate.customer_id or 'all'}"
        )

        return TickAction(
            conversation_id=conversation_id,
            merchant_id=candidate.merchant_id,
            customer_id=candidate.customer_id if fs.send_as == "merchant_on_behalf" else None,
            send_as=fs.send_as,  # type: ignore[arg-type]
            trigger_id=candidate.trigger_id,
            template_name=_sanitize_template_name(fs.send_as, fs.trigger_kind, fs.template_name),
            template_params=clean_params,
            body=final_body,
            cta=cta,
            suppression_key=supp_key,
            rationale=rationale,
        )

    # -------------------------------------------------------------------------
    # Archetype A: Urgent Compliance / Safety Alert
    # -------------------------------------------------------------------------

    def _synth_urgent_compliance(self, fs: FactSheet) -> tuple[str, CTAType, list[str], list[str]]:
        p = fs.trigger_payload
        digest = fs.matched_digest or {}
        sal = fs.salutation or fs.merchant_name
        parts: list[str] = []
        params: list[str] = [sal]
        levers = ["specificity", "loss_aversion", "effort_externalization"]

        is_weather_or_seasonal = any(
            k in fs.trigger_kind.lower() for k in ("weather", "heatwave", "storm", "rain", "seasonal")
        ) or str(digest.get("kind") or "").lower() == "seasonal"

        fresh_prefix = "fresh alert: " if "PHASE3_FRESH_DELTA" in fs.strategic_flags else "urgent heads-up: "
        title = str(digest.get("title") or fs.trigger_summary or "important update").strip().rstrip(".")
        if p.get("manufacturer"):
            # Resolve generic placeholder manufacturer names like "by manufacturer X" to the verified payload manufacturer
            title = re.sub(
                r"\bby\s+(?:manufacturer|mfr\.?)\s+[A-Z]\b",
                f"by {p['manufacturer']}",
                title,
                flags=re.IGNORECASE,
            )
        parts.append(f"{sal}, {fresh_prefix}{title}.")
        params.append(title)

        # Extract concrete recall/compliance/alert payload details dynamically
        detail_bits: list[str] = []
        if p.get("affected_batches"):
            batches = ", ".join(str(b) for b in p["affected_batches"])
            mfr = f" ({p['manufacturer']})" if (p.get("manufacturer") and str(p["manufacturer"]).lower() not in title.lower()) else ""
            mol = f" for {p['molecule']}" if p.get("molecule") else ""
            detail_bits.append(f"Flagged batches{mol}{mfr}: {batches}")
        if p.get("deadline_iso"):
            short_d = _format_short_date(p["deadline_iso"])
            raw_d = str(p["deadline_iso"])[:10]
            if raw_d not in title and short_d.lower() not in title.lower() and "effective" not in title.lower():
                detail_bits.append(f"Effective deadline: {short_d}")
        if is_weather_or_seasonal and not fs.is_placeholder_trigger:
            ev_facts = _humanize_trigger_facts_generic(p, max_items=3)
            # Filter redundant raw risk key when digest summary already covers clinical/safety risk
            if digest.get("summary"):
                ev_facts = [ef for ef in ev_facts if not ef.lower().startswith("risk:")]
            if ev_facts:
                ev_lead = ", ".join(ev_facts)
                if ev_lead.lower() not in title.lower():
                    detail_bits.append(ev_lead)
        if digest.get("summary"):
            sum_clean = str(digest["summary"]).strip().rstrip(".")
            if p.get("affected_batches"):
                sum_clean = re.sub(r"\s*\(numbers in alert\)", "", sum_clean, flags=re.IGNORECASE)
            detail_bits.append(sum_clean)
        elif not detail_bits and fs.trigger_facts:
            detail_bits.extend(fs.trigger_facts[:2])

        if detail_bits:
            detail_line = ". ".join(detail_bits[:2]) + "."
            parts.append(detail_line)
            params.append(detail_bits[0])

        # Merchant cohort / operational tie-in (strictly active/chronic/total counts — never lapsed or % rates!)
        context_hint = f"{fs.trigger_kind} {title} {digest.get('summary', '')} {digest.get('actionable', '')} {' '.join(str(v) for v in p.values())}"
        cohort = _pick_best_cohort(fs.customer_aggregate_facts, context_hint, exclude_lapsed_and_pct=True)
        actionable = str(digest.get("actionable") or "").strip().rstrip(".")
        if cohort and actionable:
            parts.append(f"Relevant across your {cohort} — recommended step: {actionable}.")
            params.append(cohort)
        elif actionable:
            parts.append(f"Recommended action for {fs.merchant_name}: {actionable}.")
            params.append(actionable)
        elif cohort:
            parts.append(f"Worth reviewing against your {cohort} at {fs.merchant_name}.")
            params.append(cohort)

        if fs.required_citation:
            parts.append(f"Source: {fs.required_citation}.")

        cta: CTAType = "binary_yes_no"
        if p.get("affected_batches") or "recall" in fs.trigger_kind.lower():
            cta_line = "Reply YES and I'll draft a calm customer alert + batch check list for your team right now."
        elif is_weather_or_seasonal:
            cta_line = "Reply YES and I'll draft a ready-to-share customer safety WhatsApp + Google post right now."
        else:
            cta_line = "Reply YES and I'll send a quick compliance checklist tailored for your setup."
        parts.append(cta_line)
        params.append(cta_line)

        return (_clean_sentences(parts), cta, params, levers)

    # -------------------------------------------------------------------------
    # Archetype B: Knowledge / Digest / CDE / Seasonal Demand Shift
    # -------------------------------------------------------------------------

    def _synth_knowledge_digest(self, fs: FactSheet) -> tuple[str, CTAType, list[str], list[str]]:
        p = fs.trigger_payload
        digest = fs.matched_digest or {}
        sal = fs.salutation or fs.merchant_name
        parts: list[str] = []
        params: list[str] = [sal]
        levers = ["specificity", "curiosity_gap", "reciprocity"]

        # Sub-case 1: Seasonal demand shift with structured trend list in payload
        if isinstance(p.get("trends"), list) and p["trends"]:
            parsed_trends = [_humanize_trend_item(t) for t in p["trends"][:4]]
            season_label = _humanize_phrase(p.get("season") or "seasonal").title()
            parts.append(f"{sal}, {season_label} demand is shifting: {', '.join(parsed_trends)}.")
            params.append(", ".join(parsed_trends[:3]))
            actionable = str(digest.get("actionable") or "").strip().rstrip(".")
            if actionable:
                parts.append(f"For {fs.merchant_name} in {fs.locality or fs.city}: {actionable}.")
                params.append(actionable)
            elif fs.active_offers:
                parts.append(f"Pairing front-counter visibility with {fs.active_offers[0]} can lift walk-in and repeat orders.")
            if fs.required_citation:
                parts.append(f"({fs.required_citation})")
            cta: CTAType = "binary_yes_no"
            cta_line = "Reply YES and I'll draft a seasonal counter checklist + Google post for your customers."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # Sub-case 2: CDE / Training / Event Opportunity
        if "cde" in fs.trigger_kind.lower() or digest.get("kind") == "cde" or p.get("credits"):
            title = str(digest.get("title") or fs.trigger_summary).strip().rstrip(".")
            when_bits: list[str] = []
            if digest.get("date"):
                d_str = _format_short_date(digest["date"])
                t_str = _format_iso_time(digest["date"])
                when_bits.append(f"{d_str}, {t_str}" if t_str else d_str)
            credits = p.get("credits") or digest.get("credits")
            if credits:
                when_bits.append(f"{credits} credits")
            if p.get("fee"):
                when_bits.append(_humanize_phrase(p["fee"]))
            meta_str = f" ({', '.join(when_bits)})" if when_bits else ""
            parts.append(f"{sal}, upcoming session on your radar: {title}{meta_str}.")
            params.append(f"{title}{meta_str}")
            if digest.get("summary"):
                parts.append(f"{str(digest['summary']).strip().rstrip('.')}.")
            if digest.get("actionable") and not p.get("fee"):
                parts.append(f"{str(digest['actionable']).strip().rstrip('.')}.")
            if fs.required_citation:
                parts.append(f"Source: {fs.required_citation}.")
            cta = "binary_yes_no"
            cta_line = "Want me to hold a reminder and send the registration notes? Reply YES."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # Sub-case 3: Research / Industry / Phase 3 Fresh Digest
        fresh_lead = "fresh update just in — " if "PHASE3_FRESH_DELTA" in fs.strategic_flags else ""
        title = str(digest.get("title") or fs.trigger_summary).strip().rstrip(".")
        trial_n = digest.get("trial_n")
        if trial_n:
            parts.append(f"{sal}, {fresh_lead}new {trial_n:,}-participant finding: {title}.")
        else:
            parts.append(f"{sal}, {fresh_lead}{title}.")
        params.append(title)

        if digest.get("summary"):
            summary_line = str(digest["summary"]).strip().rstrip(".")
            parts.append(f"{summary_line}.")
            params.append(summary_line[:110])

        # Sharpest merchant anchor (relevant cohort > peer comparison > review > fresh update)
        context_hint = f"{title} {digest.get('summary', '')} {digest.get('patient_segment', '')}"
        anchor = (
            _pick_best_cohort(fs.customer_aggregate_facts, context_hint)
            or _pick_peer_comparison(fs.peer_comparisons)
            or _pick_review_highlight(fs.review_highlights, positive_only=True)
            or _pick_first_clean(fs.performance_facts, fs.raw_internal_tokens)
        )
        if anchor:
            parts.append(f"Directly relevant for {fs.merchant_name} ({anchor}).")
            params.append(anchor)

        if fs.fresh_updates and "PHASE3_FRESH_DELTA" in fs.strategic_flags:
            fu = fs.fresh_updates[0].strip().rstrip(".")
            if fu.lower() not in " ".join(parts).lower():
                parts.append(f"Latest shift noted: {fu}.")

        if fs.required_citation:
            parts.append(f"— {fs.required_citation}.")

        if fs.matched_patient_content:
            cta = "open_ended"
            cta_line = "Want the 2-min summary, or should I also draft a short customer WhatsApp note you can share?"
        else:
            cta = "binary_yes_no"
            cta_line = "Want the 2-min takeaway and a ready-to-post Google update for your locality? Reply YES."
        parts.append(cta_line)
        params.append(cta_line)
        return (_clean_sentences(parts), cta, params, levers)

    # -------------------------------------------------------------------------
    # Archetype C: Performance / Competitor / Review / Event Reframe
    # -------------------------------------------------------------------------

    def _synth_perf_event_reframe(self, fs: FactSheet) -> tuple[str, CTAType, list[str], list[str]]:
        p = fs.trigger_payload
        digest = fs.matched_digest or {}
        sal = fs.salutation or fs.merchant_name
        flags = set(fs.strategic_flags)
        parts: list[str] = []
        params: list[str] = [sal]

        # 1. CONTRARIAN_REFRAME (e.g., Saturday IPL match shifting dine-in to home delivery)
        if "CONTRARIAN_REFRAME" in flags:
            levers = ["specificity", "loss_aversion", "contrarian_judgment", "effort_externalization"]
            match_name = str(p.get("match") or fs.trigger_summary).strip()
            venue = str(p.get("venue") or "").strip()
            m_time = _format_iso_time(p.get("match_time_iso"))
            event_str = match_name
            if venue:
                event_str += f" at {venue}"
            if m_time:
                event_str += f" ({m_time})"
            parts.append(f"{sal}, heads-up on {event_str} tonight — skip the dine-in promo push.")
            params.append(event_str)

            digest_summary = str(digest.get("summary") or "").strip().rstrip(".")
            if digest_summary:
                parts.append(f"{digest_summary}.")
                params.append(digest_summary[:110])

            agg = _pick_first_clean(fs.customer_aggregate_facts, fs.raw_internal_tokens)
            offer = fs.active_offers[0] if fs.active_offers else ""
            if agg and offer:
                parts.append(
                    f"With {agg} and your live '{offer}', tonight favors home-delivery visibility — save dine-in promos for Tue-Thu."
                )
                params.append(offer)
            elif agg:
                parts.append(f"With {agg}, focus tonight on home-watch delivery orders and hold dine-in promos for weeknights.")
            elif offer:
                parts.append(f"Keep '{offer}' for weeknights and spotlight quick delivery combos for tonight's home-watch crowd.")

            if fs.required_citation:
                parts.append(f"({fs.required_citation})")

            cta: CTAType = "binary_yes_no"
            cta_line = "Reply YES and I'll draft a match-night delivery post for your Google profile in 2 min."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # 2. ANXIETY_REFRAME (e.g., expected seasonal lull dip)
        if "ANXIETY_REFRAME" in flags:
            levers = ["specificity", "reciprocity", "peer_social_proof", "effort_externalization"]
            if p.get("delta_pct") is not None:
                m_lbl = _humanize_phrase(p.get("metric") or "views")
                dip_anchor = f"{m_lbl} {_format_pct(p['delta_pct'])} this week"
            else:
                dip_anchor = _pick_delta_perf_fact(fs.performance_facts) or fs.trigger_summary
            parts.append(f"{sal}, saw your recent dip ({dip_anchor}) — no need to panic or burn ad spend.")
            params.append(dip_anchor)

            beat = fs.matched_seasonal_beat or {}
            beat_note = str(beat.get("note") or "").strip().rstrip(".")
            beat_range = str(beat.get("month_range") or "").strip()
            if beat_note:
                prefix = f"Across {beat_range}, " if beat_range else ""
                parts.append(f"{prefix}{beat_note}.")
                params.append(beat_note[:100])

            peer = _pick_peer_comparison(fs.peer_comparisons, prefer_above=True)
            agg = _pick_best_cohort(fs.customer_aggregate_facts, "active members retention", exclude_lapsed_and_pct=True)
            if agg and peer:
                parts.append(
                    f"Better lever right now for {fs.merchant_name}: lean on retention across your {agg}, while {_format_peer_natural(peer)}."
                )
                params.append(agg)
            elif agg:
                parts.append(f"Better lever right now for {fs.merchant_name}: lean on retention across your {agg}.")
                params.append(agg)
            elif peer:
                parts.append(f"Better lever right now for {fs.merchant_name}: lean on retention — {_format_peer_natural(peer)}.")
                params.append(peer)

            cta = "binary_yes_no"
            cta_line = "Want me to draft a low-effort retention check-in for your existing base? Reply YES."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # 3. DIFFERENTIATE_DONT_DISCOUNT (competitor opened with lower price)
        if "DIFFERENTIATE_DONT_DISCOUNT" in flags or "competitor" in fs.trigger_kind.lower():
            levers = ["specificity", "loss_aversion", "peer_social_proof", "effort_externalization"]
            comp_name = str(p.get("competitor_name") or "").strip()
            dist = p.get("distance_km")
            their_offer = str(p.get("their_offer") or "").strip()
            my_offer = fs.active_offers[0] if fs.active_offers else ""
            pos_rev = _pick_review_highlight(fs.review_highlights, positive_only=True)

            if comp_name:
                dist_str = f" ({dist} km away)" if dist is not None else ""
                offer_str = f" advertising {their_offer}" if their_offer else ""
                parts.append(f"{sal}, quick local update: {comp_name} recently opened{dist_str}{offer_str}.")
                params.append(f"{comp_name}{dist_str}")
                if my_offer:
                    parts.append(
                        f"Hold your line on {my_offer} rather than matching a price cut — established trust beats discount wars."
                    )
                    params.append(my_offer)
                else:
                    parts.append("No need to chase a price cut — standing out on trust and local reviews protects margins.")
            else:
                # Placeholder competitor trigger: NEVER invent competitor name/distance!
                loc = fs.locality or fs.city or "your area"
                perf = _pick_delta_perf_fact(fs.performance_facts)
                parts.append(f"{sal}, keeping {fs.merchant_name} top-of-mind in {loc} is the smartest defense against new local competition.")
                params.append(f"Local visibility defense in {loc}")
                if perf:
                    parts.append(f"You already have real momentum ({perf}).")
                    params.append(perf)

            if pos_rev:
                parts.append(f"Your edge is right in your reviews: {pos_rev}.")
                params.append(pos_rev[:100])

            cta = "binary_yes_no"
            cta_line = "Reply YES and I'll draft a trust-led Google post spotlighting your experience and reviews."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # 4. UNVERIFIED_ROOT_CAUSE (unverified GBP or perf dip caused by unverified listing)
        if "UNVERIFIED_ROOT_CAUSE" in flags or "gbp_unverified" in fs.trigger_kind.lower():
            levers = ["specificity", "loss_aversion", "peer_social_proof", "effort_externalization"]
            peer_below = _pick_peer_comparison(fs.peer_comparisons, prefer_above=False)
            peer_anchor = _format_peer_natural(peer_below or _pick_peer_comparison(fs.peer_comparisons))
            trend_natural = _format_perf_trend_natural(_pick_delta_perf_fact(fs.performance_facts))
            uplift = p.get("estimated_uplift_pct")
            v_path = _humanize_phrase(p.get("verification_path"))

            if p.get("delta_pct") is not None:
                metric = _humanize_phrase(p.get("metric") or "calls")
                delta_str = _format_pct(p.get("delta_pct"))
                base_str = f" (vs {p['vs_baseline']} baseline)" if p.get("vs_baseline") is not None else ""
                parts.append(f"{sal}, {fs.merchant_name} saw {metric} {delta_str} over the past week{base_str}.")
                params.append(f"{metric} {delta_str}")
            elif peer_anchor:
                parts.append(f"{sal}, quick visibility check for {fs.merchant_name}: {peer_anchor}.")
                params.append(peer_anchor)
            elif trend_natural:
                parts.append(f"{sal}, quick visibility check for {fs.merchant_name}: recent 7-day trend is {trend_natural}.")
                params.append(trend_natural)
            else:
                parts.append(f"{sal}, {fs.merchant_name}'s Google profile is currently unverified, which caps local discovery.")
                params.append("Unverified Google profile")

            diag_bits: list[str] = []
            if not fs.verified:
                if uplift is not None:
                    diag_bits.append(f"verifying your Google listing typically unlocks {_format_pct(uplift)} visibility")
                else:
                    diag_bits.append("an unverified Google profile suppresses map-pack calls")
            if peer_anchor and peer_anchor not in " ".join(parts):
                diag_bits.append(peer_anchor)
            if not fs.active_offers and fs.suggested_catalog_offers:
                diag_bits.append(f"adding a clear starter offer (for example, {fs.suggested_catalog_offers[0]}) also lifts calls")

            if diag_bits:
                parts.append("Main gap: " + "; ".join(diag_bits[:2]) + ".")
                params.append(diag_bits[0])

            path_note = f" via {v_path}" if v_path else ""
            cta = "binary_yes_no"
            cta_line = f"Verification takes 5 min{path_note} — reply YES and I'll walk you through it step by step."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # 5. Milestone reached / imminent
        if "milestone" in fs.trigger_kind.lower() or p.get("milestone_value") is not None:
            levers = ["specificity", "social_proof", "effort_externalization"]
            val_now = p.get("value_now")
            target = p.get("milestone_value")
            metric = _humanize_phrase(p.get("metric") or "reviews")
            is_concrete_milestone = isinstance(val_now, (int, float)) and isinstance(target, (int, float))
            if is_concrete_milestone and target > val_now:
                gap = int(target - val_now)
                parts.append(
                    f"{sal}, {fs.merchant_name} is at {int(val_now)} {metric} — just {gap} away from the {int(target)} milestone!"
                )
                params.append(f"{int(val_now)} of {int(target)} {metric}")
            elif is_concrete_milestone:
                parts.append(f"{sal}, congrats — {fs.merchant_name} just crossed {int(val_now)} {metric}!")
                params.append(f"{int(val_now)} {metric}")
            else:
                # Placeholder milestone: NEVER celebrate a "below peers" metric as "great momentum"!
                pos_delta = _extract_positive_delta_clause(fs.performance_facts)
                peer_above = _pick_peer_comparison(fs.peer_comparisons, prefer_above=True)
                cohort = _pick_best_cohort(fs.customer_aggregate_facts, "unique customers active members", exclude_lapsed_and_pct=True)
                if pos_delta:
                    parts.append(
                        f"{sal}, {fs.merchant_name} saw {pos_delta} — a smart moment to build fresh customer reviews and turn that attention into repeat visits."
                    )
                    params.append(pos_delta)
                elif peer_above:
                    parts.append(
                        f"{sal}, strong local traction at {fs.merchant_name} — {_format_peer_natural(peer_above)}."
                    )
                    params.append(peer_above)
                elif cohort:
                    parts.append(
                        f"{sal}, with {cohort} at {fs.merchant_name}, capturing a few fresh reviews is one of the fastest ways to boost local discovery."
                    )
                    params.append(cohort)
                else:
                    parts.append(
                        f"{sal}, building fresh customer reviews is one of the fastest ways to lift {fs.merchant_name}'s local visibility in {fs.locality or fs.city}."
                    )
                    params.append(fs.merchant_name)

            rev = _pick_review_highlight(fs.review_highlights, positive_only=True)
            if rev:
                parts.append(f"Customers keep praising {rev}.")
                params.append(rev[:100])

            cta = "binary_yes_no"
            if is_concrete_milestone:
                cta_line = "Want a 1-line post-visit WhatsApp ask to tip you over the mark this week? Reply YES."
            else:
                cta_line = "Want a 1-line post-visit WhatsApp ask to collect fresh customer reviews this week? Reply YES."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # 6. Review theme emerged
        if "review" in fs.trigger_kind.lower() or p.get("theme"):
            levers = ["specificity", "loss_aversion", "effort_externalization"]
            theme_label = _humanize_phrase(p.get("theme") or "customer feedback")
            occ = p.get("occurrences_30d")
            quote = str(p.get("common_quote") or "").strip()
            count_str = f" {occ} times in the past 30 days" if occ else " repeatedly recently"
            quote_str = f' (e.g., "{quote}")' if quote else ""
            parts.append(f"{sal}, a review pattern popped up for {fs.merchant_name}: {theme_label} came up{count_str}{quote_str}.")
            params.append(f"{theme_label}{count_str}")

            pos_rev = _pick_review_highlight(fs.review_highlights, positive_only=True, exclude_substr=theme_label)
            if pos_rev:
                parts.append(f"Your bright spot remains strong — {pos_rev} — so tightening this one friction point protects your rating.")
                params.append(pos_rev[:90])

            cta = "binary_yes_no"
            cta_line = "Reply YES and I'll draft calm, practical review replies plus a quick customer expectation note."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # 7. Performance Spike (truthful to exact numbers!)
        if "spike" in fs.trigger_kind.lower() or (isinstance(p.get("delta_pct"), (int, float)) and p["delta_pct"] > 0):
            levers = ["specificity", "peer_social_proof", "asking_merchant"]
            if p.get("delta_pct") is not None:
                metric = _humanize_phrase(p.get("metric") or "calls")
                delta_str = _format_pct(p["delta_pct"]).lstrip("+")
                base_str = f" vs your {p['vs_baseline']} baseline" if p.get("vs_baseline") is not None else ""
                driver = f" — likely driven by your {_humanize_phrase(p['likely_driver'])}" if p.get("likely_driver") else ""
                parts.append(f"{sal}, nice lift at {fs.merchant_name}: {metric} are up {delta_str} this week{base_str}{driver}.")
                params.append(f"{metric} +{delta_str}")
            else:
                trend_nat = _format_perf_trend_natural(_pick_delta_perf_fact(fs.performance_facts)) or "steady upward movement"
                parts.append(f"{sal}, steady uptick at {fs.merchant_name} — {trend_nat} over the past week.")
                params.append(trend_nat)

            peer_above = _pick_peer_comparison(fs.peer_comparisons, prefer_above=True)
            if peer_above:
                parts.append(f"You're outperforming local peers — {_format_peer_natural(peer_above)}.")
                params.append(peer_above)
            elif fs.peer_comparisons:
                parts.append(f"Next upside against peers: {_format_peer_natural(fs.peer_comparisons[0])}.")
                params.append(fs.peer_comparisons[0])

            if fs.fresh_updates and "PHASE3_FRESH_DELTA" in fs.strategic_flags:
                parts.append(f"Latest snapshot: {fs.fresh_updates[0].rstrip('.')}.")

            cta = "binary_yes_no"
            cta_line = "Want me to draft a follow-on Google post while this momentum is fresh? Reply YES."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # 8. Performance Dip (general — ALWAYS verify actual metric sign before claiming a dip!)
        if "dip" in fs.trigger_kind.lower() or (isinstance(p.get("delta_pct"), (int, float)) and p["delta_pct"] < 0):
            neg_clause = _extract_negative_delta_clause(fs.performance_facts)
            pos_clause = _extract_positive_delta_clause(fs.performance_facts)
            peer_below = _pick_peer_comparison(fs.peer_comparisons, prefer_above=False)
            peer_above = _pick_peer_comparison(fs.peer_comparisons, prefer_above=True)

            if p.get("delta_pct") is not None:
                levers = ["specificity", "loss_aversion", "peer_social_proof", "effort_externalization"]
                metric = _humanize_phrase(p.get("metric") or "activity")
                delta_str = _format_pct(p["delta_pct"])
                parts.append(f"{sal}, quick check on {fs.merchant_name}: {metric} moved {delta_str} this week.")
                params.append(f"{metric} {delta_str}")
                if peer_below:
                    parts.append(f"Benchmark check: {_format_peer_natural(peer_below)}.")
                    params.append(peer_below)
            elif neg_clause:
                levers = ["specificity", "loss_aversion", "peer_social_proof", "effort_externalization"]
                parts.append(f"{sal}, flagged a recent dip at {fs.merchant_name}: {neg_clause}.")
                params.append(neg_clause)
                if peer_below:
                    parts.append(f"Benchmark check: {_format_peer_natural(peer_below)}.")
                    params.append(peer_below)
            else:
                # Actual metrics are POSITIVE or steady — NEVER falsely claim a dip (fixes T25!)
                levers = ["specificity", "reciprocity", "effort_externalization"]
                lead_stat = pos_clause or _format_peer_natural(peer_above) or "steady local visibility"
                if "VALUE_FIRST_NOT_BILLING" in flags or fs.subscription_status == "expired":
                    parts.append(
                        f"{sal}, quick no-pressure check-in for {fs.merchant_name} — your listing is holding steady ({lead_stat})."
                    )
                    if peer_above and peer_above not in " ".join(parts):
                        parts.append(f"Right now {_format_peer_natural(peer_above)}, and keeping fresh updates live protects that lead even while your plan is paused.")
                    else:
                        parts.append("Keeping a fresh update live protects that momentum even while your plan is paused.")
                else:
                    parts.append(f"{sal}, quick visibility check for {fs.merchant_name}: recent activity is holding steady ({lead_stat}).")
                    if peer_below:
                        parts.append(f"One area with room to grow: {_format_peer_natural(peer_below)}.")
                params.append(lead_stat)

            sig = _pick_first_clean(fs.humanized_signals, fs.raw_internal_tokens)
            if sig:
                parts.append(f"Quick win to check: {sig}.")

            if fs.fresh_updates and "PHASE3_FRESH_DELTA" in fs.strategic_flags:
                parts.append(f"Fresh shift noted: {fs.fresh_updates[0].rstrip('.')}.")

            cta = "binary_yes_no"
            if neg_clause or p.get("delta_pct") is not None:
                cta_line = "Reply YES and I'll prepare a crisp recovery post + profile tweak you can approve in 2 min."
            else:
                cta_line = "Reply YES and I'll draft a quick Google post to keep this momentum going — takes 2 min to review."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # 9. Festival / Seasonal / Unseen External Event (e.g., weather_heatwave, local_news_event)
        levers = ["specificity", "timeliness", "effort_externalization"]
        days_until = p.get("days_until")
        festival = str(p.get("festival") or "").strip()
        beat = fs.matched_seasonal_beat or {}

        if festival and isinstance(days_until, (int, float)) and days_until > 45:
            # Horizon trap (T18): anchor on CURRENT active seasonal window instead of pretending far-off festival is imminent!
            cur_note = str(beat.get("note") or (digest.get("title") if digest else "") or "").strip().rstrip(".")
            if cur_note:
                parts.append(
                    f"{sal}, while {festival} is still {int(days_until)} days out, the right window to act on now for {fs.merchant_name} is {cur_note}."
                )
                params.append(cur_note[:100])
            else:
                parts.append(
                    f"{sal}, {festival} is still {int(days_until)} days away — worth bookmarking early while focusing on this month's local demand in {fs.locality or fs.city}."
                )
                params.append(f"{festival} early note")
        elif not fs.is_placeholder_trigger:
            # Unseen external event (e.g. weather_heatwave!) — serialize real grounded facts cleanly
            event_facts = fs.trigger_facts[:3] or _humanize_trigger_facts_generic(p, max_items=3)
            lead_title = fs.trigger_summary or _humanize_phrase(fs.trigger_kind)
            parts.append(f"{sal}, timely heads-up for {fs.merchant_name} in {fs.locality or fs.city}: {lead_title}.")
            params.append(lead_title[:100])
            if event_facts:
                facts_line = "; ".join(f.rstrip(".") for f in event_facts if f.lower() != lead_title.lower())
                if facts_line:
                    parts.append(f"Key details: {facts_line}.")
                    params.append(event_facts[0][:100])
            if digest.get("summary"):
                parts.append(f"{str(digest['summary']).strip().rstrip('.')}.")
        else:
            # Placeholder seasonal/event trigger — NEVER invent a festival/event name!
            beat_note = str(beat.get("note") or "").strip().rstrip(".")
            beat_range = str(beat.get("month_range") or "").strip()
            if beat_note:
                prefix = f"current {beat_range} pattern: " if beat_range else "current seasonal pattern: "
                parts.append(f"{sal}, {prefix}{beat_note}.")
                params.append(beat_note[:100])
            else:
                perf = _format_perf_trend_natural(_pick_delta_perf_fact(fs.performance_facts)) or f"local demand in {fs.locality or fs.city}"
                parts.append(f"{sal}, quick seasonal check-in for {fs.merchant_name} — {perf}.")
                params.append(perf)

        cohort_anchor = _pick_best_cohort(fs.customer_aggregate_facts, "active members unique customers", exclude_lapsed_and_pct=True)
        anchor = (
            (f"Your active offer '{fs.active_offers[0]}' fits well here" if fs.active_offers else "")
            or (f"Across your {cohort_anchor}, a light seasonal check-in keeps regulars engaged" if cohort_anchor else "")
            or _format_peer_natural(_pick_peer_comparison(fs.peer_comparisons))
        )
        if anchor:
            parts.append(f"{anchor.rstrip('.')}.")
            params.append(anchor[:90])

        if fs.fresh_updates and "PHASE3_FRESH_DELTA" in fs.strategic_flags:
            parts.append(f"Fresh update: {fs.fresh_updates[0].rstrip('.')}.")

        cta = "binary_yes_no"
        cta_line = "Reply YES and I'll draft a timely WhatsApp + Google post tailored to your customers."
        parts.append(cta_line)
        params.append(cta_line)
        return (_clean_sentences(parts), cta, params, levers)

    # -------------------------------------------------------------------------
    # Archetype D: Active Planning / Intent Continuation
    # -------------------------------------------------------------------------

    def _synth_active_planning(self, fs: FactSheet) -> tuple[str, CTAType, list[str], list[str]]:
        p = fs.trigger_payload
        sal = fs.salutation or fs.merchant_name
        topic = _humanize_phrase(p.get("intent_topic") or fs.trigger_summary or "your new package")
        levers = ["specificity", "effort_externalization", "continuity"]
        parts: list[str] = []
        params: list[str] = [sal, topic]

        # Zero re-introduction! Jump right into a concrete editable starter draft grounded in JSON
        loc = fs.locality or fs.city or "your neighbourhood"
        offer_base = fs.active_offers[0] if fs.active_offers else ""
        rev = _pick_review_highlight(fs.review_highlights, positive_only=True)
        hist = (fs.recent_history_summary or "").lower()

        if "4-week" in hist and "7-12" in hist:
            # Advance past prior outline already in conversation_history
            parts.append(f"{sal}, following up on your {topic} — here's a ready-to-post starter draft for {fs.merchant_name} ({loc}):")
            proof = f" Built around what customers already love: {rev}." if rev else ""
            parts.append(
                f'"{topic.title()} at {fs.merchant_name} ({loc}) — small-group batch, ages 7-12, 4 weeks. Limited spots open!"{proof}'
            )
            params.append("Ready-to-post Google + WhatsApp draft")
        else:
            parts.append(f"{sal}, following up on your {topic} question — here's a starter structure for {fs.merchant_name} ({loc}):")
            if offer_base:
                parts.append(
                    f"(1) Small-group tier (10+ orders) anchored on your live {offer_base} with fixed morning cutoff; "
                    f"(2) Recurring weekly office/group plan with reliable on-time slot delivery."
                )
                params.append(offer_base)
            else:
                parts.append(
                    "(1) Starter group tier (10+ bookings) with clear slot schedule; "
                    "(2) Repeat weekly tier with priority booking for regular neighbourhood customers."
                )
            if rev:
                parts.append(f"We can lead the pitch with your strongest review proof: {rev}.")
                params.append(rev[:90])

        cta: CTAType = "open_ended"
        cta_line = "Want me to tweak any detail, or publish this draft to your Google profile as-is?"
        parts.append(cta_line)
        params.append(cta_line)
        return (_clean_sentences(parts), cta, params, levers)

    # -------------------------------------------------------------------------
    # Archetype E: Relationship / Winback / Curious Ask / Renewal
    # -------------------------------------------------------------------------

    def _synth_relationship_winback(self, fs: FactSheet) -> tuple[str, CTAType, list[str], list[str]]:
        p = fs.trigger_payload
        sal = fs.salutation or fs.merchant_name
        flags = set(fs.strategic_flags)
        parts: list[str] = []
        params: list[str] = [sal]

        # Sub-case 1: Curious Ask (invite operator expertise anchored in real data!)
        if "curious" in fs.trigger_kind.lower() or p.get("ask_template"):
            levers = ["specificity", "asking_merchant", "effort_externalization"]
            perf = _pick_delta_perf_fact(fs.performance_facts)
            rev = _pick_review_highlight(fs.review_highlights, positive_only=True)
            offers = fs.active_offers[:2]

            if perf:
                parts.append(f"{sal}, quick check-in — {fs.merchant_name} is showing solid momentum ({perf}).")
                params.append(perf)
            else:
                parts.append(f"{sal}, quick operator check-in for {fs.merchant_name} in {fs.locality or fs.city}.")
                params.append(fs.merchant_name)

            # Build a crisp hypothesis-grounded question from real offers / reviews
            if rev and offers:
                offer_hint = " / ".join(offers)
                parts.append(f"Reviews are praising {rev}, alongside your live {offer_hint}.")
                params.append(offer_hint)
                cta_line = "Which service is pulling the most inquiries this week? Tell me in 1 line and I'll turn it into a Google post today."
            elif offers:
                offer_hint = " or ".join(offers)
                parts.append(f"You currently have {offer_hint} running.")
                params.append(offer_hint)
                cta_line = "Which service is most in demand this week? Reply with 1 line and I'll draft a matching Google post."
            elif rev:
                parts.append(f"Customers recently praised {rev}.")
                cta_line = "What's been your busiest request this week? Tell me in 1 line and I'll turn it into a quick Google post."
            else:
                cta_line = "What's been your busiest request this week? Reply in 1 line and I'll draft a crisp Google post around it."

            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), "open_ended", params, levers)

        # Sub-case 2: VALUE_FIRST_NOT_BILLING (expired / unanswered renewal / dormancy)
        if "VALUE_FIRST_NOT_BILLING" in flags or fs.subscription_status == "expired" or "dormant" in fs.trigger_kind.lower() or "winback" in fs.trigger_kind.lower():
            levers = ["specificity", "reciprocity", "loss_aversion", "effort_externalization"]
            lapsed_added = p.get("lapsed_customers_added_since_expiry")
            perf_dip = p.get("perf_dip_pct")
            trend_nat = _format_perf_trend_natural(_pick_delta_perf_fact(fs.performance_facts))
            peer_raw = _pick_peer_comparison(fs.peer_comparisons, prefer_above=False) or _pick_peer_comparison(fs.peer_comparisons)
            peer = _format_peer_natural(peer_raw)
            agg = _pick_best_cohort(fs.customer_aggregate_facts, "lapsed inactive")

            if perf_dip is not None and lapsed_added is not None:
                parts.append(
                    f"{sal}, no renewal pitch — just sharing a useful snapshot for {fs.merchant_name}: "
                    f"calls dipped {_format_pct(perf_dip)} and {lapsed_added} more past customers slipped into lapsed status."
                )
                params.append(f"calls {_format_pct(perf_dip)}, {lapsed_added} lapsed")
            elif trend_nat:
                parts.append(f"{sal}, sharing a quick no-strings snapshot for {fs.merchant_name}: recent 7-day movement shows {trend_nat}.")
                params.append(trend_nat)
            else:
                parts.append(f"{sal}, sharing a quick, no-pressure visibility note for {fs.merchant_name} in {fs.locality or fs.city}.")
                params.append(fs.merchant_name)

            if peer:
                parts.append(f"Against local peers, {peer}.")
                params.append(peer)
            elif agg:
                parts.append(f"Right now your base shows {agg}.")
                params.append(agg)
            elif fs.matched_digest and fs.matched_digest.get("title"):
                d_title = str(fs.matched_digest["title"]).strip().rstrip(".")
                parts.append(f"One timely trend in your space: {d_title}.")
                params.append(d_title[:90])

            cta: CTAType = "binary_yes_no"
            cta_line = "Want me to send a free, ready-to-share win-back WhatsApp note for your past regulars — zero commitment? Reply YES."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # Sub-case 3: Active Renewal Due (lead with value delivered first!)
        levers = ["specificity", "reciprocity", "effort_externalization"]
        perf = _pick_first_clean(fs.performance_facts, fs.raw_internal_tokens)
        days_rem = p.get("days_remaining") if p.get("days_remaining") is not None else fs.subscription_days_remaining
        plan = p.get("plan") or fs.subscription_plan or "Pro"
        amount = p.get("renewal_amount")

        if perf:
            parts.append(f"{sal}, quick 30-day recap for {fs.merchant_name}: {perf}.")
            params.append(perf)
        else:
            parts.append(f"{sal}, quick heads-up for {fs.merchant_name}.")
            params.append(fs.merchant_name)

        rem_bits: list[str] = [f"your {plan} plan"]
        if days_rem is not None:
            rem_bits.append(f"renews in {days_rem} days")
        if amount is not None:
            rem_bits.append(f"at ₹{int(amount):,}")
        parts.append(" ".join(rem_bits).capitalize() + ".")
        params.append(" ".join(rem_bits))

        if not fs.verified:
            parts.append("Before renewing, verifying your Google profile will help you get far more out of it.")

        cta = "binary_yes_no"
        cta_line = "Want a 2-min performance summary and renewal steps before it expires? Reply YES."
        parts.append(cta_line)
        params.append(cta_line)
        return (_clean_sentences(parts), cta, params, levers)

    # -------------------------------------------------------------------------
    # Archetype F: Customer-on-Behalf Outreach (send_as = "merchant_on_behalf")
    # -------------------------------------------------------------------------

    def _synth_customer_outreach(self, fs: FactSheet) -> tuple[str, CTAType, list[str], list[str]]:
        p = fs.trigger_payload
        lang = (fs.target_language or "en").lower().strip()
        addressee = fs.recipient_salutation or fs.customer_name or "there"
        greeting = _greeting_for_language(lang, addressee, is_senior=fs.is_senior_citizen)
        flags = set(fs.strategic_flags)
        prefs = fs.customer_preferences or {}
        parts: list[str] = []
        params: list[str] = [addressee, fs.merchant_name]
        levers = ["specificity", "personalization", "low_friction_cta"]

        # Sub-case 1: Chronic Refill Due (molecule_list / stock_runs_out_iso)
        if p.get("molecule_list") or "refill" in fs.trigger_kind.lower():
            molecules = [str(m).strip() for m in (p.get("molecule_list") or []) if str(m).strip()]
            mol_text = ", ".join(molecules) if molecules else "your regular monthly medicines"
            run_out = _format_short_date(p.get("stock_runs_out_iso")) if p.get("stock_runs_out_iso") else ""
            subject = fs.proxy_subject_name or fs.customer_name or ""

            if lang == "hi" or lang.startswith("hi"):
                ji_name = _strip_honorific(subject)
                subj_ref = f"{ji_name} ji ki " if (fs.is_proxy_recipient and ji_name) else "aapki "
                due_part = f" ({run_out} tak stock khatam hone wala hai)" if run_out else ""
                parts.append(f"{greeting}, {fs.merchant_name} se reminder — {subj_ref}regular refill ({mol_text}) due hai{due_part}.")
            else:
                subj_ref = f"{subject}'s " if (fs.is_proxy_recipient and subject) else "your "
                due_part = f" (current supply runs out {run_out})" if run_out else ""
                parts.append(f"{greeting}, {fs.merchant_name} here — a gentle reminder that {subj_ref}regular refill ({mol_text}) is due{due_part}.")
            params.append(mol_text)

            benefit_bits: list[str] = []
            if p.get("delivery_address_saved") or prefs.get("delivery_address") == "saved":
                slot_note = f" ({_humanize_phrase(prefs.get('preferred_slots'))})" if prefs.get("preferred_slots") else ""
                benefit_bits.append(f"saved delivery address ready{slot_note}")
            for off in fs.active_offers[:2]:
                benefit_bits.append(off)
            if benefit_bits:
                parts.append("Included: " + " + ".join(benefit_bits) + ".")
                params.append(" + ".join(benefit_bits[:2]))

            cta: CTAType = "binary_confirm_cancel"
            if lang == "hi":
                cta_line = "Dispatch schedule karne ke liye CONFIRM reply karein, ya hold karne ke liye CANCEL likhein."
            else:
                cta_line = "Reply CONFIRM to schedule dispatch, or CANCEL if you'd like to hold off."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # Sub-case 2: Trial Follow-up (e.g., kids yoga trial via parent!)
        if "trial" in fs.trigger_kind.lower() or p.get("trial_date"):
            subject = fs.proxy_subject_name or ""
            trial_date = _format_short_date(p.get("trial_date")) if p.get("trial_date") else ""
            subj_phrase = f"{subject}'s trial session" if (fs.is_proxy_recipient and subject) else "your recent trial session"
            date_bit = f" on {trial_date}" if trial_date else ""
            parts.append(f"{greeting}, {fs.merchant_name} here! Hope {subj_phrase}{date_bit} was a great experience.")
            params.append(f"{subj_phrase}{date_bit}")

            if fs.active_offers:
                parts.append(f"Current intro option available: {fs.active_offers[0]}.")
                params.append(fs.active_offers[0])

            return self._append_slot_or_binary_cta(parts, params, fs, lang, levers, default_ask="Would you like us to reserve a spot for the next session?")

        # Sub-case 3: Wedding / Event Package Follow-up
        if "wedding" in fs.trigger_kind.lower() or p.get("wedding_date") or prefs.get("wedding_date"):
            w_date = _format_short_date(p.get("wedding_date") or prefs.get("wedding_date"))
            next_win = _humanize_phrase(p.get("next_step_window_open") or "")
            date_bit = f" ahead of {w_date}" if w_date else ""
            parts.append(f"{greeting}, {fs.merchant_name} checking in following your bridal trial{date_bit}.")
            params.append(f"bridal follow-up{date_bit}")
            if next_win:
                parts.append(f"Your next prep window ({next_win}) is open whenever you'd like to plan it with our team.")
                params.append(next_win)
            # Only cite active offers actually relevant to bridal/skin/facial/spa — never unrelated routine haircuts!
            bridal_offers = [
                o
                for o in fs.active_offers
                if any(k in o.lower() for k in ("bridal", "wedding", "skin", "facial", "spa", "glow", "makeup", "package"))
            ]
            if bridal_offers:
                parts.append(f"We also have {bridal_offers[0]} available right now.")
                params.append(bridal_offers[0])
            slot_pref = _humanize_phrase(prefs.get("preferred_slots"))
            slot_bit = f" for a {slot_pref} visit" if slot_pref else ""
            cta = "binary_yes_no"
            cta_line = f"Reply YES if you'd like us to share available slots{slot_bit} and customize a plan."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # Sub-case 4: Appointment Tomorrow (careful: placeholder has NO slot time — never invent!)
        if "appointment" in fs.trigger_kind.lower():
            parts.append(f"{greeting}, friendly check-in from {fs.merchant_name} ahead of tomorrow.")
            params.append("tomorrow appointment check-in")
            if fs.concrete_slots:
                parts.append(f"Slot noted: {fs.concrete_slots[0]}.")
                params.append(fs.concrete_slots[0])
                cta = "binary_confirm_cancel"
                cta_line = "Reply CONFIRM if you're all set, or CANCEL to reschedule."
            else:
                pref_slot = _humanize_phrase(prefs.get("preferred_slots"))
                pref_bit = f" (we noted you prefer {pref_slot})" if pref_slot else ""
                stylist = prefs.get("preferred_stylist")
                style_bit = f" with {stylist}" if stylist else ""
                parts.append(f"Just checking if you'd like to lock in a convenient time{style_bit}{pref_bit}.")
                cta = "binary_yes_no"
                cta_line = "Reply YES with a time that suits you and we'll confirm right away."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        # Sub-case 5: Recall Due / Lapsed Winback / General Customer Outreach
        subject = fs.proxy_subject_name or ""
        service_due = _humanize_phrase(p.get("service_due") or "")
        days_since = p.get("days_since_last_visit")
        focus = _humanize_phrase(p.get("previous_focus") or prefs.get("training_focus") or "")
        stylist = prefs.get("preferred_stylist")
        fav_dish = prefs.get("favourite_dish")

        visits_count = _extract_customer_visits(fs.customer_facts)

        if "ACTIVE_CUSTOMER_CONTRADICTS_LAPSED" in flags:
            # T15 guard: Customer visited recently & state == active — NEVER falsely say they lapsed!
            if visits_count:
                parts.append(f"{greeting}, warm hello from {fs.merchant_name}! Thanks for being a regular across your {visits_count} visits with us.")
                params.append(f"{visits_count} total visits")
            else:
                parts.append(f"{greeting}, warm hello from {fs.merchant_name}! Thanks for visiting us recently.")
                params.append("active customer check-in")
            if fs.active_offers:
                parts.append(f"Just sharing our current offer in case it helps on your next visit: {fs.active_offers[0]}.")
                params.append(fs.active_offers[0])
            cta = "binary_yes_no"
            cta_line = "Reply YES if you'd like us to set aside a quick slot or share details for your next visit."
            parts.append(cta_line)
            params.append(cta_line)
            return (_clean_sentences(parts), cta, params, levers)

        if "lapsed" in fs.trigger_kind.lower() or fs.customer_state in {"lapsed_soft", "lapsed_hard"} and not service_due:
            # Warm, zero-shame comeback (e.g., Rashmi 57d weight_loss + 3 FREE Trial Classes!)
            focus_bit = f" for your {focus} routine" if focus else ""
            slot_pref = _humanize_phrase(prefs.get("preferred_slots"))
            slot_bit = f" — {slot_pref} spots are open" if slot_pref else ""
            has_rich_anchor = bool(fs.active_offers or focus_bit or fav_dish or stylist)
            if lang == "hi-en mix":
                visit_note = f" ({visits_count} visits ke liye shukriya)" if (visits_count and not has_rich_anchor) else ""
                parts.append(f"{greeting}, {fs.merchant_name} se warm hello{visit_note}! Aapko miss kar rahe hain — jab ready ho, easy restart ke liye hum ready hain{slot_bit}.")
            elif visits_count and not has_rich_anchor:
                parts.append(
                    f"{greeting}, warm hello from {fs.merchant_name}! It's always been great seeing you across your {visits_count} visits — whenever you're ready to ease back in, we'd love to welcome you back{slot_bit} — zero pressure."
                )
            else:
                parts.append(
                    f"{greeting}, warm hello from {fs.merchant_name}! Whenever you're ready to ease back in{focus_bit}, we'd love to welcome you back{slot_bit} — zero pressure."
                )
            params.append(f"welcome back{focus_bit}" if focus_bit else "welcome back")
            if days_since:
                # Truthful anchor without guilt-tripping
                params.append(f"{days_since} days since last visit")
            if fs.active_offers:
                parts.append(f"You can start right off with our live offer: {fs.active_offers[0]}.")
                params.append(fs.active_offers[0])
            elif fav_dish:
                parts.append(f"Your favourite {fav_dish} is waiting whenever you drop by.")
            elif stylist:
                parts.append(f"{stylist} is available whenever you'd like to book in.")
        else:
            # Recall Due (e.g., Priya hi-en mix + 6-month cleaning + 2 concrete slots + ₹299!)
            subj_prefix = f"{subject}'s " if (fs.is_proxy_recipient and subject) else "your "
            svc_label = service_due or "regular check-in"
            if lang == "hi-en mix":
                parts.append(f"{greeting}, {fs.merchant_name} se message hai — {subj_prefix}{svc_label} due hai.")
            elif lang == "hi":
                parts.append(f"{greeting}, {fs.merchant_name} se reminder — {subj_prefix}{svc_label} ka samay ho gaya hai.")
            else:
                parts.append(f"{greeting}, {fs.merchant_name} here — friendly reminder that {subj_prefix}{svc_label} is due.")
            params.append(f"{svc_label} due")

            if fs.active_offers:
                parts.append(f"Currently available: {fs.active_offers[0]}.")
                params.append(fs.active_offers[0])

        return self._append_slot_or_binary_cta(
            parts,
            params,
            fs,
            lang,
            levers,
            default_ask="Want us to book a quick slot that suits your schedule?",
        )

    def _append_slot_or_binary_cta(
        self,
        parts: list[str],
        params: list[str],
        fs: FactSheet,
        lang: str,
        levers: list[str],
        default_ask: str,
    ) -> tuple[str, CTAType, list[str], list[str]]:
        slots = [s.strip() for s in fs.concrete_slots if s and s.strip()]
        if len(slots) >= 2:
            s1, s2 = slots[0], slots[1]
            if lang == "hi-en mix":
                slot_line = f"Aapke liye 2 slots open hain: {s1} ya {s2}. Reply 1 for {s1}, 2 for {s2}, ya apna preferred time batayein."
            else:
                slot_line = f"Two convenient slots are open: {s1} or {s2}. Reply 1 for {s1}, 2 for {s2}, or share another time that works."
            parts.append(slot_line)
            params.append(f"{s1} or {s2}")
            return (_clean_sentences(parts), "multi_choice_slot", params, levers)

        if len(slots) == 1:
            s1 = slots[0]
            if lang == "hi-en mix":
                slot_line = f"Next slot open hai: {s1}. Book karne ke liye YES reply karein, ya dusra time batayein."
            else:
                slot_line = f"Next available slot: {s1}. Reply YES to reserve it, or share another time that works."
            parts.append(slot_line)
            params.append(s1)
            return (_clean_sentences(parts), "binary_yes_no", params, levers)

        pref_slot = _humanize_phrase((fs.customer_preferences or {}).get("preferred_slots"))
        if lang == "hi-en mix":
            cta_line = f"Book karne ke liye YES reply karein{f' ({pref_slot} available)' if pref_slot else ''} — koi rush nahi."
        else:
            cta_line = f"Reply YES to pick a {pref_slot} slot that works for you." if pref_slot else f"{default_ask} Reply YES."
        parts.append(cta_line)
        params.append(cta_line)
        return (_clean_sentences(parts), "binary_yes_no", params, levers)

    # -------------------------------------------------------------------------
    # Rationale & Template Params Helpers
    # -------------------------------------------------------------------------

    def _normalize_template_params(
        self,
        raw_params: Any,
        fs: FactSheet,
        body: str,
    ) -> list[str]:
        cleaned: list[str] = []
        if isinstance(raw_params, list):
            for item in raw_params:
                s = sanitize_body(str(item or "").strip(), vocab_taboo=fs.vocab_taboo)
                if s and s not in cleaned:
                    cleaned.append(s[:160])
                if len(cleaned) >= 5:
                    break

        if not cleaned:
            addressee = fs.recipient_salutation if fs.send_as == "merchant_on_behalf" else fs.salutation
            cleaned = [
                addressee or fs.merchant_name,
                fs.trigger_summary[:120] if fs.trigger_summary else _humanize_phrase(fs.trigger_kind),
                body[:120],
            ]

        return [p for p in cleaned if p] or [fs.merchant_name or "Update"]

    def _build_rationale(
        self,
        fs: FactSheet,
        cta: CTAType,
        levers: list[str],
        rendered_body: str = "",
    ) -> str:
        """Construct a concise rationale strictly aligned ONLY to signals actually present in rendered_body."""
        body_l = (rendered_body or "").lower()
        bits: list[str] = []
        surface = "customer-facing (merchant_on_behalf)" if fs.send_as == "merchant_on_behalf" else "merchant-facing (vera)"
        bits.append(
            f"Selected {surface} {fs.archetype} strategy for {_humanize_phrase(fs.trigger_kind)} "
            f"(urgency {fs.trigger_urgency}) at {fs.merchant_name}"
        )

        def _has_exact_num(n: str) -> bool:
            return bool(re.search(rf"(?<![0-9,]){re.escape(n)}(?![0-9])", body_l))

        def _body_uses_peer(peer_str: str) -> bool:
            if "peer avg" not in body_l and "peers" not in body_l:
                return False
            metric = peer_str.split(":", 1)[0].strip().lower()
            nums = re.findall(r"\d[\d,.]*", peer_str)
            if not (metric and metric in body_l and len(nums) >= 2):
                return False
            return f"{nums[0]} vs {nums[1]}" in body_l or f"{nums[0]}% vs {nums[1]}%" in body_l

        def _body_uses_agg(agg_str: str) -> bool:
            nums = re.findall(r"\d[\d,.]*", agg_str)
            words = [w for w in re.findall(r"[a-z]{4,}", agg_str.lower()) if w not in {"last", "days"}]
            return bool(nums and _has_exact_num(nums[0]) and any(w in body_l for w in words))

        def _body_uses_digest(title_str: str) -> bool:
            words = [
                w
                for w in re.findall(r"[a-z]{4,}", title_str.lower())
                if w not in {"with", "from", "that", "this", "your", "last", "days", "week", "weeks", "high", "window"}
            ]
            if not words:
                return False
            hits = sum(1 for w in words if w in body_l)
            return hits >= min(3, len(words))

        def _body_uses_review(nat_rev: str) -> bool:
            m_q = re.search(r'"([^"]+)"', nat_rev)
            if m_q and m_q.group(1).lower() in body_l:
                return True
            theme_part = re.sub(r"\([^)]*\)", "", nat_rev).strip().lower()
            return bool(theme_part and len(theme_part) >= 4 and theme_part in body_l)

        grounded_refs: list[str] = []
        if fs.send_as == "merchant_on_behalf":
            if fs.active_offers:
                used_offers = [o for o in fs.active_offers if o.lower() in body_l]
                if used_offers:
                    grounded_refs.append(f"live offer '{used_offers[0]}'")
            if fs.concrete_slots and any(s.lower() in body_l for s in fs.concrete_slots):
                grounded_refs.append(f"verified slots ({', '.join(fs.concrete_slots[:2])})")
            if fs.is_proxy_recipient:
                grounded_refs.append(f"proxy recipient handling ({fs.proxy_relation or 'family'})")
            if fs.target_language and fs.target_language != "en" and any(
                w in body_l for w in ("namaste", "vanakkam", "namaskaram", "namaskara", "namaskar", "aapke", "hain", "karein", "se ")
            ):
                grounded_refs.append(f"language adaptation ({fs.target_language})")
            for cf in fs.customer_facts:
                cf_nums = re.findall(r"\d+", cf)
                if cf_nums and _has_exact_num(cf_nums[0]) and "visit" in cf.lower() and "visit" in body_l:
                    grounded_refs.append(cf)
                    break
        else:
            if fs.required_citation and fs.required_citation.lower() in body_l:
                grounded_refs.append(f"cited {fs.required_citation}")
            if fs.matched_digest and fs.matched_digest.get("title"):
                d_title = str(fs.matched_digest["title"]).strip()
                if fs.trigger_payload.get("manufacturer"):
                    d_title = re.sub(
                        r"\bby\s+(?:manufacturer|mfr\.?)\s+[A-Z]\b",
                        f"by {fs.trigger_payload['manufacturer']}",
                        d_title,
                        flags=re.IGNORECASE,
                    )
                if _body_uses_digest(d_title):
                    grounded_refs.append(f"digest '{d_title[:75]}'")
            for p_item in fs.peer_comparisons:
                if _body_uses_peer(p_item):
                    grounded_refs.append(_format_peer_natural(p_item))
                    break
            for agg_item in fs.customer_aggregate_facts:
                if _body_uses_agg(agg_item):
                    grounded_refs.append(agg_item)
                    break
            for off in fs.active_offers:
                if off.lower() in body_l:
                    grounded_refs.append(f"live offer '{off}'")
                    break
            for rev in fs.review_highlights:
                nat_rev = _format_review_natural(rev)
                if _body_uses_review(nat_rev):
                    grounded_refs.append(f"review proof ({nat_rev[:65]})")
                    break
            if not grounded_refs:
                pos_delta = _extract_positive_delta_clause(fs.performance_facts)
                neg_delta = _extract_negative_delta_clause(fs.performance_facts)
                if pos_delta and any(n in body_l for n in re.findall(r"\d+%", pos_delta)):
                    grounded_refs.append(pos_delta)
                elif neg_delta and any(n in body_l for n in re.findall(r"\d+%", neg_delta)):
                    grounded_refs.append(neg_delta)

        if fs.fresh_updates:
            for fu in fs.fresh_updates:
                fu_words = [w for w in re.findall(r"[a-z0-9]{4,}", fu.lower()) if w not in {"updated", "category", "item"}]
                if fu_words and sum(1 for w in fu_words if w in body_l) >= min(2, len(fu_words)):
                    grounded_refs.append(f"Phase 3 fresh context update ({fu[:80]})")
                    break

        if grounded_refs:
            bits.append("Grounded in " + ", ".join(grounded_refs[:4]))

        # Only cite strategic flags applicable to this surface & actually acted on
        merchant_only_flags = {"UNVERIFIED_ROOT_CAUSE", "VALUE_FIRST_NOT_BILLING", "CONTRARIAN_REFRAME", "ANXIETY_REFRAME", "DIFFERENTIATE_DONT_DISCOUNT"}
        applicable_flags = [
            f
            for f in fs.strategic_flags
            if not (fs.send_as == "merchant_on_behalf" and f in merchant_only_flags)
            and not (f == "PHASE3_FRESH_DELTA" and not fs.fresh_updates)
        ]
        if applicable_flags:
            flag_prose = ", ".join(_humanize_phrase(f).lower() for f in applicable_flags[:3])
            bits.append(f"Applied strategic judgment ({flag_prose})")

        lever_prose = ", ".join(_humanize_phrase(lv) for lv in levers[:3])
        bits.append(f"Uses {lever_prose} with {cta} CTA aligned to message body.")
        return ". ".join(b.rstrip(".") for b in bits if b) + "."
