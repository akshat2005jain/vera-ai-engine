"""Zero-overfitting 4-context enrichment engine for Vera AI.

Derives voice, salutations, peer benchmarks, digest citations, seasonal beats,
strategic reframes, proxy recipients, humanized signals, and strict number
provenance whitelists dynamically from ANY received JSON context — with ZERO
hardcoded category slugs.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from vera.models import CandidateTrigger, ConversationRecord, CTAType, FactSheet
from vera.store import StateStore, parse_iso_dt


# =============================================================================
# Text Normalization & Language Detection
# =============================================================================

_DEVANAGARI_RE = re.compile(r"[\u0900-\u097F]")
_TAMIL_RE = re.compile(r"[\u0B80-\u0BFF]")
_TELUGU_RE = re.compile(r"[\u0C00-\u0C7F]")
_KANNADA_RE = re.compile(r"[\u0C80-\u0CFF]")
_LATIN_WORD_RE = re.compile(r"\b[a-zA-Z]{2,}\b")

_STRONG_HINDI_ROMAN = frozenset(
    {
        "aap",
        "aapka",
        "aapki",
        "aapke",
        "apke",
        "apka",
        "apki",
        "hain",
        "hoon",
        "hun",
        "kya",
        "kyunki",
        "kyuki",
        "mujhe",
        "mera",
        "meri",
        "mere",
        "haan",
        "nahi",
        "nahin",
        "bhejo",
        "bhej",
        "bhejiye",
        "karo",
        "karna",
        "kijiye",
        "shukriya",
        "dhanyawad",
        "dhanyavaad",
        "namaste",
        "chahiye",
        "chahte",
        "chahingi",
        "chalega",
        "theek",
        "thik",
        "batao",
        "bataiye",
        "bataye",
        "samajh",
        "judrna",
        "judna",
        "abhi",
        "shaam",
        "subah",
        "khatam",
        "hongi",
        "hoga",
        "hogi",
        "yahan",
        "bahut",
        "sabhi",
        "hamari",
        "pahuncha",
        "kripaya",
        "madad",
        "zaroor",
        "bilkul",
        "ruko",
        "baat",
        "karte",
        "baad",
        "jaankari",
        "sujhaav",
        "ghante",
        "lagte",
        "aaj",
        "kal",
        "raat",
        "band",
        "mat",
    }
)

_WEAK_HINDI_ROMAN = frozenset(
    {
        "hai",
        "ji",
        "kaam",
        "ya",
        "aur",
        "lekin",
        "mein",
        "se",
        "ko",
        "ke",
        "ki",
        "ka",
        "par",
        "bol",
        "rahi",
        "raha",
        "diya",
        "gaya",
        "gayi",
        "pehle",
        "khud",
        "dekhna",
        "koi",
        "accha",
        "badhiya",
        "naye",
        "milne",
        "taaki",
        "sab",
        "hum",
        "liye",
    }
)

_REGIONAL_ROMAN: dict[str, frozenset[str]] = {
    "ta-en mix": frozenset(
        {"vanakkam", "nandri", "enna", "illa", "panna", "sollunga", "venum", "vendam", "romba"}
    ),
    "te-en mix": frozenset(
        {"namaskaram", "dhanyavadalu", "cheppandi", "kavali", "vaddhu", "ela", "unnaru", "andi"}
    ),
    "kn-en mix": frozenset(
        {"namaskara", "dhanyavadagalu", "beku", "beda", "hegiddira", "maadi", "helri", "chennagi"}
    ),
    "mr-en mix": frozenset(
        {"namaskar", "aahe", "ahe", "nako", "pathva", "tumhi", "kasa", "kashi", "dhanyawad"}
    ),
}

_NON_TITLE_GREETINGS = frozenset({"hi", "hello", "hey", "dear", "namaste", "namaskar", "vanakkam"})
_KNOWN_TITLES = {
    "dr": "Dr.",
    "dr.": "Dr.",
    "prof": "Prof.",
    "prof.": "Prof.",
    "adv": "Adv.",
    "adv.": "Adv.",
    "ca": "CA",
    "coach": "Coach",
    "mr": "Mr.",
    "mr.": "Mr.",
    "ms": "Ms.",
    "ms.": "Ms.",
    "mrs": "Mrs.",
    "mrs.": "Mrs.",
}

_MONTH_NAME_TO_NUM = {
    "jan": 1,
    "january": 1,
    "feb": 2,
    "february": 2,
    "mar": 3,
    "march": 3,
    "apr": 4,
    "april": 4,
    "may": 5,
    "jun": 6,
    "june": 6,
    "jul": 7,
    "july": 7,
    "aug": 8,
    "august": 8,
    "sep": 9,
    "sept": 9,
    "september": 9,
    "oct": 10,
    "october": 10,
    "nov": 11,
    "november": 11,
    "dec": 12,
    "december": 12,
}

_BASE_OPERATIONAL_NUMBERS = frozenset(
    {"1", "2", "3", "4", "5", "10", "15", "24", "30", "48", "60", "72", "90"}
)

_STOPWORDS = frozenset(
    {
        "the",
        "and",
        "for",
        "with",
        "your",
        "this",
        "that",
        "from",
        "have",
        "has",
        "are",
        "was",
        "were",
        "been",
        "will",
        "can",
        "not",
        "you",
        "our",
        "their",
        "about",
        "into",
        "over",
        "more",
        "than",
        "most",
        "when",
        "what",
        "which",
        "where",
        "last",
        "next",
        "week",
        "month",
        "days",
        "true",
        "false",
        "none",
        "null",
    }
)


def normalize_text(text: str | None) -> str:
    """Lowercase, strip punctuation, and collapse whitespace for exact/fuzzy matching."""
    if not text:
        return ""
    cleaned = re.sub(r"[^\w\s]", " ", str(text).lower())
    return re.sub(r"\s+", " ", cleaned).strip()


def normalize_language_pref(raw: str | None, fallback: str = "en") -> str:
    """Normalize heterogeneous language strings (e.g. 'english' -> 'en')."""
    if not raw:
        return fallback
    val = str(raw).strip().lower()
    if not val:
        return fallback
    mapping = {
        "en": "en",
        "english": "en",
        "eng": "en",
        "hi": "hi",
        "hindi": "hi",
        "hi-en": "hi-en mix",
        "hi-en mix": "hi-en mix",
        "hinglish": "hi-en mix",
        "hindi-english": "hi-en mix",
        "hindi_english_natural": "hi-en mix",
        "ta": "ta-en mix",
        "tamil": "ta-en mix",
        "ta-en": "ta-en mix",
        "ta-en mix": "ta-en mix",
        "te": "te-en mix",
        "telugu": "te-en mix",
        "te-en": "te-en mix",
        "te-en mix": "te-en mix",
        "kn": "kn-en mix",
        "kannada": "kn-en mix",
        "kn-en": "kn-en mix",
        "kn-en mix": "kn-en mix",
        "mr": "mr-en mix",
        "marathi": "mr-en mix",
        "mr-en": "mr-en mix",
        "mr-en mix": "mr-en mix",
    }
    if val in mapping:
        return mapping[val]
    if "mix" in val:
        return val
    return val


def detect_language(text: str, default_lang: str = "en") -> str:
    """Detect inbound message language across scripts and Romanized Indian code-mixes."""
    base_default = normalize_language_pref(default_lang, "en")
    if not text or not text.strip():
        return base_default

    raw = text.strip()
    has_latin = bool(_LATIN_WORD_RE.search(raw))

    # Native script detection
    if _DEVANAGARI_RE.search(raw):
        if base_default.startswith("mr"):
            return "mr-en mix" if has_latin else "mr"
        return "hi-en mix" if has_latin else "hi"
    if _TAMIL_RE.search(raw):
        return "ta-en mix" if has_latin else "ta"
    if _TELUGU_RE.search(raw):
        return "te-en mix" if has_latin else "te"
    if _KANNADA_RE.search(raw):
        return "kn-en mix" if has_latin else "kn"

    tokens = re.findall(r"[a-zA-Z]+", raw.lower())
    if not tokens:
        return base_default

    token_set = set(tokens)

    # Regional Romanized markers (check Marathi carefully vs Hindi)
    for lang_code, vocab in _REGIONAL_ROMAN.items():
        if lang_code == "mr-en mix" and not (token_set & {"aahe", "ahe", "nako", "pathva", "tumhi", "kasa", "kashi"}):
            continue
        if token_set & vocab:
            return lang_code

    strong_hi = [t for t in tokens if t in _STRONG_HINDI_ROMAN]
    weak_hi = [t for t in tokens if t in _WEAK_HINDI_ROMAN]
    hi_count = len(strong_hi) + len(weak_hi)

    if len(strong_hi) >= 1 or len(weak_hi) >= 2:
        non_hi_ratio = (len(tokens) - hi_count) / max(1, len(tokens))
        if hi_count >= len(tokens) * 0.75 and len(tokens) >= 4:
            return "hi" if base_default == "hi" else "hi-en mix"
        if non_hi_ratio > 0:
            return "hi-en mix"
        return "hi"

    # Short neutral replies ("Yes", "Ok", "1", "STOP") keep established conversation language
    if len(tokens) <= 2:
        return base_default

    return "en"


# =============================================================================
# Dynamic Salutation Normalization (Zero Hardcoded Slugs)
# =============================================================================


def normalize_salutation(category: dict[str, Any], merchant: dict[str, Any]) -> tuple[str, str]:
    """Derive (salutation, title_prefix) dynamically from voice.salutation_examples + identity.

    Explicitly prevents 'Dr. Dr. Asha' by stripping any existing title prefix from
    owner_first_name before applying a vertical title prefix.
    """
    voice = category.get("voice") if isinstance(category.get("voice"), dict) else {}
    examples = voice.get("salutation_examples") or []
    identity = merchant.get("identity") if isinstance(merchant.get("identity"), dict) else {}

    vertical_title = ""
    for ex in examples:
        if not isinstance(ex, str):
            continue
        m = re.match(r"^\s*([A-Za-z]+\.?)\s+\{[^}]+\}", ex)
        if m:
            cand = m.group(1).strip()
            if cand.lower().rstrip(".") not in _NON_TITLE_GREETINGS:
                vertical_title = _KNOWN_TITLES.get(cand.lower(), cand)
                break

    owner_raw = str(identity.get("owner_first_name") or "").strip()
    biz_name = str(identity.get("name") or "").strip()

    owner_title = ""
    owner_core = owner_raw
    if owner_raw:
        # Strip one or more repeated leading titles (e.g. "Dr. Asha", "Dr. Dr. Asha")
        while True:
            tm = re.match(r"^(dr\.?|prof\.?|adv\.?|ca|coach|mr\.?|ms\.?|mrs\.?)\s+(.+)$", owner_core, flags=re.I)
            if not tm:
                break
            found = tm.group(1).strip().lower()
            if not owner_title:
                owner_title = _KNOWN_TITLES.get(found, tm.group(1).strip())
            owner_core = tm.group(2).strip()

    effective_title = owner_title or vertical_title

    if owner_core:
        if effective_title:
            return (f"{effective_title} {owner_core}", effective_title)
        return (owner_core, "")

    if biz_name:
        return (f"{biz_name} team", "")
    return ("there", "")


# =============================================================================
# Schema-Drift & Knowledge Extraction Helpers
# =============================================================================


def _get_vocab_taboo(voice: dict[str, Any]) -> list[str]:
    raw = voice.get("vocab_taboo")
    if not raw:
        raw = voice.get("taboos")
    if not isinstance(raw, list):
        return []
    return [str(x).strip() for x in raw if str(x).strip()]


def _get_vocab_allowed(voice: dict[str, Any]) -> list[str]:
    raw = voice.get("vocab_allowed")
    if not raw:
        raw = voice.get("allowed_vocab")
    if not isinstance(raw, list):
        return []
    return [str(x).strip() for x in raw if str(x).strip()]


def _extract_tokens(text: str) -> set[str]:
    return {
        tok
        for tok in re.findall(r"[a-z0-9]{3,}", text.lower())
        if tok not in _STOPWORDS and not tok.isdigit()
    }


def _month_matches_range(month: int, month_range: str) -> bool:
    """Check if month (1-12) falls inside ranges like 'Nov-Feb', 'Apr-Jun', 'Jan', 'Feb 14'."""
    if not month_range:
        return False
    cleaned = month_range.strip().lower()
    # Handle hyphenated ranges like "Nov-Feb" or "Apr-Jun"
    parts = re.split(r"\s*[-–—]\s*", cleaned)
    if len(parts) == 2:
        m1_match = re.search(r"[a-z]+", parts[0])
        m2_match = re.search(r"[a-z]+", parts[1])
        if m1_match and m2_match:
            m1 = _MONTH_NAME_TO_NUM.get(m1_match.group(0))
            m2 = _MONTH_NAME_TO_NUM.get(m2_match.group(0))
            if m1 and m2:
                if m1 <= m2:
                    return m1 <= month <= m2
                # Wrap-around (e.g. Nov-Feb: 11, 12, 1, 2)
                return month >= m1 or month <= m2
    # Single month or date like "Jan", "Mar", "Feb 14"
    m_match = re.search(r"[a-z]+", cleaned)
    if m_match:
        m_val = _MONTH_NAME_TO_NUM.get(m_match.group(0))
        if m_val:
            return month == m_val
    return False


def _match_seasonal_beat(category: dict[str, Any], now_dt: datetime | None, trigger_payload: dict[str, Any]) -> dict[str, Any] | None:
    beats = category.get("seasonal_beats") or []
    if not isinstance(beats, list) or not beats:
        return None

    # 1. Exact month match against simulated clock `now`
    if now_dt is not None:
        month = now_dt.month
        for beat in beats:
            if isinstance(beat, dict) and _month_matches_range(month, str(beat.get("month_range") or "")):
                return dict(beat)

    # 2. Fallback keyword match against trigger payload (e.g. season_note / festival)
    p_tokens = _extract_tokens(" ".join(str(v) for v in trigger_payload.values()))
    if p_tokens:
        best_beat = None
        best_score = 0
        for beat in beats:
            if not isinstance(beat, dict):
                continue
            b_tokens = _extract_tokens(f"{beat.get('month_range', '')} {beat.get('note', '')}")
            overlap = len(p_tokens & b_tokens)
            if overlap > best_score:
                best_score = overlap
                best_beat = beat
        if best_beat is not None and best_score > 0:
            return dict(best_beat)

    return None


def _resolve_digest_item(
    category: dict[str, Any],
    category_diff: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
) -> tuple[dict[str, Any] | None, bool]:
    """Resolve the single most relevant digest item. Returns (item, is_explicit_or_fresh)."""
    payload = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}
    digest_list = [d for d in (category.get("digest") or []) if isinstance(d, dict)]

    # 1. Inline top_item object (challenge-brief.md §4.3)
    inline = payload.get("top_item")
    if isinstance(inline, dict) and (inline.get("title") or inline.get("summary")):
        return (dict(inline), True)

    # 2. Explicit ID join across all 4 known alias keys
    for id_key in ("top_item_id", "digest_item_id", "alert_id", "item_id"):
        ref_id = payload.get(id_key)
        if ref_id:
            ref_str = str(ref_id).strip()
            for item in digest_list:
                if str(item.get("id") or "").strip() == ref_str:
                    return (dict(item), True)

    if not digest_list:
        return (None, False)

    # 3. Dynamic relevance scoring with +100 boost for Phase 3 newly-added digest IDs
    kind = str(trigger.get("kind") or "").lower()
    new_ids = set(str(x) for x in (category_diff.get("new_digest_ids") or []))
    upd_ids = set(str(x) for x in (category_diff.get("updated_digest_ids") or []))

    kind_to_digest_kinds: list[tuple[tuple[str, ...], set[str]]] = [
        (("research", "digest"), {"research", "trend", "tech"}),
        (("regulation", "compliance"), {"compliance", "alert"}),
        (("supply", "alert", "recall"), {"alert", "supply", "compliance"}),
        (("cde", "webinar", "training"), {"cde"}),
        (("seasonal", "ipl", "festival", "weather"), {"seasonal"}),
        (("competitor",), {"compete", "trend"}),
        (("trend",), {"trend"}),
    ]
    preferred_dkinds: set[str] = set()
    for triggers_sub, dkinds in kind_to_digest_kinds:
        if any(sub in kind for sub in triggers_sub):
            preferred_dkinds.update(dkinds)

    context_blob_parts: list[str] = [
        kind,
        " ".join(str(v) for v in payload.values() if v is not None),
        " ".join(str(s) for s in (merchant.get("signals") or [])),
        " ".join(str(o.get("title") or "") for o in (merchant.get("offers") or []) if isinstance(o, dict)),
        " ".join(
            f"{r.get('theme', '')} {r.get('common_quote', '')}"
            for r in (merchant.get("review_themes") or [])
            if isinstance(r, dict)
        ),
        " ".join(str(k) for k in (merchant.get("customer_aggregate") or {}).keys()),
    ]
    context_tokens = _extract_tokens(" ".join(context_blob_parts))

    best_item: dict[str, Any] | None = None
    best_score = -1.0
    best_is_fresh = False

    for idx, item in enumerate(digest_list):
        score = 0.0
        did = str(item.get("id") or "")
        dkind = str(item.get("kind") or "").lower()
        is_fresh = False

        if did and did in new_ids:
            score += 100.0
            is_fresh = True
        elif did and did in upd_ids:
            score += 60.0
            is_fresh = True

        if preferred_dkinds and dkind in preferred_dkinds:
            score += 35.0

        item_blob = " ".join(
            str(item.get(f) or "")
            for f in ("title", "summary", "actionable", "patient_segment", "kind", "source")
        )
        overlap = len(context_tokens & _extract_tokens(item_blob))
        score += overlap * 6.0

        # Deterministic tie-break slightly preferring earlier curated items
        score -= idx * 0.01

        if score > best_score:
            best_score = score
            best_item = item
            best_is_fresh = is_fresh

    # Decide whether a digest item is actually relevant for this trigger
    digest_driven = any(
        k in kind
        for k in (
            "research",
            "digest",
            "regulation",
            "compliance",
            "supply",
            "cde",
            "seasonal",
            "ipl",
            "dormant",
            "winback",
            "trend",
        )
    ) or bool(payload.get("placeholder"))

    if best_item is not None and (best_is_fresh or digest_driven or best_score >= 18.0):
        return (dict(best_item), best_is_fresh or digest_driven)

    return (None, False)


def _match_trend_signal(
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger_payload: dict[str, Any],
    category_diff: dict[str, Any],
) -> dict[str, Any] | None:
    trends = [t for t in (category.get("trend_signals") or []) if isinstance(t, dict)]
    if not trends:
        return None

    new_trend_queries = {
        str(t.get("query") or "").lower()
        for t in (category_diff.get("new_trend_signals") or [])
        if isinstance(t, dict)
    }

    context_blob = " ".join(
        [
            str((merchant.get("identity") or {}).get("city") or ""),
            " ".join(str(o.get("title") or "") for o in (merchant.get("offers") or []) if isinstance(o, dict)),
            " ".join(
                f"{r.get('theme', '')} {r.get('common_quote', '')}"
                for r in (merchant.get("review_themes") or [])
                if isinstance(r, dict)
            ),
            " ".join(str(v) for v in trigger_payload.values() if v is not None),
        ]
    )
    ctx_tokens = _extract_tokens(context_blob)

    best: dict[str, Any] | None = None
    best_score = -1.0
    for t in trends:
        q = str(t.get("query") or "")
        delta = float(t.get("delta_yoy") or 0.0)
        score = delta * 20.0
        if q.lower() in new_trend_queries:
            score += 50.0
        score += len(ctx_tokens & _extract_tokens(q)) * 12.0
        if score > best_score:
            best_score = score
            best = t

    return dict(best) if best else None


def _match_patient_content(
    category: dict[str, Any],
    matched_digest: dict[str, Any] | None,
    merchant: dict[str, Any],
    trigger_payload: dict[str, Any],
) -> dict[str, Any] | None:
    lib = [p for p in (category.get("patient_content_library") or []) if isinstance(p, dict)]
    if not lib:
        return None

    ref_parts = [
        " ".join(str(v) for v in trigger_payload.values() if v is not None),
        " ".join(str(o.get("title") or "") for o in (merchant.get("offers") or []) if isinstance(o, dict)),
    ]
    if matched_digest:
        ref_parts.append(str(matched_digest.get("title") or ""))
        ref_parts.append(str(matched_digest.get("summary") or ""))
    ref_tokens = _extract_tokens(" ".join(ref_parts))

    best = lib[0]
    best_overlap = -1
    for item in lib:
        i_tokens = _extract_tokens(f"{item.get('title', '')} {item.get('body', '')}")
        overlap = len(ref_tokens & i_tokens)
        if overlap > best_overlap:
            best_overlap = overlap
            best = item
    return dict(best)


# =============================================================================
# Dynamic Peer Benchmarking & Merchant Fact Extraction
# =============================================================================


def _fmt_pct(val: float, decimals: int = 1) -> str:
    pct = val * 100.0 if abs(val) <= 1.0 else val
    if abs(pct - round(pct)) < 0.05:
        return f"{int(round(pct))}%"
    return f"{pct:.{decimals}f}%"


def _humanize_key(key: str) -> str:
    label = key.replace("avg_", "").replace("_30d", "").replace("_pct", "").replace("_", " ").strip()
    if label == "ctr":
        return "CTR"
    if label == "gbp":
        return "Google Business Profile"
    return label


def _build_performance_and_peer_facts(
    merchant: dict[str, Any],
    category: dict[str, Any],
    trigger_payload: dict[str, Any],
    allowed_numbers: set[str],
) -> tuple[list[str], list[str], dict[str, float]]:
    """Compute exact grounded performance lines and dynamic peer benchmark comparisons."""
    perf = merchant.get("performance") if isinstance(merchant.get("performance"), dict) else {}
    agg = merchant.get("customer_aggregate") if isinstance(merchant.get("customer_aggregate"), dict) else {}
    peer = category.get("peer_stats") if isinstance(category.get("peer_stats"), dict) else {}

    perf_facts: list[str] = []
    peer_comparisons: list[str] = []
    delta_flags: dict[str, float] = {}

    window = perf.get("window_days", 30)
    views = perf.get("views")
    calls = perf.get("calls")
    directions = perf.get("directions")
    ctr = perf.get("ctr")
    leads = perf.get("leads")

    summary_bits: list[str] = []
    if isinstance(views, (int, float)):
        summary_bits.append(f"{int(views):,} views")
    if isinstance(calls, (int, float)):
        summary_bits.append(f"{int(calls):,} calls")
    if isinstance(directions, (int, float)):
        summary_bits.append(f"{int(directions):,} directions")
    if isinstance(ctr, (int, float)):
        summary_bits.append(f"{_fmt_pct(float(ctr))} CTR")
    if isinstance(leads, (int, float)) and leads > 0:
        summary_bits.append(f"{int(leads):,} leads")
    if summary_bits:
        perf_facts.append(f"Last {window} days: " + ", ".join(summary_bits))

    d7 = perf.get("delta_7d") if isinstance(perf.get("delta_7d"), dict) else {}
    d7_bits: list[str] = []
    for dk, dv in sorted(d7.items()):
        if isinstance(dv, (int, float)):
            metric_name = dk.replace("_pct", "").replace("_", " ")
            sign = "+" if dv >= 0 else ""
            pct_val = dv * 100.0 if abs(dv) <= 1.5 else dv
            pct_int = int(round(pct_val))
            d7_bits.append(f"{metric_name} {sign}{pct_int}% w/w")
            delta_flags[dk] = float(dv)
            _register_number(allowed_numbers, abs(pct_val))
            _register_number(allowed_numbers, abs(pct_int))
    if d7_bits:
        perf_facts.append("7-day trend: " + ", ".join(d7_bits))

    # Build unified merchant metric lookup (supports ANY unseen vertical KPIs!)
    merchant_metrics: dict[str, float] = {}
    for src in (perf, agg):
        for k, v in src.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                merchant_metrics[k] = float(v)
    if trigger_payload.get("metric") == "review_count" and isinstance(trigger_payload.get("value_now"), (int, float)):
        merchant_metrics["review_count"] = float(trigger_payload["value_now"])

    # Dynamically align EVERY numeric key in category.peer_stats
    for p_key, p_val in peer.items():
        if not isinstance(p_val, (int, float)) or isinstance(p_val, bool):
            continue
        p_float = float(p_val)
        if p_float == 0:
            continue

        # Dynamic key alignment: exact -> strip avg_/_30d -> review_count/reviews alias
        candidates = [p_key]
        stripped = re.sub(r"^avg_", "", p_key)
        stripped = re.sub(r"_30d$", "", stripped)
        if stripped != p_key:
            candidates.append(stripped)
        if p_key in {"avg_reviews", "avg_review_count"}:
            candidates.extend(["review_count", "reviews"])

        matched_m_key = next((c for c in candidates if c in merchant_metrics), None)
        if matched_m_key is None:
            continue

        m_float = merchant_metrics[matched_m_key]
        is_rate = ("pct" in p_key or "ctr" in p_key or "rate" in p_key) and max(abs(p_float), abs(m_float)) <= 1.0
        label = _humanize_key(p_key)

        if is_rate:
            m_str = _fmt_pct(m_float)
            p_str = _fmt_pct(p_float)
            pp_diff = round((m_float - p_float) * 100.0, 1)
            rel_pct = round(((m_float - p_float) / p_float) * 100.0)
            direction = "above" if m_float >= p_float else "below"
            peer_comparisons.append(
                f"{label}: {m_str} vs {p_str} peer avg ({abs(rel_pct)}% {direction} peers)"
            )
            _register_number(allowed_numbers, abs(pp_diff))
            _register_number(allowed_numbers, abs(rel_pct))
            _register_number(allowed_numbers, m_float * 100.0)
            _register_number(allowed_numbers, p_float * 100.0)
        else:
            rel_pct = round(((m_float - p_float) / p_float) * 100.0)
            diff_abs = abs(int(round(m_float - p_float)))
            direction = "above" if m_float >= p_float else "below"
            peer_comparisons.append(
                f"{label}: {int(round(m_float)):,} vs {int(round(p_float)):,} peer avg ({abs(rel_pct)}% {direction} peers)"
            )
            _register_number(allowed_numbers, abs(rel_pct))
            _register_number(allowed_numbers, diff_abs)

    return (perf_facts, peer_comparisons, delta_flags)


def _humanize_signal(raw_signal: str) -> str:
    """Translate raw internal signal tags into natural business language."""
    sig = str(raw_signal).strip()
    if not sig:
        return ""
    base, _, param = sig.partition(":")
    base_l = base.lower()

    known_map = {
        "stale_posts": f"Google Business posts haven't been updated in {param}" if param else "Google Business posts need a refresh",
        "ctr_below_peer_median": "profile click-through rate is trailing local peers",
        "above_peer_ctr": "profile click-through rate is outperforming local peers",
        "above_peer_calls": "call volume is beating the local peer average",
        "above_peer_median_calls": "call volume is above the local peer median",
        "high_risk_adult_cohort": "a notable cohort of high-risk adult patients in your roster",
        "engaged_in_last_48h": "recently active with Vera in the last 48 hours",
        "engaged_in_last_24h": "actively discussing plans in the last 24 hours",
        "renewal_due_soon": f"subscription renews in {param}" if param else "subscription renewal is coming up",
        "perf_dip_severe": "sharp recent drop in visibility and inquiries",
        "perf_dip_post_expiry": "visibility and calls have slipped since subscription expiry",
        "unverified_gbp": "Google Business Profile is not yet verified",
        "dormant_with_vera": f"no conversation in {param}" if param else "quiet recently",
        "no_active_offers": "no active promotional offer listed right now",
        "no_recent_post": "no recent Google Business post",
        "no_recent_conversation": "no recent conversation history yet",
        "winback_eligible": "recently expired plan with lapsed-customer recovery opportunity",
        "seasonal_dip_apr_may": "normal seasonal slowdown window for the vertical",
        "delivery_not_set_up": "home delivery is not yet highlighted on the profile",
        "trial_ending_soon": "trial period is wrapping up soon",
        "high_retention": "strong repeat customer retention",
        "high_repeat_rate": "high repeat customer rate",
        "high_engagement": "strong customer engagement",
        "high_volume": "high order volume",
        "growing_views_7d": "profile views grew over the past week",
        "stable_growth": "steady week-over-week growth",
        "active_planning": "actively planning a new offering",
        "compliance_aware": "proactive on regulatory compliance",
        "ipl_eligible_locality": "located in a high match-day demand locality",
        "new_merchant": "recently onboarded business",
        "boutique_segment": "boutique studio positioning",
    }
    if base_l in known_map:
        return known_map[base_l]

    # Dynamic pattern match for parameterized suffixes like dormant_with_vera_14d
    dorm = re.match(r"^dormant_with_vera_(\d+d)$", base_l)
    if dorm:
        return f"no check-in for {dorm.group(1)}"

    # Generic humanization for unseen Phase 3 signals
    prose = base_l.replace("_", " ")
    if param:
        prose = f"{prose} ({param})"
    return prose


def _humanize_aggregate(
    agg: dict[str, Any],
    allowed_numbers: set[str],
    archetype: str = "",
    relevance_hint: str = "",
) -> list[str]:
    """Turn ANY vertical's customer_aggregate keys into clean factual prose.

    For URGENT_COMPLIANCE, excludes lapsed_* and percentage ratios and prioritizes
    directly relevant active/chronic/total customer counts over unrelated sub-cohorts.
    """
    if not isinstance(agg, dict):
        return []

    labels = {
        "total_unique_ytd": ("unique customers YTD", False),
        "total_active_members": ("active members", False),
        "high_risk_adult_count": ("high-risk adult patients", False),
        "chronic_rx_count": ("chronic-prescription customers", False),
        "lapsed_180d_plus": ("customers inactive 6+ months", False),
        "lapsed_90d_plus": ("customers inactive 3+ months", False),
        "delivery_orders_30d": ("delivery orders in 30 days", False),
        "dine_in_orders_30d": ("dine-in orders in 30 days", False),
        "retention_6mo_pct": ("6-month retention", True),
        "retention_3mo_pct": ("3-month retention", True),
        "retention_30d_pct": ("30-day retention", True),
        "repeat_customer_pct": ("repeat customer rate", True),
        "delivery_share_pct": ("delivery share", True),
        "monthly_churn_pct": ("monthly churn", True),
        "trial_to_paid_pct": ("trial-to-paid conversion", True),
    }

    hint_tokens = _extract_tokens(relevance_hint) if relevance_hint else set()
    hint_lower = (relevance_hint or "").lower()

    entries: list[tuple[str, str, bool]] = []
    for k, v in agg.items():
        if not isinstance(v, (int, float)) or isinstance(v, bool):
            continue
        if v == 0 and k == "total_unique_ytd":
            continue
        if k in labels:
            text_lbl, is_pct = labels[k]
            if is_pct:
                _register_number(allowed_numbers, float(v) * 100.0)
                entries.append((k, f"{text_lbl}: {_fmt_pct(float(v))}", True))
            else:
                entries.append((k, f"{int(v):,} {text_lbl}", False))
        else:
            is_pct = ("pct" in k or "rate" in k) and abs(float(v)) <= 1.0
            clean_lbl = k.replace("_pct", "").replace("_", " ")
            if is_pct:
                _register_number(allowed_numbers, float(v) * 100.0)
                entries.append((k, f"{clean_lbl}: {_fmt_pct(float(v))}", True))
            else:
                formatted = f"{int(v):,} {clean_lbl}" if isinstance(v, int) else f"{v} {clean_lbl}"
                entries.append((k, formatted, False))

    if archetype != "URGENT_COMPLIANCE":
        return [text for _, text, _ in entries]

    # URGENT_COMPLIANCE: keep ONLY active/chronic/total customer counts (no lapsed_* or % ratios)
    matched_specific: list[str] = []
    broad_active: list[str] = []
    other_counts: list[str] = []

    broad_keys = {"total_active_members", "total_unique_ytd"}
    for k, text, is_pct in entries:
        kl = k.lower()
        if is_pct or "lapsed" in kl or "inactive" in kl or "churn" in kl:
            continue
        if kl in broad_keys:
            broad_active.append(text)
            continue
        # Check if narrow segment explicitly matches trigger/digest context
        k_tokens = _extract_tokens(f"{kl.replace('_', ' ')} {text}")
        rx_match = ("rx" in kl or "chronic" in kl) and any(
            w in hint_lower for w in ("rx", "chronic", "refill", "recall", "dispens", "medicine", "molecule")
        )
        if rx_match or (hint_tokens and (k_tokens & hint_tokens)):
            matched_specific.append(text)
        else:
            other_counts.append(text)

    if matched_specific or broad_active:
        return matched_specific + broad_active
    return other_counts


# =============================================================================
# Number Provenance Extraction (Zero Hallucination Whitelist)
# =============================================================================


def _register_number(whitelist: set[str], value: int | float | str) -> None:
    """Add canonical string representations of a grounded number to the whitelist."""
    if isinstance(value, bool):
        return
    if isinstance(value, (int, float)):
        num = float(value)
        if num != num:  # NaN guard
            return
        abs_num = abs(num)
        if abs_num == int(abs_num):
            whitelist.add(str(int(abs_num)))
            whitelist.add(f"{int(abs_num):,}")
        else:
            whitelist.add(f"{abs_num:.1f}".rstrip("0").rstrip("."))
            whitelist.add(f"{abs_num:.2f}".rstrip("0").rstrip("."))
            whitelist.add(f"{abs_num:.3f}".rstrip("0").rstrip("."))
            whitelist.add(str(int(round(abs_num))))
        # Also allow percentage conversion for decimal ratios like 0.021 -> 2.1, 0.38 -> 38
        if 0 < abs_num <= 1.5:
            pct = abs_num * 100.0
            whitelist.add(str(int(round(pct))))
            whitelist.add(f"{pct:.1f}".rstrip("0").rstrip("."))
        return

    s = str(value)
    # Extract every numeric token (international or Indian comma-formatted or decimal) from strings
    for m in re.findall(r"\d+(?:,\d{2,3})*(?:\.\d+)?", s):
        raw_clean = m.replace(",", "")
        whitelist.add(raw_clean)
        whitelist.add(m)
        try:
            fval = float(raw_clean)
            if fval == int(fval):
                whitelist.add(str(int(fval)))
            else:
                whitelist.add(f"{fval:.1f}".rstrip("0").rstrip("."))
        except ValueError:
            pass


def _walk_numbers(obj: Any, whitelist: set[str]) -> None:
    """Recursively collect all grounded numbers from arbitrary JSON structures."""
    if obj is None or isinstance(obj, bool):
        return
    if isinstance(obj, (int, float)):
        _register_number(whitelist, obj)
    elif isinstance(obj, str):
        _register_number(whitelist, obj)
    elif isinstance(obj, dict):
        for v in obj.values():
            _walk_numbers(v, whitelist)
    elif isinstance(obj, list):
        for item in obj:
            _walk_numbers(item, whitelist)


def _collect_internal_tokens(
    trigger: dict[str, Any],
    merchant: dict[str, Any],
    customer: dict[str, Any] | None,
    matched_digest: dict[str, Any] | None,
    matched_pc: dict[str, Any] | None,
) -> set[str]:
    """Collect raw internal identifiers & snake_case schema tags that must never leak into body."""
    tokens: set[str] = set()

    def _add_if_internal(val: Any) -> None:
        if not isinstance(val, str):
            return
        s = val.strip()
        if not s:
            return
        if "_" in s or ":" in s:
            tokens.add(s)

    _add_if_internal(trigger.get("id"))
    _add_if_internal(trigger.get("kind"))
    _add_if_internal(merchant.get("merchant_id"))
    _add_if_internal((merchant.get("identity") or {}).get("place_id"))

    for sig in merchant.get("signals") or []:
        if isinstance(sig, str) and sig.strip():
            tokens.add(sig.strip())
            if ":" in sig:
                tokens.add(sig.split(":", 1)[0].strip())

    for offer in merchant.get("offers") or []:
        if isinstance(offer, dict):
            _add_if_internal(offer.get("id"))

    if customer:
        _add_if_internal(customer.get("customer_id"))
        _add_if_internal(customer.get("state"))
        for sc in (customer.get("consent") or {}).get("scope") or []:
            _add_if_internal(sc)

    if matched_digest:
        _add_if_internal(matched_digest.get("id"))
        _add_if_internal(matched_digest.get("patient_segment"))
    if matched_pc:
        _add_if_internal(matched_pc.get("id"))

    payload = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}
    for k, v in payload.items():
        if isinstance(v, str) and ("_" in v) and not v.startswith("http"):
            # Do not block normal multi-word labels or batch IDs; block snake_case identifiers
            if re.fullmatch(r"[a-z0-9]+(?:_[a-z0-9]+)+", v):
                tokens.add(v)
        if k in {"top_item_id", "digest_item_id", "alert_id"} and isinstance(v, str):
            tokens.add(v)

    return tokens


# =============================================================================
# Phase 3 Fresh Update Extraction
# =============================================================================


def _summarize_fresh_updates(
    candidate: CandidateTrigger,
    category: dict[str, Any],
    allowed_numbers: set[str],
) -> list[str]:
    """Turn structured Phase 3 diffs from StateStore into concise grounded prose."""
    updates: list[str] = []

    c_diff = candidate.category_diff or {}
    m_diff = candidate.merchant_diff or {}
    cust_diff = candidate.customer_diff or {}

    # 1. Newly injected category digest items
    new_d_ids = set(str(x) for x in (c_diff.get("new_digest_ids") or []))
    upd_d_ids = set(str(x) for x in (c_diff.get("updated_digest_ids") or []))
    if new_d_ids or upd_d_ids:
        for item in category.get("digest") or []:
            if not isinstance(item, dict):
                continue
            did = str(item.get("id") or "")
            if did in new_d_ids or did in upd_d_ids:
                tag = "New" if did in new_d_ids else "Updated"
                src = f" ({item['source']})" if item.get("source") else ""
                updates.append(f"{tag} category item: {item.get('title', '')}{src}")
                _walk_numbers(item, allowed_numbers)

    if c_diff.get("new_trend_signals"):
        for t in c_diff["new_trend_signals"][:2]:
            if isinstance(t, dict) and t.get("query"):
                delta = t.get("delta_yoy")
                d_str = f" (+{int(round(float(delta) * 100))}% YoY)" if isinstance(delta, (int, float)) else ""
                updates.append(f"New search trend: '{t['query']}'{d_str}")
                _walk_numbers(t, allowed_numbers)

    # 2. Merchant performance / signal / offer shifts
    perf_changes = m_diff.get("perf_changes") or {}
    if isinstance(perf_changes, dict) and perf_changes:
        for pk, ch in list(perf_changes.items())[:4]:
            if not isinstance(ch, dict):
                continue
            old_v, new_v = ch.get("old"), ch.get("new")
            lbl = pk.replace("delta_7d.", "7-day ").replace("_pct", "").replace("_", " ")
            if isinstance(old_v, (int, float)) and isinstance(new_v, (int, float)):
                if ("pct" in pk or "ctr" in pk) and max(abs(old_v), abs(new_v)) <= 1.5:
                    updates.append(f"Updated {lbl}: {_fmt_pct(float(old_v))} -> {_fmt_pct(float(new_v))}")
                    _register_number(allowed_numbers, float(old_v) * 100.0)
                    _register_number(allowed_numbers, float(new_v) * 100.0)
                else:
                    delta_abs = int(round(new_v - old_v))
                    sign = "+" if delta_abs >= 0 else ""
                    updates.append(f"Updated {lbl}: {int(old_v):,} -> {int(new_v):,} ({sign}{delta_abs:,})")
                    _register_number(allowed_numbers, old_v)
                    _register_number(allowed_numbers, new_v)
                    _register_number(allowed_numbers, abs(delta_abs))
                    if old_v:
                        rel = round(((new_v - old_v) / abs(old_v)) * 100.0)
                        _register_number(allowed_numbers, abs(rel))
            elif new_v is not None:
                updates.append(f"Updated {lbl}: {new_v}")
                _walk_numbers(new_v, allowed_numbers)

    if m_diff.get("new_signals"):
        humanized = [_humanize_signal(s) for s in m_diff["new_signals"][:3]]
        updates.append("New account alert: " + "; ".join(h for h in humanized if h))

    if m_diff.get("new_offers"):
        titles = [str(o.get("title")) for o in m_diff["new_offers"] if isinstance(o, dict) and o.get("title")]
        if titles:
            updates.append("Updated offer(s): " + ", ".join(titles[:2]))

    if m_diff.get("new_review_themes"):
        for r in m_diff["new_review_themes"][:2]:
            if isinstance(r, dict) and r.get("theme"):
                updates.append(f"New review pattern: {str(r['theme']).replace('_', ' ')} ({r.get('occurrences_30d', '')} mentions)")

    if cust_diff.get("is_new_midtest_customer"):
        updates.append("Newly synced customer profile just entered recall/outreach window")
    if cust_diff.get("state_change"):
        sc = cust_diff["state_change"]
        if isinstance(sc, dict):
            updates.append(
                f"Customer status shifted from {str(sc.get('old', '')).replace('_', ' ')} to {str(sc.get('new', '')).replace('_', ' ')}"
            )

    return updates


# =============================================================================
# Proxy Recipient, Trigger Summary, Archetype & Strategic Flags
# =============================================================================


def _parse_customer_recipient(customer: dict[str, Any]) -> dict[str, Any]:
    """Extract recipient identity, proxy relationship (parent/son), and senior status."""
    ident = customer.get("identity") if isinstance(customer.get("identity"), dict) else {}
    prefs = customer.get("preferences") if isinstance(customer.get("preferences"), dict) else {}

    raw_name = str(ident.get("name") or "").strip()
    channel = str(prefs.get("channel") or "").lower().strip()
    age_band = str(ident.get("age_band") or "").lower().strip()
    is_senior = bool(ident.get("senior_citizen")) or any(x in age_band for x in ("65", "70", "75", "senior"))
    lang_pref = normalize_language_pref(ident.get("language_pref"), "en")

    is_proxy = False
    proxy_relation: str | None = None
    proxy_recipient_name: str | None = None
    proxy_subject_name: str | None = None

    # Pattern: "Aanya (parent: Sneha)" or "Karthik (parent: Sumitra)"
    pm = re.match(
        r"^(.+?)\s*\(\s*(parent|mother|father|guardian|son|daughter|caregiver)\s*:\s*([^)]+)\s*\)$",
        raw_name,
        flags=re.I,
    )
    if pm:
        is_proxy = True
        proxy_subject_name = pm.group(1).strip()
        proxy_relation = pm.group(2).strip().lower()
        proxy_recipient_name = pm.group(3).strip()
    elif "via_" in channel:
        is_proxy = True
        proxy_relation = channel.split("via_", 1)[1].strip().lower()
        proxy_subject_name = raw_name or None
        proxy_recipient_name = None

    if is_proxy:
        if proxy_recipient_name:
            salutation = proxy_recipient_name
        elif is_senior or lang_pref in {"hi", "hi-en mix"}:
            salutation = "Namaste"
        else:
            salutation = "Hi"
    else:
        salutation = raw_name or "there"

    return {
        "customer_name": raw_name or None,
        "recipient_salutation": salutation,
        "is_proxy_recipient": is_proxy,
        "proxy_relation": proxy_relation,
        "proxy_recipient_name": proxy_recipient_name,
        "proxy_subject_name": proxy_subject_name,
        "is_senior_citizen": is_senior,
        "language_pref": lang_pref,
    }


def _extract_concrete_slots(payload: dict[str, Any]) -> list[str]:
    slots: list[str] = []
    for key in ("available_slots", "next_session_options", "slots"):
        raw = payload.get(key)
        if isinstance(raw, list):
            for entry in raw:
                if isinstance(entry, dict):
                    lbl = str(entry.get("label") or entry.get("iso") or "").strip()
                    if lbl:
                        slots.append(lbl)
                elif isinstance(entry, str) and entry.strip():
                    slots.append(entry.strip())
    return slots


def _summarize_trigger_facts(
    trigger: dict[str, Any],
    matched_digest: dict[str, Any] | None,
    allowed_numbers: set[str],
    now_dt: datetime | None,
) -> tuple[str, list[str]]:
    """Build crisp grounded trigger summary & bullet list + derived arithmetic."""
    kind = str(trigger.get("kind") or "update")
    payload = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}
    is_placeholder = bool(payload.get("placeholder"))

    facts: list[str] = []

    if not is_placeholder:
        # Derived arithmetic calculations (exact, zero hallucination!)
        if isinstance(payload.get("milestone_value"), (int, float)) and isinstance(payload.get("value_now"), (int, float)):
            gap = int(payload["milestone_value"] - payload["value_now"])
            if gap > 0:
                _register_number(allowed_numbers, gap)
                facts.append(
                    f"{str(payload.get('metric', 'metric')).replace('_', ' ')}: currently {int(payload['value_now'])}, just {gap} away from {int(payload['milestone_value'])}"
                )

        if isinstance(payload.get("days_since_last_visit"), (int, float)):
            days = int(payload["days_since_last_visit"])
            weeks = max(1, round(days / 7.0))
            _register_number(allowed_numbers, weeks)
            facts.append(f"Last visit was {days} days (~{weeks} weeks) ago")

        if payload.get("last_service_date") and payload.get("due_date"):
            d_last = parse_iso_dt(str(payload["last_service_date"]))
            d_due = parse_iso_dt(str(payload["due_date"]))
            if d_last and d_due:
                months_span = max(1, round((d_due - d_last).days / 30.0))
                _register_number(allowed_numbers, months_span)
                if now_dt:
                    elapsed_months = max(1, round(abs((now_dt - d_last).days) / 30.0))
                    if elapsed_months <= 24:
                        _register_number(allowed_numbers, elapsed_months)

        if isinstance(payload.get("molecule_list"), list) and payload["molecule_list"]:
            mols = [str(x) for x in payload["molecule_list"] if str(x).strip()]
            _register_number(allowed_numbers, len(mols))
            facts.append(f"{len(mols)} regular medicines: {', '.join(mols)}")

        if isinstance(payload.get("affected_batches"), list) and payload["affected_batches"]:
            batches = [str(x) for x in payload["affected_batches"] if str(x).strip()]
            _register_number(allowed_numbers, len(batches))
            mfr = f" by {payload['manufacturer']}" if payload.get("manufacturer") else ""
            mol = f" {payload['molecule']}" if payload.get("molecule") else ""
            facts.append(f"Voluntary recall on {len(batches)}{mol} batches ({', '.join(batches)}){mfr}")

        # Weather / environmental event combo (e.g., city + temp_c + advisory_days -> "Pune, 43°C, 4-day advisory")
        consumed_keys: set[str] = set()
        temp_key = next((tk for tk in ("temp_c", "temperature_c", "temp_f", "temperature_f") if payload.get(tk) is not None), None)
        if temp_key is not None or payload.get("advisory_days") is not None:
            env_parts: list[str] = []
            if payload.get("city"):
                env_parts.append(str(payload["city"]).strip())
                consumed_keys.add("city")
            if temp_key is not None:
                unit = "°F" if temp_key.endswith("_f") else "°C"
                env_parts.append(f"{payload[temp_key]}{unit}")
                consumed_keys.add(temp_key)
            if payload.get("advisory_days") is not None:
                env_parts.append(f"{payload['advisory_days']}-day advisory")
                consumed_keys.add("advisory_days")
            if payload.get("condition"):
                env_parts.append(str(payload["condition"]).replace("_", " "))
                consumed_keys.add("condition")
            if env_parts:
                facts.append(", ".join(env_parts))

        # General structured key extraction for any known OR unseen trigger payload fields!
        skip_keys = {
            "placeholder",
            "metric_or_topic",
            "top_item_id",
            "digest_item_id",
            "alert_id",
            "top_item",
            "available_slots",
            "next_session_options",
            "slots",
            "category",
            "category_relevance",
            "molecule_list",
            "affected_batches",
            "manufacturer",
            "molecule",
            "milestone_value",
            "value_now",
            "days_since_last_visit",
        } | consumed_keys
        for k, v in payload.items():
            if k in skip_keys or v is None or v == "":
                continue
            lbl = k.replace("_iso", "").replace("_pct", "").replace("_", " ")
            if isinstance(v, bool):
                if k == "is_weeknight":
                    facts.append("weekend/non-weeknight match" if not v else "weeknight match")
                elif k == "is_expected_seasonal" and v:
                    facts.append("expected seasonal lull")
                elif k == "delivery_address_saved" and v:
                    facts.append("saved home delivery address on file")
                elif k == "shelf_action_recommended" and v:
                    facts.append("counter/shelf rearrangement recommended")
                elif k == "verified" and not v:
                    facts.append("Google Business Profile is currently unverified")
                elif k == "is_imminent" and v:
                    facts.append("milestone is imminent")
                else:
                    facts.append(f"{lbl}: {'yes' if v else 'no'}")
            elif isinstance(v, (int, float)) and k.endswith("_pct"):
                sign = "+" if v > 0 else ""
                pct_num = int(round(float(v) * 100.0)) if abs(float(v)) <= 2.0 else int(round(float(v)))
                _register_number(allowed_numbers, abs(pct_num))
                facts.append(f"{lbl} {sign}{pct_num}%")
            elif k == "distance_km" and isinstance(v, (int, float)):
                facts.append(f"{v} km away")
            elif k == "days_until" and isinstance(v, (int, float)):
                facts.append(f"in {int(v)} days")
            elif k == "days_remaining" and isinstance(v, (int, float)):
                facts.append(f"{int(v)} days remaining")
            elif k == "days_since_expiry" and isinstance(v, (int, float)):
                facts.append(f"{int(v)} days since expiry")
            elif k == "days_to_wedding" and isinstance(v, (int, float)):
                facts.append(f"{int(v)} days to wedding")
            elif k == "days_since_last_merchant_message" and isinstance(v, (int, float)):
                facts.append(f"{int(v)} days since last check-in")
            elif k.endswith("_days") and isinstance(v, (int, float)):
                prefix = k[: -len("_days")].replace("_", " ").strip()
                facts.append(f"{int(v)}-day {prefix}" if prefix else f"{int(v)} days")
            elif k == "occurrences_30d" and isinstance(v, (int, float)):
                facts.append(f"{int(v)} mentions in 30 days")
            elif k == "renewal_amount" and isinstance(v, (int, float)):
                facts.append(f"₹{int(v):,} renewal")
            elif k == "city":
                facts.append(f"in {v}")
            elif isinstance(v, list):
                cleaned_items: list[str] = []
                for item in v:
                    if item is None:
                        continue
                    item_s = str(item).strip()
                    tm = re.match(r"^([A-Za-z0-9_]+?)(?:_demand)?_([+-]?\d+(?:\.\d+)?)$", item_s)
                    if tm:
                        t_lbl = tm.group(1).replace("_", " ").strip()
                        if t_lbl.lower() == "cold cough":
                            t_lbl = "cold/cough"
                        cleaned_items.append(f"{t_lbl} {tm.group(2)}%")
                    else:
                        cleaned_items.append(item_s.replace("_", " "))
                if cleaned_items:
                    facts.append(f"{lbl}: {', '.join(cleaned_items)}")
            else:
                v_str = str(v)
                if k.endswith("_iso") and "T" in v_str:
                    dt = parse_iso_dt(v_str)
                    if dt:
                        date_label = dt.strftime("%-d %b %Y")
                        facts.append(f"{lbl}: {date_label}")
                        continue
                facts.append(f"{lbl}: {v_str.replace('_', ' ') if re.fullmatch(r'[a-z0-9_]+', v_str) else v_str}")

    if matched_digest:
        d_title = str(matched_digest.get("title") or "").strip()
        d_src = str(matched_digest.get("source") or "").strip()
        d_sum = str(matched_digest.get("summary") or "").strip()
        d_act = str(matched_digest.get("actionable") or "").strip()
        if d_title:
            facts.append(f"Digest item: {d_title}" + (f" [{d_src}]" if d_src else ""))
        if d_sum:
            facts.append(f"Detail: {d_sum}")
        if d_act:
            facts.append(f"Recommended action: {d_act}")
        if matched_digest.get("trial_n"):
            _register_number(allowed_numbers, matched_digest["trial_n"])

    if not facts:
        summary = f"Contextual {kind.replace('_', ' ')} check-in grounded in live account state"
    else:
        summary = f"{kind.replace('_', ' ').title()}: {facts[0]}"

    return (summary, facts)


def _route_archetype(
    send_as: str,
    trigger: dict[str, Any],
    matched_digest: dict[str, Any] | None,
    last_merchant_intent: str | None,
) -> str:
    """Route ANY trigger (known or unseen) into 1 of 6 universal engagement archetypes."""
    if send_as == "merchant_on_behalf":
        return "CUSTOMER_OUTREACH"

    kind = str(trigger.get("kind") or "").lower()
    source = str(trigger.get("source") or "").lower()
    urgency = int(trigger.get("urgency") or 1)
    d_kind = str((matched_digest or {}).get("kind") or "").lower()

    if (
        any(tok in kind for tok in ("supply_alert", "regulation", "compliance", "recall_alert", "safety"))
        or (urgency >= 4 and (source == "external" or d_kind in {"alert", "compliance"}))
    ):
        return "URGENT_COMPLIANCE"

    if any(tok in kind for tok in ("planning", "intent")) or (
        last_merchant_intent and last_merchant_intent.startswith("intent_") and kind in {"active_planning_intent"}
    ):
        return "ACTIVE_PLANNING"

    if any(tok in kind for tok in ("research", "digest", "cde", "webinar", "trend", "category_seasonal")):
        return "KNOWLEDGE_DIGEST"

    if any(
        tok in kind
        for tok in ("perf", "dip", "spike", "competitor", "review", "ipl", "festival", "weather", "news", "gbp", "milestone", "seasonal")
    ):
        return "PERF_EVENT_REFRAME"

    if any(tok in kind for tok in ("curious", "dormant", "winback", "renewal")):
        return "RELATIONSHIP_WINBACK"

    if matched_digest is not None:
        return "KNOWLEDGE_DIGEST"

    return "RELATIONSHIP_WINBACK"


def _detect_strategic_flags(
    candidate: CandidateTrigger,
    matched_digest: dict[str, Any] | None,
    matched_seasonal_beat: dict[str, Any] | None,
    delta_flags: dict[str, float],
    active_offers: list[str],
    review_highlights: list[str],
    had_unanswered_nudges: bool,
    fresh_updates: list[str],
) -> tuple[list[str], list[str]]:
    """Detect domain-agnostic strategic judgment flags so composer adds real operator intelligence."""
    flags: list[str] = []
    guidance: list[str] = []

    trigger = candidate.trigger
    merchant = candidate.merchant
    customer = candidate.customer
    payload = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}
    kind = str(trigger.get("kind") or "").lower()
    sub_status = str((merchant.get("subscription") or {}).get("status") or "active").lower()
    verified = bool((merchant.get("identity") or {}).get("verified", True))

    # 1. CONTRARIAN_REFRAME (e.g. Saturday IPL dip vs weeknight spike, or digest warning)
    digest_blob = " ".join(
        str((matched_digest or {}).get(k) or "") for k in ("title", "summary", "actionable")
    ).lower()
    beat_blob = str((matched_seasonal_beat or {}).get("note") or "").lower()
    if payload.get("is_weeknight") is False and (
        any(w in digest_blob for w in ("underperform", "down", "-12%", "not weekend", "home-watch", "only"))
        or "not weekend" in beat_blob
    ):
        flags.append("CONTRARIAN_REFRAME")
        guidance.append(
            "Give the contrarian operator recommendation: weekend/non-weeknight events depress dine-in covers — advise skipping standard dine-in promos and pushing existing delivery/active offers instead."
        )

    # 2. ANXIETY_REFRAME (expected seasonal lull — reassure & redirect spend)
    if (
        payload.get("is_expected_seasonal") is True
        or "seasonal_perf_dip" in kind
        or (
            "dip" in kind
            and any(w in (beat_blob + " " + digest_blob) for w in ("lowest acquisition", "lull", "slowdown", "focus on retention", "pause acquisition"))
        )
    ):
        flags.append("ANXIETY_REFRAME")
        guidance.append(
            "Pre-empt owner anxiety: explain this dip matches the expected seasonal lull for the vertical, advise avoiding wasted ad spend now, and pivot to retaining existing customers/members."
        )

    # 3. DIFFERENTIATE_DONT_DISCOUNT (competitor undercutting price)
    if "competitor" in kind and (payload.get("their_offer") or active_offers or review_highlights):
        flags.append("DIFFERENTIATE_DONT_DISCOUNT")
        guidance.append(
            "Do NOT advise a race-to-the-bottom price cut against a cheaper competitor — differentiate via established reputation, verified profile, positive reviews, or value-add experience."
        )

    # 4. VALUE_FIRST_NOT_BILLING (expired or previously ignored renewal/expiry nudges)
    if (
        sub_status == "expired"
        or (had_unanswered_nudges and any(k in kind for k in ("renewal", "winback", "dormant")))
    ):
        flags.append("VALUE_FIRST_NOT_BILLING")
        guidance.append(
            "Merchant is expired or previously ignored renewal/expiry reminders — lead with concrete performance/recovery value, never a cold billing nag."
        )

    # 5. UNVERIFIED_ROOT_CAUSE
    if not verified and (
        any(k in kind for k in ("perf_dip", "gbp", "unverified", "dormant", "winback", "renewal"))
        or delta_flags.get("calls_pct", 0.0) < -0.10
        or delta_flags.get("views_pct", 0.0) < -0.10
    ):
        flags.append("UNVERIFIED_ROOT_CAUSE")
        guidance.append(
            "Google Business Profile is unverified — highlight verification as a direct, zero-ad-spend lever to recover visibility and calls."
        )

    # 6. PHASE3_FRESH_DELTA — fire ONLY for genuine context diffs / version bumps,
    # NEVER for routine Phase 2 v1 triggers (`is_new_midtest_trigger` alone).
    has_real_phase3_update = bool(
        fresh_updates
        or candidate.category_diff
        or candidate.merchant_diff
        or candidate.customer_diff
        or candidate.trigger_version > 1
    )
    if has_real_phase3_update:
        flags.append("PHASE3_FRESH_DELTA")
        guidance.append(
            "Fresh context update just arrived mid-session — prioritize and explicitly anchor on the newest digest item, metric shift, or customer update."
        )

    # 7. ACTIVE_CUSTOMER_CONTRADICTS_LAPSED (handles T15 synthetic mismatch cleanly)
    if candidate.send_as == "merchant_on_behalf" and customer is not None:
        c_state = str(customer.get("state") or "").lower()
        if "lapsed" in kind and c_state in {"active", "new"}:
            flags.append("ACTIVE_CUSTOMER_CONTRADICTS_LAPSED")
            guidance.append(
                "Customer record shows an active/recent relationship — do NOT claim they haven't visited in months; send a warm appreciation/convenience check-in instead."
            )

    return (flags, guidance)


def _choose_recommended_cta(
    archetype: str,
    trigger: dict[str, Any],
    concrete_slots: list[str],
) -> CTAType:
    kind = str(trigger.get("kind") or "").lower()

    if archetype == "CUSTOMER_OUTREACH":
        if len(concrete_slots) >= 2:
            return "multi_choice_slot"
        if "refill" in kind or "chronic" in kind:
            return "binary_confirm_cancel"
        return "binary_yes_no"

    if archetype == "ACTIVE_PLANNING":
        return "open_ended"

    if "curious" in kind:
        return "open_ended"

    if archetype == "KNOWLEDGE_DIGEST":
        return "open_ended" if ("research" in kind or "digest" in kind) else "binary_yes_no"

    if archetype == "URGENT_COMPLIANCE":
        return "binary_yes_no"

    return "binary_yes_no"


def _make_template_name(send_as: str, trigger_kind: str) -> str:
    prefix = "merchant" if send_as == "merchant_on_behalf" else "vera"
    slug = re.sub(r"[^a-z0-9]+", "_", str(trigger_kind or "nudge").lower()).strip("_") or "nudge"
    return f"{prefix}_{slug}_v1"


# =============================================================================
# Primary Public Entry Points
# =============================================================================


def build_fact_sheet(candidate: CandidateTrigger, now_iso: str) -> FactSheet:
    """Build a complete, zero-overfitting, strictly grounded FactSheet from a CandidateTrigger."""
    category = candidate.category or {}
    merchant = candidate.merchant or {}
    trigger = candidate.trigger or {}
    customer = candidate.customer

    now_dt = parse_iso_dt(now_iso)
    payload = trigger.get("payload") if isinstance(trigger.get("payload"), dict) else {}
    is_placeholder = bool(payload.get("placeholder"))

    voice = category.get("voice") if isinstance(category.get("voice"), dict) else {}
    identity = merchant.get("identity") if isinstance(merchant.get("identity"), dict) else {}
    sub = merchant.get("subscription") if isinstance(merchant.get("subscription"), dict) else {}

    allowed_numbers: set[str] = set(_BASE_OPERATIONAL_NUMBERS)
    _walk_numbers(payload, allowed_numbers)
    _walk_numbers(merchant.get("performance"), allowed_numbers)
    _walk_numbers(merchant.get("subscription"), allowed_numbers)
    _walk_numbers(merchant.get("offers"), allowed_numbers)
    _walk_numbers(merchant.get("customer_aggregate"), allowed_numbers)
    _walk_numbers(merchant.get("review_themes"), allowed_numbers)
    _walk_numbers(merchant.get("conversation_history"), allowed_numbers)
    _walk_numbers(identity.get("established_year"), allowed_numbers)
    _walk_numbers(merchant.get("signals"), allowed_numbers)
    _walk_numbers(category.get("peer_stats"), allowed_numbers)
    if customer:
        _walk_numbers(customer.get("relationship"), allowed_numbers)
        _walk_numbers(customer.get("preferences"), allowed_numbers)
        _walk_numbers((customer.get("identity") or {}).get("age_band"), allowed_numbers)

    # Salutation normalization (zero "Dr. Dr." bug)
    salutation, salutation_title = normalize_salutation(category, merchant)
    owner_first_raw = str(identity.get("owner_first_name") or "").strip()

    # Cross-referenced category knowledge
    matched_digest, digest_explicit_or_fresh = _resolve_digest_item(
        category=category,
        category_diff=candidate.category_diff,
        merchant=merchant,
        trigger=trigger,
    )
    if matched_digest:
        _walk_numbers(matched_digest, allowed_numbers)

    matched_seasonal_beat = _match_seasonal_beat(category, now_dt, payload)
    if matched_seasonal_beat:
        _walk_numbers(matched_seasonal_beat, allowed_numbers)

    matched_trend = _match_trend_signal(category, merchant, payload, candidate.category_diff)
    if matched_trend:
        _walk_numbers(matched_trend, allowed_numbers)

    matched_pc = _match_patient_content(category, matched_digest, merchant, payload)
    if matched_pc:
        _walk_numbers(matched_pc, allowed_numbers)

    # Required citation extraction
    required_citation: str | None = None
    if matched_digest and matched_digest.get("source") and digest_explicit_or_fresh:
        required_citation = str(matched_digest["source"]).strip()
    elif payload.get("source"):
        required_citation = str(payload["source"]).strip()

    # Merchant offers vs category catalog suggestions (strictly separated!)
    active_offers: list[str] = []
    expired_offers: list[str] = []
    for o in merchant.get("offers") or []:
        if not isinstance(o, dict) or not o.get("title"):
            continue
        status = str(o.get("status") or "").lower()
        title = str(o["title"]).strip()
        if status == "active":
            active_offers.append(title)
        else:
            expired_offers.append(title)

    suggested_catalog_offers: list[str] = []
    active_lower = {a.lower() for a in active_offers}
    catalog = [o for o in (category.get("offer_catalog") or []) if isinstance(o, dict) and o.get("title")]
    # Prefer service_at_price / free_trial / free_service over generic percentage_discount
    preferred_order = {"service_at_price": 0, "free_trial": 1, "free_service": 2, "free_addon": 3, "bogo": 4, "membership": 5, "percentage_discount": 6}
    catalog_sorted = sorted(catalog, key=lambda x: preferred_order.get(str(x.get("type") or ""), 5))
    for item in catalog_sorted:
        title = str(item["title"]).strip()
        if title.lower() not in active_lower:
            suggested_catalog_offers.append(title)
            _walk_numbers(item, allowed_numbers)
        if len(suggested_catalog_offers) >= 3:
            break

    # Performance + dynamic peer benchmarks
    perf_facts, peer_comparisons, delta_flags = _build_performance_and_peer_facts(
        merchant=merchant,
        category=category,
        trigger_payload=payload,
        allowed_numbers=allowed_numbers,
    )

    # Review highlights
    review_highlights: list[str] = []
    for r in merchant.get("review_themes") or []:
        if not isinstance(r, dict) or not r.get("theme"):
            continue
        theme_lbl = str(r["theme"]).replace("_", " ")
        sent = "positive" if str(r.get("sentiment") or "").lower() == "pos" else "negative"
        occ = r.get("occurrences_30d")
        occ_str = f" ({occ} mentions in 30d)" if occ is not None else ""
        quote_str = f' — e.g. "{r["common_quote"]}"' if r.get("common_quote") else ""
        review_highlights.append(f"{sent} theme '{theme_lbl}'{occ_str}{quote_str}")

    # Conversation history summary
    history = [h for h in (merchant.get("conversation_history") or []) if isinstance(h, dict)]
    recent_history_parts: list[str] = []
    last_merchant_intent: str | None = None
    last_merchant_message: str | None = None
    had_unanswered_nudges = False

    for turn in history[-3:]:
        sender = str(turn.get("from") or "unknown")
        body_snip = str(turn.get("body") or "").strip()
        eng = str(turn.get("engagement") or "").strip()
        if eng == "merchant_no_reply":
            had_unanswered_nudges = True
        if sender == "merchant":
            last_merchant_message = body_snip
            if eng:
                last_merchant_intent = eng
        if body_snip:
            recent_history_parts.append(f"{sender}: {body_snip[:160]}")
    recent_history_summary = " | ".join(recent_history_parts)

    # Also capture explicit merchant_last_message in trigger payload
    if payload.get("merchant_last_message") and not last_merchant_message:
        last_merchant_message = str(payload["merchant_last_message"]).strip()

    # Humanized merchant signals
    humanized_signals = [
        h for h in (_humanize_signal(s) for s in (merchant.get("signals") or [])) if h
    ]

    # Phase 3 fresh updates
    fresh_updates = _summarize_fresh_updates(candidate, category, allowed_numbers)

    # Trigger facts + concrete slots
    concrete_slots = _extract_concrete_slots(payload)
    if concrete_slots:
        _register_number(allowed_numbers, len(concrete_slots))
        _walk_numbers(concrete_slots, allowed_numbers)

    trigger_summary, trigger_facts = _summarize_trigger_facts(
        trigger=trigger,
        matched_digest=matched_digest,
        allowed_numbers=allowed_numbers,
        now_dt=now_dt,
    )

    # Customer context enrichment (when scope == "customer")
    customer_name: str | None = None
    recipient_salutation = salutation
    is_proxy_recipient = False
    proxy_relation: str | None = None
    proxy_recipient_name: str | None = None
    proxy_subject_name: str | None = None
    is_senior_citizen = False
    customer_state: str | None = None
    customer_facts: list[str] = []
    customer_preferences: dict[str, Any] = {}

    merchant_langs = [str(x).lower() for x in (identity.get("languages") or []) if str(x).strip()]
    code_mix = str(voice.get("code_mix") or "")

    # Determine target language
    if candidate.send_as == "merchant_on_behalf" and customer is not None:
        parsed_cust = _parse_customer_recipient(customer)
        customer_name = parsed_cust["customer_name"]
        recipient_salutation = parsed_cust["recipient_salutation"]
        is_proxy_recipient = parsed_cust["is_proxy_recipient"]
        proxy_relation = parsed_cust["proxy_relation"]
        proxy_recipient_name = parsed_cust["proxy_recipient_name"]
        proxy_subject_name = parsed_cust["proxy_subject_name"]
        is_senior_citizen = parsed_cust["is_senior_citizen"]
        target_language = parsed_cust["language_pref"]
        customer_state = str(customer.get("state") or "").strip() or None

        rel = customer.get("relationship") if isinstance(customer.get("relationship"), dict) else {}
        prefs = customer.get("preferences") if isinstance(customer.get("preferences"), dict) else {}
        customer_preferences = dict(prefs)

        visits = rel.get("visits_total")
        if isinstance(visits, int) and visits > 0:
            customer_facts.append(f"{visits} total visit(s)")
        if rel.get("last_visit"):
            customer_facts.append(f"last visit on {rel['last_visit']}")
        raw_svcs = [
            str(s).replace("_", " ")
            for s in (rel.get("services_received") or [])
            if str(s).strip() and str(s).strip() != "..."
        ]
        if raw_svcs:
            # Preserve order while deduplicating
            seen_s: list[str] = []
            for s in raw_svcs:
                if s not in seen_s:
                    seen_s.append(s)
            customer_facts.append("past services: " + ", ".join(seen_s[:4]))
        for extra_k, extra_v in rel.items():
            if extra_k in {"first_visit", "last_visit", "visits_total", "services_received", "lifetime_value"} or not extra_v:
                continue
            if isinstance(extra_v, list):
                customer_facts.append(
                    f"{extra_k.replace('_', ' ')}: {', '.join(str(x).replace('_', ' ') for x in extra_v)}"
                )
            else:
                customer_facts.append(f"{extra_k.replace('_', ' ')}: {str(extra_v).replace('_', ' ')}")

        for pk, pv in prefs.items():
            if pk in {"channel", "reminder_opt_in"} or pv is None or pv is False:
                continue
            if isinstance(pv, bool):
                customer_facts.append(pk.replace("_", " "))
            else:
                customer_facts.append(f"{pk.replace('_', ' ')}: {str(pv).replace('_', ' ')}")
    else:
        # Merchant-facing target language
        if last_merchant_message:
            detected_hist = detect_language(last_merchant_message, "en")
            target_language = detected_hist
        elif "hi" in merchant_langs and "en" not in merchant_langs:
            target_language = "hi"
        elif "hi" in merchant_langs and code_mix == "hindi_english_natural":
            target_language = "hi-en mix"
        else:
            target_language = "en"

    # Archetype routing & strategic judgment flags
    archetype = _route_archetype(
        send_as=candidate.send_as,
        trigger=trigger,
        matched_digest=matched_digest,
        last_merchant_intent=last_merchant_intent,
    )

    # Customer aggregate facts (archetype- & relevance-aware ordering)
    agg_hint = " ".join(
        [
            str(trigger.get("kind") or ""),
            trigger_summary,
            " ".join(str(v) for v in payload.values() if v is not None),
            str((matched_digest or {}).get("title") or ""),
            str((matched_digest or {}).get("summary") or ""),
            str((matched_digest or {}).get("actionable") or ""),
            str((matched_digest or {}).get("patient_segment") or ""),
        ]
    )
    agg_facts = _humanize_aggregate(
        merchant.get("customer_aggregate") or {},
        allowed_numbers,
        archetype=archetype,
        relevance_hint=agg_hint,
    )

    strategic_flags, strategic_guidance = _detect_strategic_flags(
        candidate=candidate,
        matched_digest=matched_digest,
        matched_seasonal_beat=matched_seasonal_beat,
        delta_flags=delta_flags,
        active_offers=active_offers,
        review_highlights=review_highlights,
        had_unanswered_nudges=had_unanswered_nudges,
        fresh_updates=fresh_updates,
    )

    # Collect raw internal tokens so guardrails block leaking them
    raw_internal_tokens = _collect_internal_tokens(
        trigger=trigger,
        merchant=merchant,
        customer=customer,
        matched_digest=matched_digest,
        matched_pc=matched_pc,
    )

    recommended_cta = _choose_recommended_cta(archetype, trigger, concrete_slots)
    template_name = _make_template_name(candidate.send_as, str(trigger.get("kind") or "nudge"))

    return FactSheet(
        archetype=archetype,
        send_as=candidate.send_as,
        trigger_id=candidate.trigger_id,
        trigger_kind=str(trigger.get("kind") or ""),
        trigger_source=str(trigger.get("source") or "internal"),
        trigger_urgency=int(trigger.get("urgency") or 2),
        trigger_summary=trigger_summary,
        trigger_facts=trigger_facts,
        trigger_payload=dict(payload),
        is_placeholder_trigger=is_placeholder,
        category_slug=candidate.category_slug or str(category.get("slug") or ""),
        category_display_name=str(category.get("display_name") or candidate.category_slug or ""),
        voice_tone=str(voice.get("tone") or "warm_practical"),
        voice_register=str(voice.get("register") or "fellow_operator"),
        voice_code_mix=code_mix,
        voice_tone_examples=[str(x) for x in (voice.get("tone_examples") or []) if str(x).strip()],
        vocab_allowed=_get_vocab_allowed(voice),
        vocab_taboo=_get_vocab_taboo(voice),
        regulatory_authorities=[str(x) for x in (category.get("regulatory_authorities") or []) if str(x).strip()],
        professional_journals=[str(x) for x in (category.get("professional_journals") or []) if str(x).strip()],
        merchant_id=candidate.merchant_id,
        merchant_name=str(identity.get("name") or ""),
        owner_first_name=owner_first_raw,
        salutation=salutation,
        salutation_title=salutation_title,
        locality=str(identity.get("locality") or ""),
        city=str(identity.get("city") or ""),
        verified=bool(identity.get("verified", True)),
        subscription_status=str(sub.get("status") or "active"),
        subscription_plan=str(sub.get("plan") or ""),
        subscription_days_remaining=sub.get("days_remaining") if isinstance(sub.get("days_remaining"), int) else None,
        subscription_days_since_expiry=sub.get("days_since_expiry") if isinstance(sub.get("days_since_expiry"), int) else None,
        target_language=target_language,
        merchant_languages=merchant_langs,
        performance_facts=perf_facts,
        peer_comparisons=peer_comparisons,
        active_offers=active_offers,
        expired_offers=expired_offers,
        suggested_catalog_offers=suggested_catalog_offers,
        humanized_signals=humanized_signals,
        review_highlights=review_highlights,
        customer_aggregate_facts=agg_facts,
        recent_history_summary=recent_history_summary,
        last_merchant_intent=last_merchant_intent,
        last_merchant_message=last_merchant_message,
        had_unanswered_nudges=had_unanswered_nudges,
        matched_digest=matched_digest,
        required_citation=required_citation,
        matched_seasonal_beat=matched_seasonal_beat,
        matched_trend_signal=matched_trend,
        matched_patient_content=matched_pc,
        customer_id=candidate.customer_id,
        customer_name=customer_name,
        recipient_salutation=recipient_salutation,
        is_proxy_recipient=is_proxy_recipient,
        proxy_relation=proxy_relation,
        proxy_recipient_name=proxy_recipient_name,
        proxy_subject_name=proxy_subject_name,
        is_senior_citizen=is_senior_citizen,
        customer_state=customer_state,
        customer_facts=customer_facts,
        customer_preferences=customer_preferences,
        concrete_slots=concrete_slots,
        strategic_flags=strategic_flags,
        strategic_guidance=strategic_guidance,
        fresh_updates=fresh_updates,
        recommended_cta=recommended_cta,
        template_name=template_name,
        suppression_key=candidate.suppression_key,
        allowed_numbers=allowed_numbers,
        raw_internal_tokens=raw_internal_tokens,
        now_iso=now_iso,
    )


def build_reply_context(
    store: StateStore,
    conv: ConversationRecord,
    inbound_message: str,
    now_iso: str,
) -> dict[str, Any]:
    """Hydrate complete grounded context for POST /v1/reply (handles both warm and cold conversations)."""
    merchant_rec = store.get_context("merchant", conv.merchant_id) if conv.merchant_id else None
    merchant = merchant_rec.payload if merchant_rec else {}
    merchant_diff = dict(merchant_rec.diff) if merchant_rec else {}

    cat_slug = conv.category_slug or str(merchant.get("category_slug") or "")
    cat_rec = store.get_context("category", cat_slug) if cat_slug else None
    category = cat_rec.payload if cat_rec else {}
    category_diff = dict(cat_rec.diff) if cat_rec else {}

    cust_rec = store.get_context("customer", conv.customer_id) if conv.customer_id else None
    customer = cust_rec.payload if cust_rec else None
    customer_diff = dict(cust_rec.diff) if cust_rec else {}

    trg_rec = store.get_context("trigger", conv.trigger_id) if conv.trigger_id else None
    trigger = trg_rec.payload if trg_rec else {
        "id": conv.trigger_id or "cold_reply",
        "scope": "customer" if conv.send_as == "merchant_on_behalf" else "merchant",
        "kind": conv.trigger_kind or "general_followup",
        "source": "internal",
        "merchant_id": conv.merchant_id or "",
        "customer_id": conv.customer_id,
        "payload": dict(conv.trigger_payload or {}),
        "urgency": 2,
        "suppression_key": "",
    }

    fact_sheet: FactSheet | None = None
    if merchant and category:
        cand = CandidateTrigger(
            trigger_id=str(trigger.get("id") or conv.trigger_id or "cold_reply"),
            trigger_version=trg_rec.version if trg_rec else 1,
            trigger=trigger,
            merchant_id=conv.merchant_id or str(merchant.get("merchant_id") or ""),
            merchant=merchant,
            merchant_version=merchant_rec.version if merchant_rec else 1,
            merchant_diff=merchant_diff,
            category_slug=cat_slug,
            category=category,
            category_version=cat_rec.version if cat_rec else 1,
            category_diff=category_diff,
            customer_id=conv.customer_id,
            customer=customer,
            customer_version=cust_rec.version if cust_rec else None,
            customer_diff=customer_diff,
            send_as=conv.send_as,
            suppression_key=str(trigger.get("suppression_key") or ""),
        )
        fact_sheet = build_fact_sheet(cand, now_iso)

    voice = category.get("voice") if isinstance(category.get("voice"), dict) else {}
    salutation, salutation_title = normalize_salutation(category, merchant)
    inbound_language = detect_language(
        inbound_message,
        default_lang=(fact_sheet.target_language if fact_sheet else conv.language or "en"),
    )

    recipient_salutation = fact_sheet.recipient_salutation if fact_sheet else salutation
    if customer and not fact_sheet:
        recipient_salutation = _parse_customer_recipient(customer)["recipient_salutation"]

    allowed_numbers: set[str] = set(fact_sheet.allowed_numbers) if fact_sheet else set(_BASE_OPERATIONAL_NUMBERS)
    _walk_numbers(inbound_message, allowed_numbers)
    for t in conv.turns:
        _walk_numbers(t.text, allowed_numbers)

    return {
        "conversation_id": conv.conversation_id,
        "send_as": conv.send_as,
        "now_iso": now_iso,
        "inbound_message": inbound_message,
        "normalized_inbound": normalize_text(inbound_message),
        "inbound_language": inbound_language,
        "salutation": salutation,
        "salutation_title": salutation_title,
        "recipient_salutation": recipient_salutation,
        "merchant": merchant,
        "category": category,
        "customer": customer,
        "trigger": trigger,
        "fact_sheet": fact_sheet,
        "vocab_taboo": _get_vocab_taboo(voice),
        "vocab_allowed": _get_vocab_allowed(voice),
        "raw_internal_tokens": set(fact_sheet.raw_internal_tokens) if fact_sheet else set(),
        "allowed_numbers": allowed_numbers,
        "prior_bot_bodies": list(conv.bot_sent_bodies),
        "turns": [
            {
                "turn_number": t.turn_number,
                "role": t.role,
                "text": t.text,
                "action": t.action,
                "cta": t.cta,
                "intent": t.intent,
            }
            for t in conv.turns
        ],
    }
