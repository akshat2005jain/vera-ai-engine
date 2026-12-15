"""Deterministic (<5ms) post-generation quality, compliance, and provenance guardrails.

Protects against every hard penalty in the Vera AI Challenge:
- Raw URLs (-3 hard Meta reject)
- Taboo & hype vocabulary violations
- Internal jargon / snake_case signal leaks (-1)
- Fabricated numbers, prices, percentages, and phone numbers (-2 & 5/dim cap)
- Duplicate salutation prefixes ("Dr. Dr.")
- Verbatim / near-duplicate repetition (-2)
- Case-study plagiarism overlap
- Qualifying phrases after explicit commitment (Top-10 Replay failure)
"""

from __future__ import annotations

import re
from typing import Iterable

from vera.models import VALID_CTAS, FactSheet, ValidationResult


# =============================================================================
# Patterns & Reference Constants
# =============================================================================

_URL_RE = re.compile(
    r"(?:https?://\S+|www\.\S+|\b[a-z0-9](?:[a-z0-9-]{0,61}[a-z0-9])?\.(?:com|in|org|net|io|co\.in|gov\.in|app|ai|me|ly)\b(?:/\S*)?)",
    flags=re.IGNORECASE,
)

_DUP_TITLE_RE = re.compile(
    r"(?<!\w)(Dr|Prof|Adv|Mr|Mrs|Ms)\.?\s+\1\.?(?=\s|$)",
    flags=re.IGNORECASE,
)

_PHONE_10_RE = re.compile(r"\b[6-9]\d{9}\b")
_CURRENCY_RE = re.compile(r"(?:₹|rs\.?\s*)(\d[\d,]*(?:\.\d+)?)", flags=re.IGNORECASE)
_PERCENT_RE = re.compile(r"(\d+(?:\.\d+)?)\s*%")
_MULTI_DIGIT_RE = re.compile(
    r"(?<![A-Za-z0-9,])(?<!\d\.)(\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d{2,}(?:\.\d+)?)(?![A-Za-z0-9,])(?!\.\d)"
)

_UNIVERSAL_TABOOS: tuple[str, ...] = (
    "guaranteed",
    "miracle cure",
    "miracle transformation",
    "miracle marketing",
    "100% safe",
    "completely cure",
    "viral guarantee",
    "guaranteed weight loss",
    "guaranteed glow",
    "guaranteed packed house",
    "shred in 7 days",
    "instant transformation",
)

_TABOO_SAFE_REPLACEMENTS: dict[str, str] = {
    "guaranteed weight loss": "sustainable weight-loss support",
    "guaranteed packed house": "stronger weekday covers",
    "guaranteed glow": "healthy skin prep",
    "guaranteed result": "consistent results",
    "guaranteed": "dependable",
    "100% safe": "well-tolerated",
    "completely cure": "effectively manage",
    "miracle cure": "clinically supported option",
    "miracle transformation": "steady progress",
    "miracle marketing": "practical growth",
    "miracle": "proven",
    "viral guarantee": "stronger reach",
    "shred in 7 days": "build momentum",
    "instant transformation": "noticeable refresh",
    "best in city": "trusted locally",
    "best food in city": "neighbourhood favourite",
    "permanent results": "long-lasting hold",
    "fastest results": "steady results",
}

_STATIC_INTERNAL_JARGON: tuple[str, ...] = (
    "merchantcontext",
    "categorycontext",
    "triggercontext",
    "customercontext",
    "merchant_on_behalf",
    "lapsed_soft",
    "lapsed_hard",
    "suppression_key",
    "customer_aggregate",
    "review_themes",
    "patient_content_library",
    "offer_catalog",
    "peer_stats",
    "vocab_taboo",
    "vocab_allowed",
    "service_at_price",
    "free_addon",
    "percentage_discount",
    "binary_yes_no",
    "binary_confirm_cancel",
    "multi_choice_slot",
    "open_ended",
)

_INTERNAL_ID_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"\b(?:trg|m|c)_\d{3}_[a-z0-9_]+\b", flags=re.IGNORECASE),
    re.compile(r"\bd_\d{4}w\d{2}_[a-z0-9_]+\b", flags=re.IGNORECASE),
    re.compile(r"\b[a-z]+_[a-z]+:[a-z0-9_]+\b", flags=re.IGNORECASE),
    re.compile(r"\b[a-z]+_[a-z]+_[a-z0-9_]+\b", flags=re.IGNORECASE),
)

_ACTION_BANNED_QUALIFIERS: tuple[str, ...] = (
    "would you",
    "do you",
    "can you tell",
    "what if",
    "how about",
)

_ACTION_REQUIRED_VERBS: tuple[str, ...] = (
    "done",
    "sending",
    "draft",
    "here",
    "confirm",
    "proceed",
    "next",
)

_CTA_FINAL_SENTENCE_HINTS: tuple[str, ...] = (
    "?",
    "reply",
    "confirm",
    "say ",
    "tell ",
    "let me know",
    "share ",
    "drop ",
    "call ",
    "bata",
    "bhej",
    "haan",
    "yes",
    "go ahead",
    "text ",
)

_SAFE_OPERATIONAL_NUMS: frozenset[str] = frozenset(
    {"1", "2", "3", "4", "5", "10", "15", "24", "30", "48", "60", "72", "90"}
)

_CITATION_STOPWORDS: frozenset[str] = frozenset(
    {"jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec", "2025", "2026", "2027", "data", "alert", "note", "update", "india", "internal", "watch", "calendar"}
)

# Reference bodies from examples/case-studies.md for plagiarism / near-duplicate protection
_CASE_STUDY_ANCHORS: tuple[str, ...] = (
    "Dr. Meera, JIDA's Oct issue landed. One item relevant to your high-risk adult patients 2,100-patient trial showed 3-month fluoride recall cuts caries recurrence 38% better than 6-month. Worth a look (2-min abstract). Want me to pull it + draft a patient-ed WhatsApp you can share? JIDA Oct 2026 p.14",
    "Hi Priya, Dr. Meera's clinic here It's been 5 months since your last visit your 6-month cleaning recall is due. Apke liye 2 slots ready hain: Wed 5 Nov, 6pm ya Thu 6 Nov, 5pm. ₹299 cleaning + complimentary fluoride. Reply 1 for Wed, 2 for Thu, or tell us a time that works.",
    "Hi Kavya Lakshmi from Studio11 Kapra here. 196 days to your wedding perfect window to start the 30-day skin-prep program before serious bridal bookings roll in. ₹2,499 covers 4 sessions + a take-home kit. Want me to block your preferred Saturday 4pm slot for the first session next week?",
    "Hi Lakshmi! Quick check what service has been most asked-for this week at Studio11? I'll turn the answer into a Google post + a 4-line WhatsApp reply you can use when customers ask about pricing. Takes 5 min.",
    "Quick heads-up Suresh DC vs MI at Arun Jaitley tonight, 7:30pm. Important: Saturday IPL matches usually shift -12% restaurant covers (people watch at home). Skip the match-night promo today; instead push your BOGO pizza (already active) as a delivery-only Saturday special. Want me to draft the Swiggy banner + an Insta story? Live in 10 min.",
    "Suresh, here's a starter version you can edit: Mylari Corporate Thali for offices in Indiranagar 10 thalis @ ₹125 each (₹25 off retail) + free delivery 25 thalis @ ₹115 each + 2 free filter coffees 50+: ₹105 each + 1 free dosa platter WhatsApp the day-before by 5pm; we deliver between 12:30-1pm 3 offices in Indiranagar are in your delivery radius (Embassy Tech, RMZ Eco, Sigma Soft). Want me to draft a 3-line WhatsApp to send their facilities managers?",
    "Karthik, your views are down 30% this week but I want to flag this is the normal April-June acquisition lull (every metro gym sees -25 to -35% in this window). Action: skip ad spend now, save it for Sept-Oct when conversion is 2x. For now, focus retention on your 245 members. Want me to draft a summer attendance challenge to keep them through the dip?",
    "Hi Rashmi Karthik from PowerHouse here. It's been about 8 weeks happens to most members at some point, no judgment. We've added a Tue/Thu evening HIIT class that fits weight-loss goals well (45 min, 6:30pm). Want me to hold a free trial spot for you next Tue, 30 Apr? Reply YES no commitment, no auto-charge.",
    "Ramesh, urgent: voluntary recall on 2 atorvastatin batches (AT2024-1102, AT2024-1108) by Mfr Z sub-potency, no safety risk, but customers should be informed for replacement. Pulled your repeat-Rx list: 22 of your chronic-Rx customers were dispensed these batches in last 90 days. Want me to draft their WhatsApp note + the replacement-pickup workflow?",
    "Namaste Apollo Health Plus Malviya Nagar yahan. Sharma ji ki 3 monthly medicines (metformin, atorvastatin, telmisartan) 28 April ko khatam hongi. Same dose, same brand pack ready hai. Senior discount 15% applied total ₹1,420 (₹240 saved). Free home delivery to saved address by 5pm tomorrow. Reply CONFIRM to dispatch, or call 9876543210 if any change in dosage.",
)


# =============================================================================
# Internal Helpers
# =============================================================================


def _tokenize_words(text: str) -> list[str]:
    return re.findall(r"[a-z0-9]+", text.lower())


def _ngrams(tokens: list[str], n: int = 4) -> set[tuple[str, ...]]:
    if len(tokens) < n:
        return {tuple(tokens)} if tokens else set()
    return {tuple(tokens[i : i + n]) for i in range(len(tokens) - n + 1)}


_CASE_STUDY_NGRAMS: tuple[set[tuple[str, ...]], ...] = tuple(
    _ngrams(_tokenize_words(anchor), 4) for anchor in _CASE_STUDY_ANCHORS
)


def _strip_parenthetical(phrase: str) -> str:
    return re.sub(r"\s*\([^)]*\)", "", str(phrase)).strip()


def _normalize_num_str(raw: str) -> str:
    cleaned = raw.replace(",", "").strip()
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned


def _collect_taboo_phrases(
    vocab_taboo: Iterable[str] | None,
    fact_sheet: FactSheet | None,
) -> list[str]:
    phrases: list[str] = list(_UNIVERSAL_TABOOS)
    sources: list[str] = []
    if vocab_taboo:
        sources.extend(str(x) for x in vocab_taboo if str(x).strip())
    if fact_sheet and fact_sheet.vocab_taboo:
        sources.extend(str(x) for x in fact_sheet.vocab_taboo if str(x).strip())

    seen = {p.lower() for p in phrases}
    for raw in sources:
        core = _strip_parenthetical(raw).lower()
        if core and len(core) >= 3 and core not in seen:
            seen.add(core)
            phrases.append(core)
    return phrases


def _build_norm_allowed_numbers(
    allowed_numbers: Iterable[str] | None,
    fact_sheet: FactSheet | None,
) -> set[str]:
    merged: set[str] = set()
    if allowed_numbers:
        for item in allowed_numbers:
            n = _normalize_num_str(str(item))
            if n:
                merged.add(n)
    if fact_sheet and fact_sheet.allowed_numbers:
        for item in fact_sheet.allowed_numbers:
            n = _normalize_num_str(str(item))
            if n:
                merged.add(n)
    return merged


# =============================================================================
# Public Guardrail Functions
# =============================================================================


def check_case_study_similarity(body: str) -> float:
    """Return max 4-gram overlap (0.0 - 1.0) between candidate body and the 10 case studies."""
    if not body or not body.strip():
        return 0.0
    tokens = _tokenize_words(body)
    if len(tokens) < 4:
        return 0.0
    cand_grams = _ngrams(tokens, 4)
    if not cand_grams:
        return 0.0

    max_sim = 0.0
    for ref_grams in _CASE_STUDY_NGRAMS:
        if not ref_grams:
            continue
        inter = len(cand_grams & ref_grams)
        if inter == 0:
            continue
        # Combine containment and Jaccard so copied substrings are caught even with edits
        containment = inter / min(len(cand_grams), len(ref_grams))
        jaccard = inter / len(cand_grams | ref_grams)
        score = max(jaccard, containment * 0.85)
        if score > max_sim:
            max_sim = score
    return round(min(1.0, max_sim), 4)


def is_repetitive(
    candidate_body: str,
    prior_bot_bodies: Iterable[str] | None,
    threshold: float = 0.80,
) -> bool:
    """Detect verbatim or near-duplicate repeats against prior bot turns in a conversation."""
    if not candidate_body or not prior_bot_bodies:
        return False

    cand_exact = candidate_body.strip().lower()
    cand_tokens = set(_tokenize_words(candidate_body))

    for prior in prior_bot_bodies:
        if not prior:
            continue
        if cand_exact == prior.strip().lower():
            return True
        prior_tokens = set(_tokenize_words(prior))
        if not cand_tokens or not prior_tokens:
            continue
        union = cand_tokens | prior_tokens
        if not union:
            continue
        jaccard = len(cand_tokens & prior_tokens) / len(union)
        if jaccard >= threshold:
            return True
    return False


def check_action_mode_compliance(body: str) -> list[str]:
    """Verify action-transition compliance (strictly aligned with judge_simulator.py & Replay #2)."""
    violations: list[str] = []
    if not body or not body.strip():
        return ["empty_body_in_action_mode"]

    lower = body.lower()
    for phrase in _ACTION_BANNED_QUALIFIERS:
        if re.search(rf"\b{re.escape(phrase)}\b", lower):
            violations.append(f"qualifying_phrase_in_action_mode:{phrase}")

    if not any(re.search(rf"\b{re.escape(w)}\b", lower) for w in _ACTION_REQUIRED_VERBS):
        violations.append("missing_action_signal_in_action_mode")

    return violations


def sanitize_body(body: str, vocab_taboo: Iterable[str] | None = None) -> str:
    """Deterministically scrub URLs, duplicate titles, taboo hype, and stray whitespace."""
    if not body:
        return ""

    text = str(body)

    # 1. Strip URLs and dangling link preambles
    text = _URL_RE.sub("", text)
    text = re.sub(r"\b(?:read more|visit|link|click here)\s*:\s*(?=$|\s)", "", text, flags=re.IGNORECASE)

    # 2. Fix duplicate title prefixes ("Dr. Dr. Asha" -> "Dr. Asha")
    def _collapse_dup_title(match: re.Match[str]) -> str:
        base = match.group(1)
        return f"{base}." if base.lower() in {"dr", "prof", "adv", "mr", "mrs", "ms"} else base

    text = _DUP_TITLE_RE.sub(_collapse_dup_title, text)

    # 3. Softly replace or remove taboo phrases (longest first)
    taboo_list = _collect_taboo_phrases(vocab_taboo, None)
    taboo_list.sort(key=len, reverse=True)
    for phrase in taboo_list:
        pattern = re.compile(rf"(?<!\w){re.escape(phrase)}(?!\w)", flags=re.IGNORECASE)
        if pattern.search(text):
            replacement = _TABOO_SAFE_REPLACEMENTS.get(phrase.lower(), "")
            text = pattern.sub(replacement, text)

    # 4. Scrub obvious raw internal signal/id tokens if any slipped through
    for id_pat in _INTERNAL_ID_PATTERNS:
        text = id_pat.sub(lambda m: m.group(0).split(":")[0].replace("_", " "), text)

    # 5. Clean whitespace while preserving intentional newlines
    lines = [re.sub(r"[ \t]{2,}", " ", line).strip() for line in text.splitlines()]
    cleaned = "\n".join(line for line in lines if line or len(lines) == 1).strip()
    cleaned = re.sub(r"\s+([,.;!?])", r"\1", cleaned)
    return cleaned


def validate_outbound_message(
    body: str,
    cta: str,
    rationale: str,
    fact_sheet: FactSheet | None = None,
    prior_bot_bodies: Iterable[str] | None = None,
    action_mode: bool = False,
    vocab_taboo: Iterable[str] | None = None,
    raw_internal_tokens: Iterable[str] | None = None,
    allowed_numbers: Iterable[str] | None = None,
) -> ValidationResult:
    """Run all deterministic quality, grounding, compliance, and anti-penalty guardrails (<5ms)."""
    issues: list[str] = []
    hard_violations: list[str] = []

    raw_body = (body or "").strip()
    raw_rationale = (rationale or "").strip()

    # 1. Non-empty body, rationale, valid CTA
    if not raw_body:
        hard_violations.append("empty_body")
    if not raw_rationale:
        hard_violations.append("empty_rationale")
    if cta not in VALID_CTAS:
        hard_violations.append(f"invalid_cta:{cta}")

    if not raw_body:
        return ValidationResult(
            passed=False,
            issues=issues + hard_violations,
            hard_violations=hard_violations,
            cleaned_body="",
        )

    lower_body = raw_body.lower()

    # 2. Zero URLs check (HARD VIOLATION: -3 Meta fail)
    url_matches = _URL_RE.findall(raw_body)
    if url_matches:
        hard_violations.append(f"url_forbidden:{url_matches[0]}")

    # 3. Duplicate title prefix check ("Dr. Dr.")
    if _DUP_TITLE_RE.search(raw_body):
        hard_violations.append("duplicate_title_prefix")

    # 4. Taboo vocabulary check (HARD VIOLATION)
    taboos = _collect_taboo_phrases(vocab_taboo, fact_sheet)
    for phrase in taboos:
        if re.search(rf"(?<!\w){re.escape(phrase)}(?!\w)", lower_body):
            hard_violations.append(f"taboo_phrase:{phrase}")

    # 5. Internal jargon & raw schema token firewall (HARD VIOLATION: -1)
    for jargon in _STATIC_INTERNAL_JARGON:
        if re.search(rf"\b{re.escape(jargon)}\b", lower_body):
            hard_violations.append(f"internal_jargon:{jargon}")

    for id_pat in _INTERNAL_ID_PATTERNS:
        m = id_pat.search(raw_body)
        if m:
            hard_violations.append(f"internal_token_leak:{m.group(0)}")

    merged_internal: set[str] = set()
    if raw_internal_tokens:
        merged_internal.update(str(t).strip() for t in raw_internal_tokens if str(t).strip())
    if fact_sheet and fact_sheet.raw_internal_tokens:
        merged_internal.update(fact_sheet.raw_internal_tokens)

    for tok in merged_internal:
        # Only enforce exact leak check on genuine internal identifiers containing '_' or ':'
        if "_" not in tok and ":" not in tok:
            continue
        if len(tok) < 4:
            continue
        if tok.lower() in lower_body:
            hard_violations.append(f"raw_internal_token:{tok}")

    # 6. Number / currency / percentage / phone provenance audit
    norm_allowed = _build_norm_allowed_numbers(allowed_numbers, fact_sheet)

    for phone in _PHONE_10_RE.findall(raw_body):
        if phone not in norm_allowed:
            hard_violations.append(f"fabricated_phone_number:{phone}")

    if norm_allowed:
        # Check currency amounts (₹ / Rs.)
        for curr in _CURRENCY_RE.findall(raw_body):
            norm_c = _normalize_num_str(curr)
            if norm_c not in norm_allowed:
                hard_violations.append(f"ungrounded_currency:₹{curr}")

        # Check percentages
        for pct in _PERCENT_RE.findall(raw_body):
            norm_p = _normalize_num_str(pct)
            rounded_p = str(int(round(float(norm_p)))) if norm_p else ""
            if norm_p not in norm_allowed and rounded_p not in norm_allowed:
                hard_violations.append(f"ungrounded_percentage:{pct}%")

        # Check standalone multi-digit numbers (excluding benign operational anchors & allowed values)
        for num in _MULTI_DIGIT_RE.findall(raw_body):
            norm_n = _normalize_num_str(num)
            if not norm_n or norm_n in _SAFE_OPERATIONAL_NUMS:
                continue
            if norm_n not in norm_allowed:
                hard_violations.append(f"ungrounded_number:{num}")

    # 7. Anti-repetition check (HARD VIOLATION: -2)
    if prior_bot_bodies and is_repetitive(raw_body, prior_bot_bodies, threshold=0.80):
        hard_violations.append("repetitive_body")

    # 8. Action-mode compliance check (HARD VIOLATION on commitment turns)
    if action_mode:
        action_errs = check_action_mode_compliance(raw_body)
        hard_violations.extend(action_errs)

    # 9. Case-study plagiarism check
    cs_sim = check_case_study_similarity(raw_body)
    if cs_sim > 0.75:
        hard_violations.append(f"case_study_plagiarism:{cs_sim:.2f}")
    elif cs_sim > 0.55:
        issues.append(f"high_case_study_similarity:{cs_sim:.2f}")

    # 10. Required citation check (soft warning, or hard violation on knowledge/compliance digests)
    if fact_sheet and fact_sheet.required_citation:
        cite_tokens = [
            tok
            for tok in re.findall(r"[a-z0-9]{3,}", fact_sheet.required_citation.lower())
            if tok not in _CITATION_STOPWORDS
        ]
        if cite_tokens and not any(tok in lower_body for tok in cite_tokens):
            if fact_sheet.archetype in {"KNOWLEDGE_DIGEST", "URGENT_COMPLIANCE"}:
                hard_violations.append(f"missing_required_citation:{fact_sheet.required_citation}")
            else:
                issues.append(f"missing_optional_citation:{fact_sheet.required_citation}")

    # 11. CTA placement sanity check (soft issue)
    if cta != "none":
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", raw_body) if s.strip()]
        last_sent = sentences[-1].lower() if sentences else lower_body
        if not any(hint in last_sent for hint in _CTA_FINAL_SENTENCE_HINTS):
            issues.append("cta_not_clear_in_final_sentence")

    cleaned = sanitize_body(raw_body, vocab_taboo=taboos)
    all_issues = list(dict.fromkeys(hard_violations + issues))
    return ValidationResult(
        passed=len(hard_violations) == 0,
        issues=all_issues,
        hard_violations=list(dict.fromkeys(hard_violations)),
        cleaned_body=cleaned,
    )
