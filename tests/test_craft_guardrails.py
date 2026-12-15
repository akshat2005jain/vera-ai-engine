"""Craft, guardrail, strategic-judgment, proxy-recipient, and unseen-vertical tests."""

from __future__ import annotations

import copy
import re
import pytest

from tests.conftest import SIM_NOW, load_seed_contexts

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
DOUBLE_DR_RE = re.compile(r"\bDr\.\s+Dr\.", re.IGNORECASE)
INTERNAL_LEAK_RE = re.compile(
    r"(?:\bMerchantContext\b|\bCategoryContext\b|\bmerchant_on_behalf\b|\blapsed_soft\b|"
    r"\blapsed_hard\b|\bstale_posts:\d+d\b|\bctr_below_peer_median\b|\bhigh_risk_adult_cohort\b|"
    r"\btrg_\d+|\bd_2026W\d+)"
)


def _assert_clean_message(action: dict, category: dict) -> None:
    body = action["body"]
    assert body.strip(), "Message body must be non-empty"
    assert action["rationale"].strip(), "Rationale must be non-empty"
    assert not URL_RE.search(body), f"URL leaked in body: {body}"
    assert not DOUBLE_DR_RE.search(body), f"Double 'Dr. Dr.' bug in body: {body}"
    assert not INTERNAL_LEAK_RE.search(body), f"Internal jargon leaked in body: {body}"
    assert not re.search(r"\b[6-9]\d{9}\b", body), f"Fabricated 10-digit phone number in body: {body}"
    assert "))" not in body and "((" not in body, f"Awkward double-nested parentheses in body: {body}"
    assert "mr. sharma ji" not in body.lower(), f"Awkward 'Mr. Sharma ji' salutation: {body}"
    assert "(numbers in alert)" not in body.lower(), f"Literal placeholder '(numbers in alert)' leaked: {body}"

    voice = category.get("voice", {})
    taboos = voice.get("vocab_taboo") or voice.get("taboos") or []
    body_low = body.lower()
    for raw_t in taboos:
        core = re.sub(r"\([^)]*\)", "", str(raw_t)).strip().lower()
        if core and len(core) >= 3:
            assert not re.search(rf"\b{re.escape(core)}\b", body_low), (
                f"Taboo phrase {core!r} leaked into body: {body}"
            )


async def _run_single_trigger(client, trig: dict, now: str = SIM_NOW) -> dict:
    r_ctx = await client.post(
        "/v1/context",
        json={"scope": "trigger", "context_id": trig["id"], "version": 1, "payload": trig},
    )
    assert r_ctx.status_code in (200, 409)
    r_tick = await client.post("/v1/tick", json={"now": now, "available_triggers": [trig["id"]]})
    assert r_tick.status_code == 200
    actions = r_tick.json()["actions"]
    assert len(actions) == 1, f"Expected 1 action for {trig['id']}, got {actions}"
    return actions[0]


@pytest.mark.asyncio
async def test_all_10_case_study_anchor_scenarios(client, expanded_dataset):
    """Verify craft quality, zero hallucination, citations, strategic reframes, and proxy handling
    across all 10 official Case Study anchor triggers."""
    await load_seed_contexts(client, expanded_dataset, seed_only=True)
    cats = expanded_dataset["categories"]
    trigs = expanded_dataset["triggers"]

    # CS1: Dentists / Research Digest (Dr. Meera) — JIDA citation, 2,100/38%, 124 high-risk adults, "Dr. Meera"
    a1 = await _run_single_trigger(client, trigs["trg_001_research_digest_dentists"])
    _assert_clean_message(a1, cats["dentists"])
    assert a1["send_as"] == "vera" and a1["customer_id"] is None
    assert "dr. meera" in a1["body"].lower()
    assert "jida" in a1["body"].lower()
    assert "38" in a1["body"] or "2,100" in a1["body"] or "2100" in a1["body"]

    # CS2: Dentists / Recall Reminder (Priya) — merchant_on_behalf, slots, ₹299, hi-en mix, NO ungrounded "fluoride" hallucination unless from offer
    a2 = await _run_single_trigger(client, trigs["trg_003_recall_due_priya"])
    _assert_clean_message(a2, cats["dentists"])
    assert a2["send_as"] == "merchant_on_behalf" and a2["customer_id"] == "c_001_priya_for_m001"
    assert "priya" in a2["body"].lower()
    assert "299" in a2["body"]
    assert "wed 5 nov" in a2["body"].lower() or "thu 6 nov" in a2["body"].lower()

    # CS3: Salons / Bridal Followup (Kavya) — NO fabricated ₹2,499 skin-prep price!
    a3 = await _run_single_trigger(client, trigs["trg_007_bridal_followup_kavya"])
    _assert_clean_message(a3, cats["salons"])
    assert a3["send_as"] == "merchant_on_behalf" and a3["customer_id"] == "c_005_kavya_for_m003"
    assert "kavya" in a3["body"].lower()
    assert "2,499" not in a3["body"] and "2499" not in a3["body"], f"Fabricated CS3 price ₹2,499 leaked: {a3['body']}"

    # CS4: Salons / Curious Ask (Studio11) — Lakshmi + sharp grounded anchor (+20% calls / balayage / hair spa)
    a4 = await _run_single_trigger(client, trigs["trg_008_curious_ask_studio11"])
    _assert_clean_message(a4, cats["salons"])
    assert "lakshmi" in a4["body"].lower()
    assert any(k in a4["body"].lower() for k in ("20%", "balayage", "hair spa", "studio11"))

    # CS5: Restaurants / Saturday IPL Match (SK Pizza Junction) — CONTRARIAN delivery-only BOGO advice!
    a5 = await _run_single_trigger(client, trigs["trg_010_ipl_match_delhi"])
    _assert_clean_message(a5, cats["restaurants"])
    b5 = a5["body"].lower()
    assert "suresh" in b5
    assert "dc vs mi" in b5 or "arun jaitley" in b5
    assert "delivery" in b5 and ("12%" in b5 or "dine-in" in b5 or "dine in" in b5 or "at home" in b5 or "covers" in b5)

    # CS6: Restaurants / Active Planning Intent (Mylari Corporate Thali) — NO fabricated building names!
    a6 = await _run_single_trigger(client, trigs["trg_013_corporate_thali_planning"])
    _assert_clean_message(a6, cats["restaurants"])
    b6 = a6["body"].lower()
    assert "suresh" in b6 and "thali" in b6
    for fake_bldg in ("embassy tech", "rmz eco", "sigma soft"):
        assert fake_bldg not in b6, f"Fabricated CS6 building name leaked: {a6['body']}"

    # CS7: Gyms / Seasonal Dip Reframe (PowerHouse Fitness) — reassures normal Apr-Jun lull, references 245 members / 30%
    a7 = await _run_single_trigger(client, trigs["trg_014_seasonal_acquisition_dip_powerhouse"])
    _assert_clean_message(a7, cats["gyms"])
    b7 = a7["body"].lower()
    assert "karthik" in b7
    assert "30%" in b7 or "245" in b7
    assert any(k in b7 for k in ("normal", "seasonal", "lull", "apr", "retention", "ad spend"))

    # CS8: Gyms / Lapsed Customer Winback (Rashmi) — warm no-shame tone, NO fabricated ₹499 or unverified HIIT class!
    a8 = await _run_single_trigger(client, trigs["trg_015_winback_rashmi"])
    _assert_clean_message(a8, cats["gyms"])
    b8 = a8["body"].lower()
    assert "rashmi" in b8
    assert "499" not in b8, f"Fabricated ₹499 (PowerHouse only has 3 FREE Trial Classes) leaked: {a8['body']}"

    # CS9: Pharmacies / Supply Recall Alert (Apollo Health Plus) — batch IDs, 240 chronic-Rx, NO fabricated '22'!
    a9 = await _run_single_trigger(client, trigs["trg_018_supply_atorvastatin_recall"])
    _assert_clean_message(a9, cats["pharmacies"])
    assert "ramesh" in a9["body"].lower()
    assert "AT2024-1102" in a9["body"] and "AT2024-1108" in a9["body"]
    assert "240" in a9["body"] or "chronic" in a9["body"].lower()
    assert not re.search(r"\b22\b", a9["body"]), f"Fabricated CS9 count '22' leaked: {a9['body']}"

    # CS10: Pharmacies / Chronic Refill (Mr. Sharma via son) — molecules, senior 15% / >₹499, NO fabricated ₹1,420 or phone!
    a10 = await _run_single_trigger(client, trigs["trg_019_chronic_refill_grandfather"])
    _assert_clean_message(a10, cats["pharmacies"])
    b10 = a10["body"].lower()
    assert a10["send_as"] == "merchant_on_behalf" and a10["customer_id"] == "c_013_grandfather_for_m009"
    assert "metformin" in b10 and "atorvastatin" in b10 and "telmisartan" in b10
    assert "sharma" in b10
    assert "1,420" not in a10["body"] and "1420" not in a10["body"], f"Fabricated CS10 ₹1,420 leaked: {a10['body']}"
    assert "9876543210" not in a10["body"], f"Fabricated CS10 phone leaked: {a10['body']}"


@pytest.mark.asyncio
async def test_strategic_craft_competitor_value_first_double_dr_and_proxy_parent(client, expanded_dataset):
    """Test competitor differentiation, value-first expired rescue, zero 'Dr. Dr.' bug, and parent proxy."""
    await load_seed_contexts(client, expanded_dataset, seed_only=False)
    cats = expanded_dataset["categories"]
    trigs = expanded_dataset["triggers"]

    # 1) Competitor opened (Smile Studio ₹199 vs Dr. Meera ₹299) -> differentiate, do NOT advise undercutting!
    a_comp = await _run_single_trigger(client, trigs["trg_023_competitor_opened_dentist"])
    _assert_clean_message(a_comp, cats["dentists"])
    b_comp = a_comp["body"].lower()
    assert "smile studio" in b_comp and "199" in b_comp
    assert any(k in b_comp for k in ("trust", "review", "value", "differenti", "don't cut", "avoid", "price war", "patient", "299"))

    # 2) Expired merchant value-first rescue (m_004 Glamour Lounge, expired 38d, previously ignored expiry msg)
    a_win = await _run_single_trigger(client, trigs["trg_009_winback_glamour"])
    _assert_clean_message(a_win, cats["salons"])
    assert "anjali" in a_win["body"].lower()
    assert "pay now" not in a_win["body"].lower() and "invoice" not in a_win["body"].lower()

    # 3) Double "Dr. Dr." guard on generated dentist whose owner_first_name already includes "Dr. "
    dr_merch = next(
        m for m in expanded_dataset["merchants"].values()
        if m["category_slug"] == "dentists" and m["identity"]["owner_first_name"].startswith("Dr.")
    )
    t_dr = {
        "id": "trg_test_double_dr",
        "scope": "merchant",
        "kind": "research_digest",
        "source": "external",
        "merchant_id": dr_merch["merchant_id"],
        "customer_id": None,
        "payload": {"category": "dentists", "top_item_id": "d_2026W17_jida_fluoride"},
        "urgency": 2,
        "suppression_key": f"research:double_dr:{dr_merch['merchant_id']}",
        "expires_at": "2026-06-30T00:00:00Z",
    }
    a_dr = await _run_single_trigger(client, t_dr)
    _assert_clean_message(a_dr, cats["dentists"])
    assert not DOUBLE_DR_RE.search(a_dr["body"]), f"Dr. Dr. bug triggered: {a_dr['body']}"
    assert dr_merch["identity"]["owner_first_name"].lower() in a_dr["body"].lower()

    # 4) Proxy recipient (parent: Sumitra for child Karthik in trg_017_kids_yoga_trial_followup_karthik)
    a_proxy = await _run_single_trigger(client, trigs["trg_017_kids_yoga_trial_followup_karthik"])
    _assert_clean_message(a_proxy, cats["gyms"])
    b_proxy = a_proxy["body"].lower()
    assert "sumitra" in b_proxy or "karthik" in b_proxy
    assert "(parent:" not in b_proxy, f"Raw '(parent: ...)' schema string leaked verbatim: {a_proxy['body']}"


@pytest.mark.asyncio
async def test_unseen_synthetic_vertical_pet_care_and_weather_heatwave(client, synthetic_pet_care):
    """Zero-overfitting proof: brand-new unseen vertical 'pet_care' + unseen trigger 'weather_heatwave'."""
    pet_cat, pet_m, pet_t = synthetic_pet_care
    r1 = await client.post("/v1/context", json={"scope": "category", "context_id": pet_cat["slug"], "version": 1, "payload": pet_cat})
    r2 = await client.post("/v1/context", json={"scope": "merchant", "context_id": pet_m["merchant_id"], "version": 1, "payload": pet_m})
    assert r1.status_code == 200 and r2.status_code == 200

    action = await _run_single_trigger(client, pet_t)
    _assert_clean_message(action, pet_cat)
    body_low = action["body"].lower()
    assert action["send_as"] == "vera" and action["customer_id"] is None
    assert "nikhil" in body_low
    assert any(tok in body_low for tok in ("43", "heatwave", "hydration", "paw"))
    assert "dr. nikhil" not in body_low  # pet_care salutations do NOT include "Dr."
    assert "city: pune" not in body_low, f"Raw key-value trigger dump leaked: {action['body']}"
    assert "rebooking rate:" not in body_low, f"Should prefer cohort count over ratio in compliance alert: {action['body']}"


def test_guardrails_unit_checks():
    """Direct deterministic guardrail verification: URLs, taboos, jargon, Dr. Dr., repetition, action-mode."""
    from vera.guardrails import (
        check_action_mode_compliance,
        is_repetitive,
        sanitize_body,
        validate_outbound_message,
    )

    # 1) URL blocking + sanitization
    res_url = validate_outbound_message(
        body="Dr. Meera, see https://example.com/offer for details. Reply YES.",
        cta="binary_yes_no",
        rationale="Grounded test.",
    )
    assert not res_url.passed
    assert any("url" in v.lower() for v in res_url.hard_violations)
    cleaned = sanitize_body("Dr. Dr. Asha, visit https://spam.in/x now.")
    assert "https://" not in cleaned
    assert "Dr. Dr." not in cleaned

    # 2) Taboo & internal jargon blocking
    res_bad = validate_outbound_message(
        body="Guaranteed miracle cure! Your stale_posts:22d and lapsed_soft patients need help.",
        cta="binary_yes_no",
        rationale="Test taboo and jargon.",
        vocab_taboo=["guaranteed", "miracle cure (always avoid)"],
        raw_internal_tokens={"stale_posts:22d"},
    )
    assert not res_bad.passed
    assert len(res_bad.hard_violations) >= 2

    # 3) Repetition detection
    prior = ["Dr. Meera, here is the JIDA abstract draft ready for your review. Reply CONFIRM to send."]
    assert is_repetitive(prior[0], prior) is True
    assert is_repetitive("Done! Your patient WhatsApp draft is confirmed and scheduled.", prior) is False

    # 4) Action-mode compliance firewall
    bad_action_issues = check_action_mode_compliance("Great! Would you like me to draft this for you?")
    assert len(bad_action_issues) >= 1
    good_action_issues = check_action_mode_compliance("Here's your draft ready to review — reply CONFIRM to proceed.")
    assert good_action_issues == []
