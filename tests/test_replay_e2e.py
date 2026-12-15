"""End-to-end tests: 30 canonical pairs, Phase 3 injections, Phase 4 Replay, and 10 req/s stress test."""

from __future__ import annotations

import asyncio
import copy
import re
import time
import pytest

from tests.conftest import SIM_NOW, load_seed_contexts

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
DOUBLE_DR_RE = re.compile(r"\bDr\.\s+Dr\.", re.IGNORECASE)
QUALIFYING_BANNED = ["would you", "do you", "can you tell", "what if", "how about"]
ACTIONING_EXPECTED = ["done", "sending", "draft", "here", "confirm", "proceed", "next"]


@pytest.mark.asyncio
async def test_all_30_canonical_test_pairs_e2e(client, expanded_dataset):
    """Run every single one of the 30 canonical test_pairs.json through the live HTTP server."""
    await load_seed_contexts(client, expanded_dataset, seed_only=False)
    cats = expanded_dataset["categories"]
    merchants = expanded_dataset["merchants"]
    triggers = expanded_dataset["triggers"]

    sent_count = 0
    seen_conv_ids: set[str] = set()

    for pair in expanded_dataset["test_pairs"]:
        tid = pair["trigger_id"]
        trig = triggers[tid]
        merch = merchants[pair["merchant_id"]]
        cat = cats[merch["category_slug"]]

        r_ctx = await client.post(
            "/v1/context",
            json={"scope": "trigger", "context_id": tid, "version": 1, "payload": trig},
        )
        assert r_ctx.status_code in (200, 409)
        r_tick = await client.post("/v1/tick", json={"now": SIM_NOW, "available_triggers": [tid]})
        assert r_tick.status_code == 200
        actions = r_tick.json()["actions"]

        for act in actions:
            sent_count += 1
            assert act["conversation_id"] not in seen_conv_ids
            seen_conv_ids.add(act["conversation_id"])
            assert act["body"].strip()
            assert act["rationale"].strip()
            assert not URL_RE.search(act["body"])
            assert not DOUBLE_DR_RE.search(act["body"])
            assert "))" not in act["body"] and "((" not in act["body"], f"Nested parens in {pair['test_id']}: {act['body']}"
            # Routine v1 triggers (without version-bumped contexts) must NOT falsely claim phase3_fresh_delta
            assert "phase3 fresh delta" not in act["rationale"].lower(), (
                f"False phase3_fresh_delta on normal v1 pair {pair['test_id']}: {act['rationale']}"
            )
            # Never celebrate a below-peers stat as "great momentum"
            if "below peers" in act["body"].lower():
                assert "great momentum" not in act["body"].lower(), f"Contradictory copy in {pair['test_id']}: {act['body']}"
            assert act["template_params"] and all(isinstance(p, str) and p.strip() for p in act["template_params"])

            # Verify no taboo leak
            taboos = cat.get("voice", {}).get("vocab_taboo") or []
            for raw_t in taboos:
                core = re.sub(r"\([^)]*\)", "", str(raw_t)).strip().lower()
                if core and len(core) >= 3:
                    assert not re.search(rf"\b{re.escape(core)}\b", act["body"].lower()), (
                        f"{pair['test_id']} leaked taboo {core!r}: {act['body']}"
                    )

    # At least 20+ legitimate pairs should emit (while traps like T08/T29/T18 are cleanly suppressed)
    assert sent_count >= 20, f"Expected >=20 canonical pairs emitted, only got {sent_count}"


@pytest.mark.asyncio
async def test_phase3_midtest_digest_perf_and_surprise_customer(client, expanded_dataset):
    """Phase 3 Adaptive Injection: category digest v2, merchant perf v2, and surprise customer + 2-min-later recall."""
    await load_seed_contexts(client, expanded_dataset, seed_only=True)

    # Trigger initial tick so store marks mid-test phase
    r0 = await client.post("/v1/tick", json={"now": "2026-04-26T10:00:00Z", "available_triggers": []})
    assert r0.status_code == 200

    # 1) Category v2 new digest injection
    dent_v2 = copy.deepcopy(expanded_dataset["categories"]["dentists"])
    dent_v2["digest"].append({
        "id": "d_2026W17_phase3_laser",
        "kind": "research",
        "title": "IDA Laser Sterilization Study",
        "source": "JIDA Apr 2026 p.22",
        "trial_n": 820,
        "summary": "820-patient clinical trial showed adjunct diode laser improved pocket healing by 44%.",
        "actionable": "Offer 2-min protocol abstract to periodontics-focused dentists.",
    })
    assert (await client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 2, "payload": dent_v2, "delivered_at": "2026-04-26T10:05:00Z"})).status_code == 200
    t_laser = {
        "id": "trg_p3_laser",
        "scope": "merchant",
        "kind": "research_digest",
        "source": "external",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "customer_id": None,
        "payload": {"category": "dentists", "top_item_id": "d_2026W17_phase3_laser"},
        "urgency": 3,
        "suppression_key": "research:dentists:p3_laser",
        "expires_at": "2026-05-05T00:00:00Z",
    }
    await client.post("/v1/context", json={"scope": "trigger", "context_id": t_laser["id"], "version": 1, "payload": t_laser})
    acts_laser = (await client.post("/v1/tick", json={"now": "2026-04-26T10:05:00Z", "available_triggers": [t_laser["id"]]})).json()["actions"]
    assert len(acts_laser) == 1
    assert "44" in acts_laser[0]["body"] or "820" in acts_laser[0]["body"] or "laser" in acts_laser[0]["body"].lower()
    assert "jida" in acts_laser[0]["body"].lower()

    # 2) Merchant v2 sudden performance shift
    m3_v2 = copy.deepcopy(expanded_dataset["merchants"]["m_003_studio11_salon_hyderabad"])
    m3_v2["performance"]["calls"] = 19
    m3_v2["performance"]["delta_7d"]["calls_pct"] = -0.42
    assert (await client.post("/v1/context", json={"scope": "merchant", "context_id": m3_v2["merchant_id"], "version": 2, "payload": m3_v2, "delivered_at": "2026-04-26T10:10:00Z"})).status_code == 200
    t_m3 = {
        "id": "trg_p3_m3_dip",
        "scope": "merchant",
        "kind": "perf_dip",
        "source": "internal",
        "merchant_id": m3_v2["merchant_id"],
        "customer_id": None,
        "payload": {"metric": "calls", "delta_pct": -0.42, "window": "7d", "vs_baseline": 62},
        "urgency": 4,
        "suppression_key": "perf_dip:m003:p3",
        "expires_at": "2026-05-05T00:00:00Z",
    }
    await client.post("/v1/context", json={"scope": "trigger", "context_id": t_m3["id"], "version": 1, "payload": t_m3})
    acts_m3 = (await client.post("/v1/tick", json={"now": "2026-04-26T10:10:00Z", "available_triggers": [t_m3["id"]]})).json()["actions"]
    assert len(acts_m3) == 1
    assert "42" in acts_m3[0]["body"] or "19" in acts_m3[0]["body"]

    # 3) Surprise mid-test customer + recall_due arriving 2 simulated minutes later
    c_surp = {
        "customer_id": "c_999_nandini_for_m001",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "identity": {"name": "Nandini", "phone_redacted": "<phone>", "language_pref": "hi-en mix", "age_band": "28-35"},
        "relationship": {"first_visit": "2025-10-01", "last_visit": "2025-10-15", "visits_total": 3, "services_received": ["cleaning"], "lifetime_value": 1200},
        "state": "lapsed_soft",
        "preferences": {"preferred_slots": "weekday_evening", "channel": "whatsapp", "reminder_opt_in": True},
        "consent": {"opted_in_at": "2025-10-01", "scope": ["recall_reminders", "appointment_reminders"]},
    }
    assert (await client.post("/v1/context", json={"scope": "customer", "context_id": c_surp["customer_id"], "version": 1, "payload": c_surp, "delivered_at": "2026-04-26T10:15:00Z"})).status_code == 200
    t_surp = {
        "id": "trg_p3_recall_nandini",
        "scope": "customer",
        "kind": "recall_due",
        "source": "internal",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "customer_id": c_surp["customer_id"],
        "payload": {
            "service_due": "6_month_cleaning",
            "available_slots": [
                {"iso": "2026-04-28T18:00:00+05:30", "label": "Tue 28 Apr, 6pm"},
                {"iso": "2026-04-29T17:30:00+05:30", "label": "Wed 29 Apr, 5:30pm"},
            ],
        },
        "urgency": 3,
        "suppression_key": "recall:c_999_nandini:6mo",
        "expires_at": "2026-05-15T00:00:00Z",
    }
    await client.post("/v1/context", json={"scope": "trigger", "context_id": t_surp["id"], "version": 1, "payload": t_surp, "delivered_at": "2026-04-26T10:17:00Z"})
    acts_surp = (await client.post("/v1/tick", json={"now": "2026-04-26T10:17:00Z", "available_triggers": [t_surp["id"]]})).json()["actions"]
    assert len(acts_surp) == 1
    assert acts_surp[0]["send_as"] == "merchant_on_behalf"
    assert acts_surp[0]["customer_id"] == c_surp["customer_id"]
    assert "nandini" in acts_surp[0]["body"].lower()


@pytest.mark.asyncio
async def test_phase4_top10_replay_scenarios(client, expanded_dataset):
    """Test ALL Phase 4 Top-10 Replay scenarios:
    - Auto-reply hell (same conv_id AND rotating conv_auto_1..4)
    - Intent transition (action words, zero qualifying phrases, zero verbatim repeat)
    - Hostile STOP + opt-out suppression
    - Hostile operational anger without STOP -> calm fix -> 2nd hostile ends
    - Off-topic GST curveball -> polite boundary pivot -> 2nd off-topic ends
    - Multilingual reply mirroring
    """
    await load_seed_contexts(client, expanded_dataset, seed_only=True)
    auto_msg = "Thank you for contacting us! Our team will respond shortly."

    # 1a) Auto-reply hell on SAME conversation_id -> wait, wait, end
    same_actions = []
    for i in range(1, 5):
        r = await client.post(
            "/v1/reply",
            json={
                "conversation_id": "conv_same_auto",
                "merchant_id": "m_001_drmeera_dentist_delhi",
                "from_role": "merchant",
                "message": auto_msg,
                "received_at": f"2026-04-26T11:0{i}:00Z",
                "turn_number": i + 1,
            },
        )
        assert r.status_code == 200
        same_actions.append(r.json()["action"])
        if r.json()["action"] == "end":
            break
    assert same_actions[:2] == ["wait", "wait"]
    assert same_actions[-1] == "end"

    # 1b) Auto-reply hell on ROTATING conv_auto_1..4 (judge_simulator.py quirk!)
    rot_actions = []
    for i in range(1, 5):
        r = await client.post(
            "/v1/reply",
            json={
                "conversation_id": f"conv_auto_{i}",
                "merchant_id": "m_006_southindiancafe_restaurant_bangalore",
                "from_role": "merchant",
                "message": auto_msg,
                "received_at": f"2026-04-26T11:1{i}:00Z",
                "turn_number": i + 1,
            },
        )
        assert r.status_code == 200
        rot_actions.append(r.json()["action"])
        if r.json()["action"] == "end":
            break
    assert "end" in rot_actions, f"Rotating conv_auto_1..4 never ended: {rot_actions}"

    # 2) Intent transition: curiosity -> commitment -> ZERO qualifying phrases + actioning words + ZERO repetition
    r_q = await client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_intent_flow",
            "merchant_id": "m_003_studio11_salon_hyderabad",
            "from_role": "merchant",
            "message": "How much effort does it take and what would it look like?",
            "received_at": "2026-04-26T11:20:00Z",
            "turn_number": 2,
        },
    )
    assert r_q.status_code == 200 and r_q.json()["action"] == "send"
    body_q = r_q.json()["body"]

    r_go = await client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_intent_flow",
            "merchant_id": "m_003_studio11_salon_hyderabad",
            "from_role": "merchant",
            "message": "Ok lets do it. Whats next?",
            "received_at": "2026-04-26T11:21:00Z",
            "turn_number": 3,
        },
    )
    assert r_go.status_code == 200 and r_go.json()["action"] == "send"
    body_go = r_go.json()["body"]
    assert body_go != body_q, "Verbatim repeat across turns!"
    assert not any(q in body_go.lower() for q in QUALIFYING_BANNED), f"Qualifying phrase in action mode: {body_go}"
    assert any(a in body_go.lower() for a in ACTIONING_EXPECTED), f"Missing action word in action mode: {body_go}"

    # 3a) Hostile STOP -> immediate end + future triggers for this merchant suppressed!
    r_stop = await client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_hostile_stop",
            "merchant_id": "m_005_pizzajunction_restaurant_delhi",
            "from_role": "merchant",
            "message": "Stop messaging me. This is useless spam.",
            "received_at": "2026-04-26T11:25:00Z",
            "turn_number": 2,
        },
    )
    assert r_stop.status_code == 200 and r_stop.json()["action"] == "end"
    t_blocked = {
        "id": "trg_after_hostile_stop",
        "scope": "merchant",
        "kind": "curious_ask_due",
        "source": "internal",
        "merchant_id": "m_005_pizzajunction_restaurant_delhi",
        "customer_id": None,
        "payload": {"ask_template": "what_service_in_demand_this_week"},
        "urgency": 3,
        "suppression_key": "curious:m005:after_stop",
        "expires_at": "2026-05-10T00:00:00Z",
    }
    await client.post("/v1/context", json={"scope": "trigger", "context_id": t_blocked["id"], "version": 1, "payload": t_blocked})
    r_tick_blocked = await client.post("/v1/tick", json={"now": "2026-04-26T11:26:00Z", "available_triggers": [t_blocked["id"]]})
    assert r_tick_blocked.json()["actions"] == []

    # 3b) Hostile operational anger WITHOUT STOP -> calm de-escalation send (NOT generic curiosity!)
    r_ops1 = await client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_ops_anger",
            "merchant_id": "m_002_bharat_dentist_mumbai",
            "from_role": "merchant",
            "message": "My Google listing still shows temporarily closed! Why isn't it updated yet?",
            "received_at": "2026-04-26T11:30:00Z",
            "turn_number": 2,
        },
    )
    assert r_ops1.status_code == 200 and r_ops1.json()["action"] == "send"
    ops_body_low = r_ops1.json()["body"].lower()
    assert any(k in ops_body_low for k in ("sorry", "frustrat", "24", "48", "unverified", "google")), (
        f"Operational anger misclassified / missed calm factual fix: {r_ops1.json()}"
    )
    assert "grounded snapshot" not in ops_body_low, f"Ops anger hit generic curiosity path: {r_ops1.json()}"

    # 3c) Off-topic GST curveball -> polite boundary + pivot -> 2nd off-topic ends
    r_gst1 = await client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_gst_curveball",
            "merchant_id": "m_009_apollo_pharmacy_jaipur",
            "from_role": "merchant",
            "message": "Can you also help me file my GST?",
            "received_at": "2026-04-26T11:35:00Z",
            "turn_number": 2,
        },
    )
    assert r_gst1.status_code == 200 and r_gst1.json()["action"] == "send"
    assert "gst" in r_gst1.json()["body"].lower() or "ca" in r_gst1.json()["body"].lower() or "outside" in r_gst1.json()["body"].lower()

    r_gst2 = await client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_gst_curveball",
            "merchant_id": "m_009_apollo_pharmacy_jaipur",
            "from_role": "merchant",
            "message": "Forget that, just file my GST tax return now.",
            "received_at": "2026-04-26T11:36:00Z",
            "turn_number": 3,
        },
    )
    assert r_gst2.status_code == 200 and r_gst2.json()["action"] == "end"

    # 4) Multilingual Hindi/Hinglish reply mirroring (MUST include genuine Hindi/Hinglish markers, not pure English!)
    r_hi = await client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_hinglish_mirror",
            "merchant_id": "m_009_apollo_pharmacy_jaipur",
            "from_role": "merchant",
            "message": "Haan bilkul bhejo, mujhe judrna hai. Aage kya karna hai?",
            "received_at": "2026-04-26T11:40:00Z",
            "turn_number": 2,
        },
    )
    assert r_hi.status_code == 200 and r_hi.json()["action"] == "send"
    b_hi = r_hi.json()["body"].lower()
    assert any(w in b_hi for w in ("aap", "hai", "hain", "kar", "bhej", "taiyaar", "shuru", "bilkul", "karein", "ji")), (
        f"Hinglish inbound did not receive Hinglish-mirrored reply: {r_hi.json()['body']}"
    )
    assert any(a in b_hi for a in ACTIONING_EXPECTED), f"Hinglish action reply missing actioning keyword: {b_hi}"
    assert not any(q in b_hi for q in QUALIFYING_BANNED)


@pytest.mark.asyncio
async def test_concurrent_10rps_ticks_and_lock_free_healthz_latency(client, expanded_dataset):
    """Stress test: concurrent ticks, replies, and lock-free healthz probes under load."""
    await load_seed_contexts(client, expanded_dataset, seed_only=False)

    # Push 10 distinct merchant triggers
    tids: list[str] = []
    for idx, mid in enumerate(sorted(expanded_dataset["merchants"].keys())[:10]):
        tid = f"trg_stress_{idx:02d}"
        trig = {
            "id": tid,
            "scope": "merchant",
            "kind": "perf_spike",
            "source": "internal",
            "merchant_id": mid,
            "customer_id": None,
            "payload": {"metric": "calls", "delta_pct": 0.15, "window": "7d", "vs_baseline": 12},
            "urgency": 2,
            "suppression_key": f"stress:{mid}:W17",
            "expires_at": "2026-06-30T00:00:00Z",
        }
        await client.post("/v1/context", json={"scope": "trigger", "context_id": tid, "version": 1, "payload": trig})
        tids.append(tid)

    async def timed_healthz() -> float:
        t0 = time.perf_counter()
        r = await client.get("/v1/healthz")
        assert r.status_code == 200 and r.json()["status"] == "ok"
        return (time.perf_counter() - t0) * 1000.0

    async def timed_tick(batch: list[str]) -> float:
        t0 = time.perf_counter()
        r = await client.post("/v1/tick", json={"now": SIM_NOW, "available_triggers": batch})
        assert r.status_code == 200
        return (time.perf_counter() - t0) * 1000.0

    async def timed_reply(i: int) -> float:
        t0 = time.perf_counter()
        r = await client.post(
            "/v1/reply",
            json={
                "conversation_id": f"conv_stress_{i}",
                "merchant_id": "m_001_drmeera_dentist_delhi",
                "from_role": "merchant",
                "message": "What would it look like?",
                "turn_number": 2,
            },
        )
        assert r.status_code == 200 and r.json()["action"] == "send"
        return (time.perf_counter() - t0) * 1000.0

    # Launch 25 concurrent requests (10 healthz + 5 ticks + 10 replies) simultaneously
    hz_tasks = [timed_healthz() for _ in range(10)]
    tick_tasks = [timed_tick(tids[i * 2 : (i + 1) * 2]) for i in range(5)]
    reply_tasks = [timed_reply(i) for i in range(10)]

    t_all0 = time.perf_counter()
    results = await asyncio.gather(*hz_tasks, *tick_tasks, *reply_tasks)
    total_ms = (time.perf_counter() - t_all0) * 1000.0

    hz_lats = results[:10]
    tick_lats = results[10:15]
    reply_lats = results[15:]

    assert max(hz_lats) < 250.0, f"Healthz blocked under concurrency: max={max(hz_lats):.1f}ms"
    assert max(tick_lats) < 5000.0, f"Tick too slow: max={max(tick_lats):.1f}ms"
    assert max(reply_lats) < 5000.0, f"Reply too slow: max={max(reply_lats):.1f}ms"
    assert total_ms < 5000.0, f"25 concurrent requests took {total_ms:.1f}ms"
