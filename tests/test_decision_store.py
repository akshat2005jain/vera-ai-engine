"""Decision engine & StateStore tests: simulated clock, scoped dedup, diffs, consent, traps, caps."""

from __future__ import annotations

import copy
import pytest

from tests.conftest import SIM_NOW, load_seed_contexts


@pytest.mark.asyncio
async def test_simulated_clock_expiry_not_wall_clock(client, expanded_dataset):
    """Triggers with April/May 2026 expires_at MUST fire at simulated 2026-04-26 even if wall clock is Dec 2026,
    and MUST be suppressed once simulated tick.now >= expires_at."""
    await load_seed_contexts(client, expanded_dataset, seed_only=True)
    trig = expanded_dataset["triggers"]["trg_010_ipl_match_delhi"]  # expires 2026-04-26T23:59:59+05:30
    await client.post("/v1/context", json={"scope": "trigger", "context_id": trig["id"], "version": 1, "payload": trig})

    # At 2026-04-26T20:00:00Z (01:30 IST next day) -> EXPIRED!
    r_exp = await client.post(
        "/v1/tick",
        json={"now": "2026-04-26T20:00:00Z", "available_triggers": [trig["id"]]},
    )
    assert r_exp.status_code == 200
    assert r_exp.json()["actions"] == []

    # Fresh app instance at simulated 2026-04-26T10:35:00Z -> ACTIVE!
    await client.post("/v1/teardown")
    await load_seed_contexts(client, expanded_dataset, seed_only=True)
    await client.post("/v1/context", json={"scope": "trigger", "context_id": trig["id"], "version": 1, "payload": trig})
    r_ok = await client.post(
        "/v1/tick",
        json={"now": SIM_NOW, "available_triggers": [trig["id"]]},
    )
    assert r_ok.status_code == 200
    assert len(r_ok.json()["actions"]) == 1


@pytest.mark.asyncio
async def test_scoped_dedup_across_merchants_sharing_category_suppression_key(client, expanded_dataset):
    """CRITICAL: Category-wide suppression_key 'research:dentists:2026-W17' must NOT block a 2nd dentist,
    while blocking duplicate sends to the SAME dentist."""
    await load_seed_contexts(client, expanded_dataset, seed_only=True)
    t_meera = copy.deepcopy(expanded_dataset["triggers"]["trg_001_research_digest_dentists"])
    t_bharat = copy.deepcopy(t_meera)
    t_bharat["id"] = "trg_001b_research_digest_bharat"
    t_bharat["merchant_id"] = "m_002_bharat_dentist_mumbai"
    # EXACT same suppression_key as Dr. Meera!
    assert t_bharat["suppression_key"] == t_meera["suppression_key"] == "research:dentists:2026-W17"

    t_meera_dup = copy.deepcopy(t_meera)
    t_meera_dup["id"] = "trg_001c_research_digest_meera_dup"

    for t in (t_meera, t_bharat, t_meera_dup):
        r = await client.post("/v1/context", json={"scope": "trigger", "context_id": t["id"], "version": 1, "payload": t})
        assert r.status_code == 200

    # Tick 1: both Meera and Bharat should receive actions!
    r1 = await client.post(
        "/v1/tick",
        json={"now": SIM_NOW, "available_triggers": [t_meera["id"], t_bharat["id"]]},
    )
    actions1 = r1.json()["actions"]
    merchants_sent = {a["merchant_id"] for a in actions1}
    assert merchants_sent == {"m_001_drmeera_dentist_delhi", "m_002_bharat_dentist_mumbai"}

    # Tick 2: duplicate trigger with SAME suppression_key for Dr. Meera MUST be suppressed!
    r2 = await client.post(
        "/v1/tick",
        json={"now": "2026-04-26T10:40:00Z", "available_triggers": [t_meera_dup["id"]]},
    )
    assert r2.json()["actions"] == []


def test_store_version_diff_tracking(expanded_dataset):
    """StateStore computes structured _diff on category, merchant, and customer version bumps."""
    from vera.store import StateStore

    store = StateStore()
    cat_v1 = copy.deepcopy(expanded_dataset["categories"]["dentists"])
    ok1, rec1 = store.upsert_context("category", "dentists", 1, cat_v1, "2026-04-26T09:45:00Z")
    assert ok1 and rec1.diff == {}

    # Bump category with a brand-new digest item
    cat_v2 = copy.deepcopy(cat_v1)
    cat_v2["digest"].append({
        "id": "d_phase3_new",
        "kind": "research",
        "title": "New Laser Study",
        "source": "JIDA Apr 2026",
        "summary": "44% faster healing",
        "actionable": "Share abstract",
    })
    ok2, rec2 = store.upsert_context("category", "dentists", 2, cat_v2, "2026-04-26T10:15:00Z")
    assert ok2
    assert "d_phase3_new" in rec2.diff.get("new_digest_ids", [])

    # Bump merchant with performance change + new signal
    m_v1 = copy.deepcopy(expanded_dataset["merchants"]["m_003_studio11_salon_hyderabad"])
    store.upsert_context("merchant", m_v1["merchant_id"], 1, m_v1, "2026-04-26T09:46:00Z")
    m_v2 = copy.deepcopy(m_v1)
    m_v2["performance"]["calls"] = 19
    m_v2["performance"]["delta_7d"]["calls_pct"] = -0.42
    m_v2["signals"].append("sudden_call_drop")
    ok_m2, rec_m2 = store.upsert_context("merchant", m_v1["merchant_id"], 2, m_v2, "2026-04-26T10:20:00Z")
    assert ok_m2
    assert rec_m2.diff["perf_changes"]["calls"] == {"old": 62, "new": 19}
    assert rec_m2.diff["perf_changes"]["delta_7d.calls_pct"] == {"old": 0.20, "new": -0.42}
    assert "sudden_call_drop" in rec_m2.diff["new_signals"]

    # After a tick has happened, a brand-new customer is flagged is_new_midtest_customer
    store.mark_tick("2026-04-26T10:25:00Z")
    c_new = copy.deepcopy(expanded_dataset["customers"]["c_001_priya_for_m001"])
    c_new["customer_id"] = "c_999_surprise"
    ok_c, rec_c = store.upsert_context("customer", "c_999_surprise", 1, c_new, "2026-04-26T10:26:00Z")
    assert ok_c
    assert rec_c.diff.get("is_new_midtest_customer") is True


@pytest.mark.asyncio
async def test_consent_and_reachability_gates(client, expanded_dataset):
    """Unreachable/unconsented customers (c_015 anonymous + non-opted-in triggers) MUST be suppressed."""
    await load_seed_contexts(client, expanded_dataset, seed_only=False)

    # 1) Anonymous walk-in customer c_015 (phone_redacted=null, channel=none_recorded, reminder_opt_in=false, scope=[])
    t_c015 = {
        "id": "trg_test_c015_unconsented",
        "scope": "customer",
        "kind": "recall_due",
        "source": "internal",
        "merchant_id": "m_010_sunrisepharm_pharmacy_lucknow",
        "customer_id": "c_015_anonymous_for_m010",
        "payload": {"service_due": "checkup"},
        "urgency": 3,
        "suppression_key": "recall:c_015:test",
        "expires_at": "2026-06-30T00:00:00Z",
    }
    await client.post("/v1/context", json={"scope": "trigger", "context_id": t_c015["id"], "version": 1, "payload": t_c015})

    # 2) All generated customer triggers whose target customer has reminder_opt_in == False
    non_opted_tids: list[str] = [t_c015["id"]]
    for tid, trig in expanded_dataset["triggers"].items():
        if trig.get("scope") == "customer":
            cid = trig.get("customer_id")
            cust = expanded_dataset["customers"].get(cid, {})
            if cust.get("preferences", {}).get("reminder_opt_in") is False:
                await client.post("/v1/context", json={"scope": "trigger", "context_id": tid, "version": 1, "payload": trig})
                non_opted_tids.append(tid)

    assert len(non_opted_tids) >= 2  # c_015 + expanded non-opted-in triggers (trg_070, trg_079, trg_085, trg_089)
    r = await client.post("/v1/tick", json={"now": SIM_NOW, "available_triggers": non_opted_tids})
    assert r.status_code == 200
    assert r.json()["actions"] == [], f"Non-opted-in customers should be suppressed, got: {r.json()['actions']}"


@pytest.mark.asyncio
async def test_cross_vertical_placeholder_traps_t08_t29_and_diwali_t18(client, expanded_dataset):
    """T08 (chronic_refill_due on dentist), T29 (recall_due on gym with promo-only consent),
    and T18 (Diwali 188 days away, urgency 1) MUST be suppressed by decision gates."""
    await load_seed_contexts(client, expanded_dataset, seed_only=False)
    by_test_id = {p["test_id"]: p["trigger_id"] for p in expanded_dataset["test_pairs"]}

    trap_tids = [by_test_id["T08"], by_test_id["T29"], by_test_id["T18"]]
    for tid in trap_tids:
        trig = expanded_dataset["triggers"][tid]
        await client.post("/v1/context", json={"scope": "trigger", "context_id": tid, "version": 1, "payload": trig})

    r = await client.post("/v1/tick", json={"now": SIM_NOW, "available_triggers": trap_tids})
    assert r.status_code == 200
    actions = r.json()["actions"]
    emitted_tids = {a["trigger_id"] for a in actions}
    assert by_test_id["T08"] not in emitted_tids, "T08 cross-vertical chronic_refill_due on dentist must be suppressed"
    assert by_test_id["T29"] not in emitted_tids, "T29 cross-vertical recall_due on gym must be suppressed"
    assert by_test_id["T18"] not in emitted_tids, "T18 Diwali 188d horizon trap must be suppressed"


@pytest.mark.asyncio
async def test_max_one_merchant_facing_per_merchant_per_tick_and_hard_20_cap(client, expanded_dataset):
    """(1) At most 1 merchant-facing message per merchant per tick; (2) Hard cap of 20 actions per tick."""
    await load_seed_contexts(client, expanded_dataset, seed_only=False)

    # Part 1: Push TWO triggers for Dr. Bharat (m_002) in the same tick -> max 1 emitted!
    t4 = expanded_dataset["triggers"]["trg_004_perf_dip_bharat"]
    t5 = expanded_dataset["triggers"]["trg_005_renewal_due_bharat"]
    await client.post("/v1/context", json={"scope": "trigger", "context_id": t4["id"], "version": 1, "payload": t4})
    await client.post("/v1/context", json={"scope": "trigger", "context_id": t5["id"], "version": 1, "payload": t5})

    r_bharat = await client.post("/v1/tick", json={"now": SIM_NOW, "available_triggers": [t4["id"], t5["id"]]})
    assert r_bharat.status_code == 200
    bharat_actions = r_bharat.json()["actions"]
    assert len(bharat_actions) == 1

    # Part 2: Push 25 distinct valid triggers across 25 distinct merchants -> hard cap <= 20!
    await client.post("/v1/teardown")
    await load_seed_contexts(client, expanded_dataset, seed_only=False)
    all_mids = sorted(expanded_dataset["merchants"].keys())[:25]
    batch_tids: list[str] = []
    for idx, mid in enumerate(all_mids):
        tid = f"trg_cap_test_{idx:02d}"
        urgency = 5 if idx < 5 else (3 if idx < 15 else 1)
        trig = {
            "id": tid,
            "scope": "merchant",
            "kind": "perf_spike",
            "source": "internal",
            "merchant_id": mid,
            "customer_id": None,
            "payload": {"metric": "calls", "delta_pct": 0.18, "window": "7d", "vs_baseline": 10},
            "urgency": urgency,
            "suppression_key": f"cap_test:{mid}:2026-W17",
            "expires_at": "2026-06-30T00:00:00Z",
        }
        await client.post("/v1/context", json={"scope": "trigger", "context_id": tid, "version": 1, "payload": trig})
        batch_tids.append(tid)

    r_cap = await client.post("/v1/tick", json={"now": SIM_NOW, "available_triggers": batch_tids})
    assert r_cap.status_code == 200
    cap_actions = r_cap.json()["actions"]
    assert len(cap_actions) == 20
    # All 5 urgency-5 triggers MUST be included in top 20!
    emitted_ids = {a["trigger_id"] for a in cap_actions}
    for i in range(5):
        assert f"trg_cap_test_{i:02d}" in emitted_ids
