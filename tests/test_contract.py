"""Contract tests covering all 6 HTTP endpoints, status codes, schemas, and warmup counts."""

from __future__ import annotations

import json
import pytest

from tests.conftest import SIM_NOW


@pytest.mark.asyncio
async def test_healthz_initial_and_metadata_contract(client):
    """GET /v1/healthz returns all 4 zero counts; GET /v1/metadata returns all 7 required fields."""
    r_hz = await client.get("/v1/healthz")
    assert r_hz.status_code == 200
    hz = r_hz.json()
    assert hz["status"] == "ok"
    assert isinstance(hz["uptime_seconds"], int) and hz["uptime_seconds"] >= 0
    assert hz["contexts_loaded"] == {
        "category": 0,
        "merchant": 0,
        "customer": 0,
        "trigger": 0,
    }

    r_meta = await client.get("/v1/metadata")
    assert r_meta.status_code == 200
    meta = r_meta.json()
    required = {
        "team_name",
        "team_members",
        "model",
        "approach",
        "contact_email",
        "version",
        "submitted_at",
    }
    assert required.issubset(meta.keys())
    assert isinstance(meta["team_name"], str) and meta["team_name"].strip()
    assert isinstance(meta["team_members"], list) and len(meta["team_members"]) >= 1
    assert "@" in meta["contact_email"]
    assert meta["submitted_at"].endswith("Z")


@pytest.mark.asyncio
async def test_context_validation_400_instead_of_422(client):
    """Invalid scope, bad version, or malformed payload on /v1/context MUST return HTTP 400, NOT 422."""
    # Invalid scope
    r1 = await client.post(
        "/v1/context",
        json={"scope": "unknown_scope", "context_id": "x1", "version": 1, "payload": {}},
    )
    assert r1.status_code == 400
    body1 = r1.json()
    assert body1["accepted"] is False
    assert body1["reason"] in {"invalid_scope", "malformed_payload"}

    # Version < 1
    r2 = await client.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 0, "payload": {}},
    )
    assert r2.status_code == 400
    assert r2.json()["accepted"] is False

    # Missing required fields
    r3 = await client.post("/v1/context", json={"scope": "merchant"})
    assert r3.status_code == 400
    assert r3.json()["accepted"] is False

    # Non-dict payload
    r4 = await client.post(
        "/v1/context",
        json={"scope": "merchant", "context_id": "m1", "version": 1, "payload": ["bad"]},
    )
    assert r4.status_code == 400
    assert r4.json()["accepted"] is False


@pytest.mark.asyncio
async def test_context_409_duplicate_and_stale_without_mutation(client, expanded_dataset):
    """Same or lower version returns HTTP 409 stale_version and MUST NOT overwrite stored payload."""
    cat_v1 = expanded_dataset["categories"]["dentists"]
    r1 = await client.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cat_v1},
    )
    assert r1.status_code == 200
    assert r1.json()["accepted"] is True
    assert "ack_id" in r1.json() and "stored_at" in r1.json()

    # Re-push same version 1 -> 409 Conflict
    mutated = dict(cat_v1, display_name="CORRUPTED_V1")
    r_dup = await client.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 1, "payload": mutated},
    )
    assert r_dup.status_code == 409
    d = r_dup.json()
    assert d["accepted"] is False
    assert d["reason"] == "stale_version"
    assert d["current_version"] == 1

    # Bump to version 2 -> 200 OK
    cat_v2 = dict(cat_v1, display_name="Dentists V2")
    r_v2 = await client.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 2, "payload": cat_v2},
    )
    assert r_v2.status_code == 200

    # Push stale version 1 again -> 409 with current_version == 2
    r_stale = await client.post(
        "/v1/context",
        json={"scope": "category", "context_id": "dentists", "version": 1, "payload": mutated},
    )
    assert r_stale.status_code == 409
    assert r_stale.json()["current_version"] == 2

    # Healthz count must STILL be 1 (version bump replaces in place!)
    hz = (await client.get("/v1/healthz")).json()
    assert hz["contexts_loaded"]["category"] == 1


@pytest.mark.asyncio
async def test_context_413_over_500kb_payload(client):
    """POST /v1/context rejects payloads exceeding 500 KB (512,000 bytes) with HTTP 413."""
    big = json.dumps({
        "scope": "merchant",
        "context_id": "m_huge",
        "version": 1,
        "payload": {"padding": "x" * 520_000},
    }).encode("utf-8")
    assert len(big) > 512_000

    r = await client.post(
        "/v1/context",
        content=big,
        headers={"Content-Type": "application/json"},
    )
    assert r.status_code == 413
    body = r.json()
    assert body["accepted"] is False
    assert body["reason"] == "payload_too_large"

    # Must not have incremented merchant count
    hz = (await client.get("/v1/healthz")).json()
    assert hz["contexts_loaded"]["merchant"] == 0


@pytest.mark.asyncio
async def test_exact_255_context_warmup_and_teardown(client, expanded_dataset):
    """Phase 1 Warmup: push 5 categories + 50 merchants + 200 customers -> exact healthz match -> teardown wipes."""
    for slug, cat in expanded_dataset["categories"].items():
        # Deliberately omit delivered_at on categories to verify optionality
        r = await client.post(
            "/v1/context",
            json={"scope": "category", "context_id": slug, "version": 1, "payload": cat},
        )
        assert r.status_code == 200

    for mid, m in expanded_dataset["merchants"].items():
        r = await client.post(
            "/v1/context",
            json={
                "scope": "merchant",
                "context_id": mid,
                "version": 1,
                "payload": m,
                "delivered_at": "2026-04-26T09:46:00Z",
            },
        )
        assert r.status_code == 200

    for cid, c in expanded_dataset["customers"].items():
        r = await client.post(
            "/v1/context",
            json={"scope": "customer", "context_id": cid, "version": 1, "payload": c},
        )
        assert r.status_code == 200

    hz = (await client.get("/v1/healthz")).json()
    assert hz["contexts_loaded"] == {
        "category": 5,
        "merchant": 50,
        "customer": 200,
        "trigger": 0,
    }

    # Verify /v1/teardown wipes all contexts atomically
    r_td = await client.post("/v1/teardown")
    assert r_td.status_code == 200
    td = r_td.json()
    assert td["status"] == "ok" and td["wiped"] is True

    hz_after = (await client.get("/v1/healthz")).json()
    assert hz_after["contexts_loaded"] == {
        "category": 0,
        "merchant": 0,
        "customer": 0,
        "trigger": 0,
    }


@pytest.mark.asyncio
async def test_reply_optional_fields_and_wire_variants(client, expanded_dataset):
    """POST /v1/reply accepts omitted merchant_id/customer_id/received_at/turn_number and omits null wire fields."""
    # Load one category + merchant + trigger and run tick to create a real conversation
    cat = expanded_dataset["categories"]["dentists"]
    m = expanded_dataset["merchants"]["m_001_drmeera_dentist_delhi"]
    t = expanded_dataset["triggers"]["trg_001_research_digest_dentists"]
    await client.post("/v1/context", json={"scope": "category", "context_id": "dentists", "version": 1, "payload": cat})
    await client.post("/v1/context", json={"scope": "merchant", "context_id": m["merchant_id"], "version": 1, "payload": m})
    await client.post("/v1/context", json={"scope": "trigger", "context_id": t["id"], "version": 1, "payload": t})

    tick_resp = (await client.post("/v1/tick", json={"now": SIM_NOW, "available_triggers": [t["id"]]})).json()
    assert len(tick_resp["actions"]) == 1
    conv_id = tick_resp["actions"][0]["conversation_id"]

    # Send reply OMITTING merchant_id, customer_id, received_at, turn_number (like Ex 2.5-2.7)
    r_send = await client.post(
        "/v1/reply",
        json={
            "conversation_id": conv_id,
            "from_role": "merchant",
            "message": "Yes please send the abstract.",
        },
    )
    assert r_send.status_code == 200
    d_send = r_send.json()
    assert d_send["action"] == "send"
    assert d_send.get("body") and d_send.get("cta") and d_send.get("rationale")
    assert "wait_seconds" not in d_send  # exclude_none serialization

    # Cold reply with deferral -> wait variant omits body & cta
    r_wait = await client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_cold_deferral",
            "from_role": "merchant",
            "message": "Busy with a patient right now, ping me after 30 mins",
        },
    )
    assert r_wait.status_code == 200
    d_wait = r_wait.json()
    assert d_wait["action"] == "wait"
    assert isinstance(d_wait["wait_seconds"], int) and d_wait["wait_seconds"] > 0
    assert d_wait.get("rationale")
    assert "body" not in d_wait and "cta" not in d_wait

    # Cold reply with STOP -> end variant omits body, cta, wait_seconds
    r_end = await client.post(
        "/v1/reply",
        json={
            "conversation_id": "conv_cold_stop",
            "from_role": "merchant",
            "message": "STOP messaging me",
        },
    )
    assert r_end.status_code == 200
    d_end = r_end.json()
    assert d_end["action"] == "end"
    assert d_end.get("rationale")
    assert "body" not in d_end and "cta" not in d_end and "wait_seconds" not in d_end
