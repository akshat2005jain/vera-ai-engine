"""Shared pytest fixtures for Vera AI Engine verification suite."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

CHALLENGE_DIR = Path(
    os.environ.get("VERA_CHALLENGE_DIR", "/Users/akshat/Downloads/magicpin-ai-challenge")
)
EXPANDED_DIR = PROJECT_ROOT / "scratch" / "expanded"
SIM_NOW = "2026-04-26T10:35:00Z"


def _ensure_expanded() -> Path:
    tp = EXPANDED_DIR / "test_pairs.json"
    if tp.exists() and len(list((EXPANDED_DIR / "customers").glob("*.json"))) >= 200:
        return EXPANDED_DIR
    gen = CHALLENGE_DIR / "dataset" / "generate_dataset.py"
    if not gen.exists():
        raise FileNotFoundError(f"Challenge generator not found at {gen}")
    EXPANDED_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(gen),
            "--seed-dir",
            str(CHALLENGE_DIR / "dataset"),
            "--out",
            str(EXPANDED_DIR),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    return EXPANDED_DIR


def _load_folder(folder: Path, key_field: str | None = None) -> dict[str, dict[str, Any]]:
    data: dict[str, dict[str, Any]] = {}
    for p in sorted(folder.glob("*.json")):
        obj = json.loads(p.read_text(encoding="utf-8"))
        k = obj.get(key_field, p.stem) if key_field else p.stem
        data[k] = obj
    return data


@pytest.fixture(scope="session")
def expanded_dataset() -> dict[str, Any]:
    """Load the full 255+100 expanded dataset & 30 canonical test pairs (read-only on challenge pack)."""
    exp = _ensure_expanded()
    return {
        "categories": _load_folder(exp / "categories", "slug"),
        "merchants": _load_folder(exp / "merchants", "merchant_id"),
        "customers": _load_folder(exp / "customers", "customer_id"),
        "triggers": _load_folder(exp / "triggers", "id"),
        "test_pairs": json.loads((exp / "test_pairs.json").read_text(encoding="utf-8"))["pairs"],
    }


@pytest.fixture
def app():
    """Fresh FastAPI app instance with isolated in-memory StateStore (offline deterministic mode)."""
    from vera.app import create_app
    from vera.config import Settings

    # Force offline deterministic mode for fast, reproducible unit/integration tests
    settings = Settings(llm_provider="", llm_api_key="", llm_model="", ollama_url="")
    return create_app(settings=settings)


@pytest_asyncio.fixture
async def client(app):
    """Async httpx client bound directly to ASGI app."""
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=20.0) as ac:
        yield ac


async def load_seed_contexts(client: httpx.AsyncClient, ds: dict[str, Any], seed_only: bool = True) -> None:
    """Push categories, merchants, and customers into the server."""
    for slug, cat in ds["categories"].items():
        r = await client.post(
            "/v1/context",
            json={"scope": "category", "context_id": slug, "version": 1, "payload": cat, "delivered_at": "2026-04-26T09:45:00Z"},
        )
        assert r.status_code == 200, r.text

    for mid, m in ds["merchants"].items():
        if seed_only and int(mid.split("_")[1]) > 10:
            continue
        r = await client.post(
            "/v1/context",
            json={"scope": "merchant", "context_id": mid, "version": 1, "payload": m, "delivered_at": "2026-04-26T09:46:00Z"},
        )
        assert r.status_code == 200, r.text

    for cid, c in ds["customers"].items():
        if seed_only and int(cid.split("_")[1]) > 15:
            continue
        r = await client.post(
            "/v1/context",
            json={"scope": "customer", "context_id": cid, "version": 1, "payload": c, "delivered_at": "2026-04-26T09:47:00Z"},
        )
        assert r.status_code == 200, r.text


@pytest.fixture
def synthetic_pet_care() -> tuple[dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Brand-new unseen vertical (pet_care) + unseen trigger (weather_heatwave)."""
    category = {
        "slug": "pet_care",
        "display_name": "Veterinary & Pet Care",
        "voice": {
            "tone": "empathetic_clinical",
            "register": "trusted_vet_peer",
            "code_mix": "english_primary_some_hindi",
            "vocab_allowed": ["hydration", "paw-pad care", "tick prevention", "wellness exam", "dehydration"],
            "vocab_taboo": ["miracle cure", "guaranteed heal", "cheap meds (without data)"],
            "salutation_examples": ["Hi {first_name}", "{clinic_name} team"],
            "tone_examples": [
                "Hi Nikhil, Baner temps hit 43°C this week — short hydration reminders help pet parents prevent heatstroke early."
            ],
        },
        "offer_catalog": [
            {"id": "pet_001", "title": "Summer Hydration & Paw Check @ ₹399", "value": "399", "audience": "all", "type": "service_at_price"}
        ],
        "peer_stats": {
            "scope": "metro_pet_clinics",
            "avg_rating": 4.6,
            "avg_review_count": 90,
            "avg_views_30d": 1500,
            "avg_calls_30d": 28,
            "avg_ctr": 0.036,
            "rebooking_rate_pct": 0.54,
        },
        "digest": [
            {
                "id": "d_2026W17_pet_heatwave",
                "kind": "alert",
                "title": "IMD Pune Heatwave Advisory — Canine Heatstroke & Paw-Pad Burn Alert",
                "source": "IVRI Small Animal Bulletin Apr 2026",
                "summary": "Ambient temps above 42°C raise asphalt surface heat past 60°C; early hydration + evening-walk advisories cut ER heatstroke visits by 31%.",
                "actionable": "Send a 60-second evening-walk and hydration checklist to registered pet parents.",
            }
        ],
        "seasonal_beats": [
            {"month_range": "Apr-Jun", "note": "Peak heatwave & tick season; wellness checkups and cooling grooming spike +35%."}
        ],
        "trend_signals": [
            {"query": "dog grooming heatwave near me", "delta_yoy": 0.48, "segment_age": "25-45", "skew": "balanced"}
        ],
        "regulatory_authorities": ["VCI"],
        "professional_journals": ["IVRI Small Animal Bulletin"],
    }
    merchant = {
        "merchant_id": "m_901_paws_petcare_pune",
        "category_slug": "pet_care",
        "identity": {
            "name": "Paws & Whiskers Vet Clinic",
            "city": "Pune",
            "locality": "Baner",
            "place_id": "ChIJ_BANER_PETCARE_901",
            "verified": True,
            "languages": ["en", "hi", "mr"],
            "owner_first_name": "Nikhil",
            "established_year": 2021,
        },
        "subscription": {"status": "active", "plan": "Pro", "days_remaining": 120},
        "performance": {
            "window_days": 30,
            "views": 1820,
            "calls": 34,
            "directions": 72,
            "ctr": 0.041,
            "leads": 21,
            "delta_7d": {"views_pct": 0.12, "calls_pct": 0.14},
        },
        "offers": [
            {"id": "o_paws_001", "title": "Summer Hydration & Paw Check @ ₹399", "status": "active", "started": "2026-04-01"}
        ],
        "conversation_history": [],
        "customer_aggregate": {"total_unique_ytd": 340, "rebooking_rate_pct": 0.61},
        "signals": ["above_peer_calls"],
        "review_themes": [
            {"theme": "gentle_handling", "sentiment": "pos", "occurrences_30d": 9, "common_quote": "Nikhil's team handles anxious dogs calmly"}
        ],
    }
    trigger = {
        "id": "trg_901_weather_heatwave_pune",
        "scope": "merchant",
        "kind": "weather_heatwave",
        "source": "external",
        "merchant_id": "m_901_paws_petcare_pune",
        "customer_id": None,
        "payload": {
            "alert_id": "d_2026W17_pet_heatwave",
            "city": "Pune",
            "peak_temp_c": 43,
            "advisory_days": 4,
            "risk": "paw_pad_burns_and_dehydration",
        },
        "urgency": 4,
        "suppression_key": "weather:heatwave:pune:2026-W17",
        "expires_at": "2026-05-02T00:00:00Z",
    }
    return category, merchant, trigger
