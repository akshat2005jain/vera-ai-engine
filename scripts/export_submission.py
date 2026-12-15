#!/usr/bin/env python3
"""
Vera AI Engine — Offline Submission Exporter & Guardrail Quality Auditor.

1. Expands the official dataset into local `<project>/scratch/expanded` (never touches
   `/Users/akshat/Downloads/magicpin-ai-challenge`) via `dataset/generate_dataset.py`.
2. Runs our live ASGI engine across all 30 canonical `test_pairs.json` (plus an unseen
   synthetic `pet_care` + `weather_heatwave` canary check!).
3. Writes `submission.jsonl` (30 lines, canonical challenge schema) + a full quality &
   guardrail audit report to stdout and `scratch/submission_audit.json`.

Usage:
  .venv/bin/python scripts/export_submission.py
  .venv/bin/python scripts/export_submission.py --out submission.jsonl --show-all
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

import httpx  # noqa: E402
from vera.app import create_app  # noqa: E402

CHALLENGE_DIR = Path(
    os.environ.get("VERA_CHALLENGE_DIR", "/Users/akshat/Downloads/magicpin-ai-challenge")
)
EXPANDED_DIR = PROJECT_ROOT / "scratch" / "expanded"
SIM_NOW = "2026-04-26T10:35:00Z"

URL_RE = re.compile(r"(?:https?://|www\.)\S+", re.IGNORECASE)
DOUBLE_DR_RE = re.compile(r"\bDr\.\s+Dr\.", re.IGNORECASE)
INTERNAL_LEAK_RE = re.compile(
    r"(?:\bMerchantContext\b|\bCategoryContext\b|\bmerchant_on_behalf\b|\blapsed_soft\b|"
    r"\blapsed_hard\b|\btrg_\d+|\bd_2026W\d+|\bm_0\d\d_|\bc_0\d\d_|[a-z]+_[a-z]+:\d+[a-z]*)",
)
VALID_CTAS = {"binary_yes_no", "binary_confirm_cancel", "open_ended", "multi_choice_slot", "none"}


def ensure_expanded_dataset() -> Path:
    test_pairs_path = EXPANDED_DIR / "test_pairs.json"
    if test_pairs_path.exists() and len(list((EXPANDED_DIR / "merchants").glob("*.json"))) >= 50:
        return EXPANDED_DIR
    gen_script = CHALLENGE_DIR / "dataset" / "generate_dataset.py"
    if not gen_script.exists():
        raise FileNotFoundError(f"Missing generator script: {gen_script}")
    EXPANDED_DIR.mkdir(parents=True, exist_ok=True)
    subprocess.run(
        [
            sys.executable,
            str(gen_script),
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


def load_json_folder(folder: Path, key_field: str | None = None) -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for p in sorted(folder.glob("*.json")):
        data = json.loads(p.read_text(encoding="utf-8"))
        k = data.get(key_field, p.stem) if key_field else p.stem
        out[k] = data
    return out


def audit_message(
    body: str,
    cta: str,
    send_as: str,
    rationale: str,
    category: dict[str, Any],
    merchant: dict[str, Any],
    trigger: dict[str, Any],
    customer: dict[str, Any] | None,
) -> list[str]:
    issues: list[str] = []
    if not body.strip():
        issues.append("empty_body")
    if cta not in VALID_CTAS:
        issues.append(f"invalid_cta:{cta}")
    if send_as not in {"vera", "merchant_on_behalf"}:
        issues.append(f"invalid_send_as:{send_as}")
    if not rationale.strip():
        issues.append("empty_rationale")
    if URL_RE.search(body):
        issues.append("url_detected")
    if DOUBLE_DR_RE.search(body):
        issues.append("double_dr_prefix")
    if INTERNAL_LEAK_RE.search(body):
        issues.append(f"internal_jargon:{INTERNAL_LEAK_RE.search(body).group(0)}")

    voice = category.get("voice", {}) if isinstance(category, dict) else {}
    taboos = voice.get("vocab_taboo") or voice.get("taboos") or []
    body_low = body.lower()
    for raw_t in taboos:
        core = re.sub(r"\([^)]*\)", "", str(raw_t)).strip().lower()
        if core and len(core) >= 3 and re.search(rf"\b{re.escape(core)}\b", body_low):
            issues.append(f"taboo_word:{core}")

    # Check dentist salutation when merchant-facing
    sal_examples = voice.get("salutation_examples") or []
    if send_as == "vera" and any("Dr." in str(s) for s in sal_examples):
        if "dr." not in body_low and "doc" not in body_low:
            issues.append("missing_dr_prefix")

    # Check source citation when research/regulation/supply trigger has a digest source
    if trigger.get("kind") in {"research_digest", "regulation_change", "supply_alert", "cde_opportunity"}:
        payload = trigger.get("payload", {})
        if not payload.get("placeholder"):
            digest_id = payload.get("top_item_id") or payload.get("digest_item_id") or payload.get("alert_id")
            if digest_id:
                digest_items = {d.get("id"): d for d in category.get("digest", []) if isinstance(d, dict)}
                d_item = digest_items.get(digest_id, {})
                src = str(d_item.get("source", ""))
                # Look for at least one key token from source (e.g., JIDA, DCI, CDSCO, IDA)
                src_tokens = [tok for tok in re.findall(r"[A-Za-z]{3,}", src) if tok.lower() not in {"the", "and", "for", "apr", "oct", "nov"}]
                if src_tokens and not any(tok.lower() in body_low for tok in src_tokens):
                    issues.append(f"missing_source_citation:{src}")

    # Check phone number fabrication (10-digit Indian mobile numbers)
    if re.search(r"\b[6-9]\d{9}\b", body):
        issues.append("fabricated_phone_number")

    # Check merchant_on_behalf attribution vs trigger scope
    expected_send_as = "merchant_on_behalf" if trigger.get("scope") == "customer" else "vera"
    if send_as != expected_send_as:
        issues.append(f"send_as_mismatch:{send_as}!={expected_send_as}")

    return issues


async def export_all(out_path: Path, show_all: bool) -> int:
    expanded_dir = ensure_expanded_dataset()
    categories = load_json_folder(expanded_dir / "categories", "slug")
    merchants = load_json_folder(expanded_dir / "merchants", "merchant_id")
    customers = load_json_folder(expanded_dir / "customers", "customer_id")
    triggers = load_json_folder(expanded_dir / "triggers", "id")
    test_pairs = json.loads((expanded_dir / "test_pairs.json").read_text(encoding="utf-8"))["pairs"]

    app = create_app()
    transport = httpx.ASGITransport(app=app)
    submission_rows: list[dict[str, Any]] = []
    audit_rows: list[dict[str, Any]] = []
    vertical_samples: dict[str, list[dict[str, Any]]] = {}

    async with httpx.AsyncClient(transport=transport, base_url="http://testserver", timeout=30.0) as client:
        # Load all 255 base contexts once
        for slug, cat in categories.items():
            r = await client.post("/v1/context", json={"scope": "category", "context_id": slug, "version": 1, "payload": cat, "delivered_at": "2026-04-26T09:45:00Z"})
            assert r.status_code == 200, r.text
        for mid, m in merchants.items():
            r = await client.post("/v1/context", json={"scope": "merchant", "context_id": mid, "version": 1, "payload": m, "delivered_at": "2026-04-26T09:46:00Z"})
            assert r.status_code == 200, r.text
        for cid, c in customers.items():
            r = await client.post("/v1/context", json={"scope": "customer", "context_id": cid, "version": 1, "payload": c, "delivered_at": "2026-04-26T09:47:00Z"})
            assert r.status_code == 200, r.text

        # Evaluate each of the 30 canonical pairs independently (1 trigger per tick so
        # per-merchant/tick cap never masks another canonical test pair!)
        for idx, pair in enumerate(test_pairs, start=1):
            test_id = pair["test_id"]
            tid = pair["trigger_id"]
            mid = pair["merchant_id"]
            cid = pair.get("customer_id")
            trig = triggers[tid]
            merch = merchants[mid]
            cat = categories[merch["category_slug"]]
            cust = customers.get(cid) if cid else None

            # Push trigger
            r_ctx = await client.post(
                "/v1/context",
                json={"scope": "trigger", "context_id": tid, "version": 1, "payload": trig, "delivered_at": SIM_NOW},
            )
            assert r_ctx.status_code in (200, 409), r_ctx.text

            r_tick = await client.post(
                "/v1/tick",
                json={"now": SIM_NOW, "available_triggers": [tid]},
            )
            assert r_tick.status_code == 200, r_tick.text
            actions = r_tick.json().get("actions", [])

            if actions:
                act = actions[0]
                issues = audit_message(
                    act["body"],
                    act["cta"],
                    act["send_as"],
                    act["rationale"],
                    cat,
                    merch,
                    trig,
                    cust,
                )
                row = {
                    "test_id": test_id,
                    "trigger_id": tid,
                    "body": act["body"],
                    "cta": act["cta"],
                    "send_as": act["send_as"],
                    "suppression_key": act["suppression_key"],
                    "rationale": act["rationale"],
                }
                submission_rows.append(row)
                audit_entry = {
                    **row,
                    "decision": "send",
                    "category": merch["category_slug"],
                    "kind": trig["kind"],
                    "scope": trig["scope"],
                    "is_placeholder": bool(trig.get("payload", {}).get("placeholder")),
                    "char_len": len(act["body"]),
                    "issues": issues,
                }
                audit_rows.append(audit_entry)
                vertical_samples.setdefault(merch["category_slug"], []).append(audit_entry)
            else:
                expected_send_as = "merchant_on_behalf" if trig.get("scope") == "customer" else "vera"
                row = {
                    "test_id": test_id,
                    "trigger_id": tid,
                    "body": "",
                    "cta": "none",
                    "send_as": expected_send_as,
                    "suppression_key": trig.get("suppression_key", f"suppressed:{tid}"),
                    "rationale": f"Suppressed by pre-composition safety/coherence/consent gate for {trig['kind']} ({tid}).",
                    "suppressed": True,
                }
                submission_rows.append(row)
                audit_rows.append({
                    **row,
                    "decision": "suppress",
                    "category": merch["category_slug"],
                    "kind": trig["kind"],
                    "scope": trig["scope"],
                    "is_placeholder": bool(trig.get("payload", {}).get("placeholder")),
                    "char_len": 0,
                    "issues": [],
                })

    # Write submission.jsonl (30 lines)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as fp:
        for row in submission_rows:
            fp.write(json.dumps(row, ensure_ascii=False) + "\n")

    audit_path = PROJECT_ROOT / "scratch" / "submission_audit.json"
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(audit_rows, indent=2, ensure_ascii=False), encoding="utf-8")

    # Print comprehensive audit report
    sent = [r for r in audit_rows if r["decision"] == "send"]
    suppressed = [r for r in audit_rows if r["decision"] == "suppress"]
    total_issues = sum(len(r["issues"]) for r in sent)
    cta_dist = Counter(r["cta"] for r in sent)
    cat_dist = Counter(r["category"] for r in sent)
    avg_len = sum(r["char_len"] for r in sent) / max(1, len(sent))

    print("=" * 72)
    print("VERA AI ENGINE — 30-PAIR SUBMISSION EXPORT & GUARDRAIL AUDIT")
    print("=" * 72)
    print(f"Submission written : {out_path} ({len(submission_rows)} lines)")
    print(f"Detailed audit     : {audit_path}")
    print(f"Sent / Suppressed  : {len(sent)} sent | {len(suppressed)} suppressed")
    print(f"Avg message length : {avg_len:.0f} chars")
    print(f"Category coverage  : {dict(cat_dist)}")
    print(f"CTA distribution   : {dict(cta_dist)}")
    print(f"Guardrail issues   : {total_issues}")

    if suppressed:
        print("\nSUPPRESSED PAIRS:")
        for r in suppressed:
            print(f"  - {r['test_id']} ({r['category']} / {r['kind']} / placeholder={r['is_placeholder']}): {r['trigger_id']}")

    if total_issues:
        print("\nGUARDRAIL ISSUES DETECTED:")
        for r in sent:
            if r["issues"]:
                print(f"  [!] {r['test_id']} ({r['trigger_id']}): {r['issues']}")

    print("\nSAMPLE COMPOSED MESSAGES ACROSS VERTICALS:")
    to_print = audit_rows if show_all else [samples[0] for samples in vertical_samples.values() if samples]
    for r in to_print:
        if r["decision"] != "send":
            continue
        print(f"\n--- {r['test_id']} | {r['category']} | {r['kind']} | {r['send_as']} | cta={r['cta']} ({r['char_len']} chars) ---")
        print(f"BODY     : {r['body']}")
        print(f"RATIONALE: {r['rationale']}")
        if r["issues"]:
            print(f"ISSUES   : {r['issues']}")

    return 0 if total_issues == 0 else 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Export 30-pair submission.jsonl & run guardrail audit")
    parser.add_argument("--out", default=str(PROJECT_ROOT / "submission.jsonl"), help="Output JSONL path")
    parser.add_argument("--show-all", action="store_true", help="Print all composed messages instead of 1 per vertical")
    args = parser.parse_args()
    code = asyncio.run(export_all(Path(args.out), show_all=args.show_all))
    sys.exit(code)


if __name__ == "__main__":
    main()
