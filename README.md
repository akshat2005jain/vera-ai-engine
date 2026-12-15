# Vera AI Engine — magicpin Vera AI Challenge Submission

Production-ready, zero-overfitting proactive engagement & multi-turn WhatsApp conversation engine built for the **magicpin Vera AI Challenge**.

Designed to excel across all 5 evaluation phases — **Phase 1 Warmup**, **Phase 2 Proactive & Multi-Turn Test Window**, **Phase 3 Adaptive Context Injection**, **Phase 4 Top-10 Replay Test**, and **Phase 5 Zero-Penalty Operational Reliability**.

---

## Architecture Overview

```text
                         POST /v1/context (500 KB cap, atomic v(N) > v(N-1), diff tracking)
                                                │
                                                ▼
                                     ┌─────────────────────┐
GET /v1/healthz (<5ms lock-free) ◄───┤     StateStore      ├───► POST /v1/teardown (atomic wipe)
GET /v1/metadata                     │  (scope, id) -> rec │
                                     │  + version _diff    │
                                     │  + scoped dedup     │
                                     │  + dual auto-reply  │
                                     └────┬───────────┬────┘
                                          │           │
                     POST /v1/tick        │           │        POST /v1/reply
              (simulated clock, <=20)     ▼           ▼      (cold-hydration safe)
                            ┌──────────────────┐  ┌─────────────────────────┐
                            │  Decision Engine │  │  9-Intent Reply Engine  │
                            │  6 Pre-LLM Gates │  │  Safety-First Priority  │
                            └────────┬─────────┘  └───────────┬─────────────┘
                                     ▼                        │
                            ┌──────────────────┐              │
                            │ Context Enricher │              │
                            │ 1+1+1 FactSheet  │              │
                            │ Dynamic Vertical │              │
                            └────────┬─────────┘              │
                                     ▼                        ▼
                            ┌───────────────────────────────────────────────┐
                            │   Hybrid Composer (Async LLM + High-Craft     │
                            │   Deterministic Synthesizer, temp=0)          │
                            └──────────────────────┬────────────────────────┘
                                                   ▼
                            ┌───────────────────────────────────────────────┐
                            │   <5ms Deterministic Provenance Guardrails    │
                            │   (0 URLs, 0 taboos, 0 jargon, 0 fabrication, │
                            │    0 verbatim repeats, action-mode firewall)  │
                            └───────────────────────────────────────────────┘
```

### Core Engineering Pillars

1. **4-Context Grounding & "1 + 1 + 1" Focus (`src/vera/enricher.py`)**
   - Unifies `CategoryContext`, `MerchantContext`, `TriggerContext`, and optional `CustomerContext` into a verified `FactSheet` before composition.
   - Pre-computes all peer-benchmark comparisons (`merchant.performance` / `customer_aggregate` vs `category.peer_stats`), milestone deltas, digest cross-references (`top_item_id`, `digest_item_id`, `alert_id`, inline `top_item`), seasonal beats, and proxy-recipient roles (`parent:`, `whatsapp_via_son`, `senior_citizen`) in Python so neither the LLM nor fallback does mental math.
   - Detects strategic judgment conditions automatically: `CONTRARIAN_REFRAME` (weekend IPL dine-in drop -> delivery-only push), `ANXIETY_REFRAME` (expected seasonal gym lull -> save ad spend, focus retention), `DIFFERENTIATE_DONT_DISCOUNT` (cheaper competitor -> defend on trust/reviews, not price wars), `VALUE_FIRST_NOT_BILLING` (expired/dormant merchant -> lead with value, never a cold invoice), and `UNVERIFIED_ROOT_CAUSE`.

2. **Zero-Overfitting Generalization**
   - **Zero hardcoded category slugs** (`if slug == "dentists"` does not exist anywhere in the codebase).
   - Voice tone, register, salutation patterns (auto-detecting `"Dr. "` while preventing `"Dr. Dr."` duplication), allowed/taboo vocabulary (`vocab_taboo` + `taboos`), offer economics, peer-stat mappings (`avg_*`, `*_30d`, and vertical-specific keys), and compliance authorities are extracted dynamically from the received JSON.
   - Any unseen vertical (e.g., `pet_care`, `car_service`, `optical`) and any unseen trigger kind (e.g., `weather_heatwave`, `inventory_shortage`) routes cleanly through 6 universal craft archetypes.

3. **Phase 3 Adaptive Version-Diff Intelligence (`src/vera/store.py`)**
   - Every `POST /v1/context` version bump (`version > current_version`) atomically updates state and records a structured `_diff` (`new_digest_ids`, `perf_changes`, `new_signals`, `new_offers`, `new_review_themes`, `is_new_midtest_customer`).
   - Newly pushed digest items receive a `+100` priority boost during digest resolution, and `PHASE3_FRESH_DELTA` surfaces mid-test performance shifts and surprise customer arrivals directly into message composition and rationale.
   - Re-pushed or stale versions (`version <= current_version`) return **HTTP 409** `{"accepted": false, "reason": "stale_version", "current_version": ...}` without mutating state.

4. **Strict Pre-Composition Decision Gates (`src/vera/decision.py`)**
   - **Simulated clock exclusively**: compares `expires_at` and `wait_until` against `tick.now` / `received_at` — never wall-clock time.
   - **Scoped deduplication**: deduplicates on `(merchant_id, customer_id, suppression_key)` + `(trigger_id, version)` so category-wide keys like `research:dentists:2026-W17` never suppress other merchants in the same vertical.
   - **Consent & reachability firewall**: enforces `phone_redacted`, `channel != "none_recorded"`, `reminder_opt_in == true`, non-empty `consent.scope`, and vertical/scope coherence (suppressing cross-vertical placeholder traps and premature 188-day horizon traps).
   - **Cadence caps**: max 1 proactive merchant-facing message per `merchant_id` per tick, max 1 per `(merchant_id, customer_id)`, hard cap 20 actions/tick.

5. **Phase 4 Multi-Turn Replay Safety (`src/vera/reply_engine.py`)**
   - **Cold hydration**: handles unseen `conversation_id`s and omitted `merchant_id`/`customer_id`/`received_at` without 404s.
   - **Dual-scope auto-reply detection**: tracks repeated/canned auto-replies across BOTH `conversation_id` and `(merchant_id, normalized_msg_hash)` (handling both single-thread Replay Scenario 1 and `judge_simulator.py`'s rotating `conv_auto_1..4`): Hit 1 -> `wait` (4h), Hit 2 -> `wait` (24h), Hit 3+ -> `end`.
   - **Intent transition firewall**: explicit commitment (`"Ok lets do it"`, `"Whats next?"`, `"Mujhe judrna hai"`) switches instantly into **Action Mode**, delivering a concrete draft/next step with action language (`draft`/`sending`/`here`/`confirm`/`proceed`/`next`) and zero qualifying phrases (`would you`/`do you`/`can you tell`/`what if`/`how about`).
   - **Hostile & off-topic safety**: explicit STOP/spam hostility triggers immediate `end` + 30-day opt-out suppression; operational anger without STOP gets calm 1-line de-escalation + factual fix; off-topic curveballs (e.g., GST filing) get a 1-sentence polite boundary + mission pivot (ending cleanly on a 2nd consecutive off-topic turn).
   - **Per-turn language mirroring**: adapts dynamically across English, Hindi, Hinglish, and regional code-mixes (`ta-en`, `te-en`, `kn-en`, `mr-en`).

6. **Post-Generation Provenance Guardrails (`src/vera/guardrails.py`)**
   - Sub-5ms deterministic verifier blocks: raw URLs (`-3` Meta hard fail), category `vocab_taboo` + hype claims, internal snake_case/ID jargon (`-1` leak), `"Dr. Dr."` salutation bugs, ungrounded numbers/₹ prices/phone numbers (`-2` fabrication), verbatim/high-overlap repetitions (`-2`), case-study plagiarism, and empty/malformed responses.
   - Supports 1 targeted LLM repair pass when budget permits, with seamless fallback to the deterministic high-craft synthesizer.

7. **Latency & Operational Engineering (`src/vera/app.py`, `src/vera/llm.py`)**
   - `GET /v1/healthz` is completely lock-free (<5 ms p99) — never blocked by LLM calls, preventing 3-strike healthz disqualification.
   - `POST /v1/tick` fans out compositions concurrently via `asyncio.gather` with bounded concurrency (`asyncio.Semaphore`) and a hard deadline (`11.0s`, comfortably below both `judge_simulator.py`'s `15s` and live harness `30s` timeouts).
   - Pluggable async `httpx` multi-provider LLM client (`gemini`, `anthropic`, `openai`, `deepseek`, `groq`, `openrouter`, `ollama`) at `temperature=0`, with full zero-key deterministic operation out of the box.

---

## HTTP API Contract

| Endpoint | Behavior |
|---|---|
| `GET /v1/healthz` | Lock-free liveness probe returning `status`, `uptime_seconds`, and exact `contexts_loaded: {category, merchant, customer, trigger}`. |
| `GET /v1/metadata` | Returns `team_name`, `team_members`, `model`, `approach`, `contact_email`, `version`, `submitted_at`. |
| `POST /v1/context` | Atomic versioned upsert. `200` accepted; `409` on duplicate/stale version (no mutation); `400` on invalid scope/malformed payload; `413` on >500 KB payload. |
| `POST /v1/tick` | Simulated-clock decision & concurrent composition returning `{"actions": [...]}` (<=20 actions, all 11 required fields). |
| `POST /v1/reply` | Synchronous 9-intent conversation turn handler returning `send`, `wait`, or `end`. |
| `POST /v1/teardown` | Optional atomic state wipe returning `{"status": "ok", "wiped": true}`. |

---

## Local Setup & Testing

### 1. Start the Server

```bash
# Activate project virtualenv
source .venv/bin/activate

# Optional: configure an LLM provider key (works in deterministic mode without any key)
cp .env.example .env

# Run locally on http://127.0.0.1:8080
python scripts/run_server.py
```

### 2. Run the Full Pytest Verification Suite

```bash
.venv/bin/pytest -v
```

Test modules:
- `tests/test_contract.py` — All 6 endpoints, HTTP 400/409/413 semantics, 255-context warmup verification, optional field tolerance.
- `tests/test_decision_store.py` — Simulated clock expiry, scoped dedup across shared category keys, Phase 3 version-diff tracking, consent/reachability gates, T08/T29/T18 traps, tick caps.
- `tests/test_craft_guardrails.py` — All 10 case-study anchors, zero hallucinations/URLs/taboos/jargon/`"Dr. Dr."`, contrarian & reframe judgment, proxy recipients, plus unseen synthetic `pet_care` vertical & `weather_heatwave` trigger.
- `tests/test_replay_e2e.py` — All 30 canonical `test_pairs.json`, Phase 3 mid-test digest/perf/surprise-customer injections, Phase 4 Top-10 Replay suite, multilingual mirroring, and 10 req/s concurrent tick + lock-free healthz stress test.

### 3. Run the Live Simulator & Extended Phase 1–4 Harness

```bash
# Runs official judge_simulator.py scenarios + Extended Phase 1-4 Adaptive & Replay Harness + unseen vertical test
.venv/bin/python scripts/run_simulator.py --spawn-server
```

### 4. Export Offline Submission (`submission.jsonl`) & Guardrail Audit

```bash
# Expands dataset into local scratch dir, runs all 30 canonical pairs, writes submission.jsonl & prints quality audit
.venv/bin/python scripts/export_submission.py
```

---

## 60-Second Public Deployment

> **Important**: Always deploy **1 instance / 1 worker** (`--workers 1`) so in-memory `StateStore` remains consistent across `POST /v1/context`, `GET /v1/healthz`, `POST /v1/tick`, and `POST /v1/reply`.

### Option A — Instant HTTPS Tunnel via Cloudflare (Local Machine, <30s)

```bash
brew install cloudflared
python scripts/run_server.py &
cloudflared tunnel --url http://localhost:8080
# Copy the printed https://<random>.trycloudflare.com URL and verify:
curl https://<random>.trycloudflare.com/v1/healthz
```

### Option B — Fly.io (Recommended Production Host, Mumbai `bom` region)

```bash
brew install flyctl
fly auth login
fly launch --copy-config --no-deploy
# Optional LLM key:
fly secrets set VERA_LLM_PROVIDER=gemini VERA_LLM_API_KEY=<your-key>
fly deploy
curl https://vera-ai-engine.fly.dev/v1/healthz
```

### Option C — Render (`render.yaml` Blueprint)

Push this repository to GitHub -> **Render Dashboard -> New -> Blueprint** -> select the repo (`render.yaml` configures Docker build, single instance, `/v1/healthz` check, and env vars).

### Option D — Docker Local Smoke Test

```bash
docker build -t vera-ai-engine .
docker run -p 8080:8080 --env-file .env vera-ai-engine
curl http://localhost:8080/v1/healthz
```
