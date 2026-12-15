# magicpin Vera AI Challenge — Specification, Evaluation & Environment Analysis

> **Source corpus audited (read-only)**:
> - `/Users/akshat/Downloads/magicpin-ai-challenge/challenge-brief.md`
> - `/Users/akshat/Downloads/magicpin-ai-challenge/challenge-testing-brief.md`
> - `/Users/akshat/Downloads/magicpin-ai-challenge/examples/api-call-examples.md`
> - `/Users/akshat/Downloads/magicpin-ai-challenge/judge_simulator.py`
>
> **Purpose**: Single authoritative engineering contract for building the winning Vera AI HTTP engine, resolving every cross-document discrepancy, reverse-engineering `judge_simulator.py` and the live adaptive judge harness, cataloging every operational constraint and failure trap, and summarizing the local execution environment.

---

## 1. Exact HTTP Contract (5 Core Endpoints + Optional Teardown)

All endpoints serve **JSON over HTTP/HTTPS**, UTF-8 encoded, `Content-Type: application/json`, under `/v1/*`.
The live judge connects to `https://<host>/v1/*` (or `http://localhost:8080/v1/*` locally). No authentication header is sent by the judge (`judge_simulator.py` treats HTTP `401` as a fatal `"Unauthorized"` error — do **not** require auth on `/v1/*`).

---

### 1.1 `GET /v1/healthz` — Liveness & Context Count Probe

- **Method & Path**: `GET /v1/healthz`
- **Request Headers**: `Accept: application/json` (optional); no request body.
- **Response (`200 OK`)**:
  ```json
  {
    "status": "ok",
    "uptime_seconds": 124,
    "contexts_loaded": {
      "category": 5,
      "merchant": 50,
      "customer": 200,
      "trigger": 0
    }
  }
  ```
- **Schema Rules**:
  | Field | Type | Required | Constraints |
  |---|---|---|---|
  | `status` | `string` | Yes | Must be `"ok"`. |
  | `uptime_seconds` | `integer` | Yes | Non-negative integer (`int(time.monotonic() - START)`). |
  | `contexts_loaded` | `object` | Yes | Must **always** include all 4 exact keys: `"category"`, `"merchant"`, `"customer"`, `"trigger"`, each initialized to `0` at startup and counting distinct active `context_id`s per scope (version bumps update in place; they do **not** increment the count). |
- **Critical Edge Cases**:
  - Must execute strictly in-memory in **<50 ms** and **never** block on LLM calls or locks held during LLM generation.
  - Polled before warmup (expects all zeros), 60 s after warmup (expects exact match to pushed counts: `{category: 5, merchant: 50, customer: 200, trigger: 0}` — **mismatch = warmup failure & disqualification**), and every 60 s throughout the 60-minute test window.
  - **3 consecutive non-200 responses or timeouts = immediate disqualification for the test slot (-10 operational penalty & remaining ticks skipped).**

---

### 1.2 `GET /v1/metadata` — Bot Identity & Provenance

- **Method & Path**: `GET /v1/metadata`
- **Request Body**: None.
- **Response (`200 OK`)**:
  ```json
  {
    "team_name": "Team Name",
    "team_members": ["Member 1"],
    "model": "model-id-used",
    "approach": "Concise architectural summary",
    "contact_email": "contact@example.com",
    "version": "1.0.0",
    "submitted_at": "2026-04-26T08:00:00Z"
  }
  ```
- **Schema Rules**:
  | Field | Type | Required | Constraints |
  |---|---|---|---|
  | `team_name` | `string` | Yes | Non-empty identifier (used for judge output directory `results/<team_name>/` — keep filesystem-safe). |
  | `team_members` | `list[string]` | Yes | Non-empty list of member names. |
  | `model` | `string` | Yes | Active LLM model identifier (or hybrid/fallback description). |
  | `approach` | `string` | Yes | Concise technical description of composition & conversation architecture. |
  | `contact_email` | `string` | Yes | Valid email string. |
  | `version` | `string` | Yes | Semver string (e.g., `"1.0.0"`). |
  | `submitted_at` | `string` | Yes | ISO-8601 UTC timestamp (`...Z`). |

---

### 1.3 `POST /v1/context` — Incremental Context Push

- **Method & Path**: `POST /v1/context`
- **Request Body**:
  ```json
  {
    "scope": "category" | "merchant" | "customer" | "trigger",
    "context_id": "m_001_drmeera_dentist_delhi",
    "version": 1,
    "payload": { "...": "..." },
    "delivered_at": "2026-04-26T09:45:30Z"
  }
  ```
- **Request Schema**:
  | Field | Type | Required | Constraints / Edge Cases |
  |---|---|---|---|
  | `scope` | `enum` | Yes | Strictly one of `"category"`, `"merchant"`, `"customer"`, `"trigger"`. Any other value -> **HTTP 400** `{"accepted": false, "reason": "invalid_scope", "details": "..."}`. |
  | `context_id` | `string` | Yes | Non-empty string identifying the context object within its scope. |
  | `version` | `integer` | Yes | Positive integer (`>= 1`). Strictly monotonic per `(scope, context_id)`. |
  | `payload` | `object` | Yes | Full context JSON object (`dict[str, Any]`). Do **not** reject unknown/extra nested fields — adaptive injections may introduce new keys! |
  | `delivered_at` | `string \| null` | **Optional** (treat as optional!) | Present in `challenge-testing-brief.md` §2.1 & `judge_simulator.py`, **omitted** in `api-call-examples.md` Example 2.9. Default to current UTC ISO-8601 string if missing. |
- **Payload Size Cap**: **500 KB** (`512,000` bytes). Enforce explicitly; if exceeded, reject with HTTP `413` or `400` (`{"accepted": false, "reason": "payload_too_large", "details": "..."}`).
- **Response (`200 OK`) — Accepted**:
  ```json
  {
    "accepted": true,
    "ack_id": "ack_m_001_drmeera_dentist_delhi_v1",
    "stored_at": "2026-04-26T09:45:30.456Z"
  }
  ```
- **Response (`409 Conflict`) — Duplicate or Stale Version**:
  ```json
  {
    "accepted": false,
    "reason": "stale_version",
    "current_version": 1
  }
  ```
- **Response (`400 Bad Request`) — Malformed Request / Invalid Scope**:
  ```json
  {
    "accepted": false,
    "reason": "invalid_scope",
    "details": "scope must be one of: category, merchant, customer, trigger"
  }
  ```
- **CRITICAL CROSS-DOC RESOLUTION — Same Version (`version == current_version`)**:
  - `challenge-testing-brief.md` §2.1 prose says *"Idempotent by `(context_id, version)`. Re-posting the same version is a no-op"* and *"409 — version conflict (you already have a higher version)"*.
  - **HOWEVER**, BOTH `examples/api-call-examples.md` Example 1.5 (*"idempotency check — same version re-pushed"*) AND `challenge-testing-brief.md` §7 reference code (`if cur and cur["version"] >= body.version:`) treat `version <= current_version` as `stale_version`!
  - Example 1.5 explicitly specifies: **HTTP 409** with `{"accepted": false, "reason": "stale_version", "current_version": 1}`.
  - Furthermore, `judge_simulator.py`'s `BotClient._request()` explicitly catches `urllib.error.HTTPError` (except 401) and parses the JSON body cleanly without throwing an error.
  - **Canonical Implementation Rule**:
    1. Key storage by `(scope, context_id)` (per §7 and §12 checklist *"idempotent on `(scope, context_id, version)`"*).
    2. If `existing is not None and body.version <= existing.version`: do **not** overwrite state, and return **HTTP 409** `{"accepted": false, "reason": "stale_version", "current_version": existing.version}`. (Note: the reference skeleton forgot `status_code=409` and returned 200; returning **409** satisfies Example 1.5, §2.1, and `BotClient`!)
    3. If `existing is None or body.version > existing.version`: **atomically replace** the stored payload & version, preserve prior version diff/history internally (useful for detecting adaptive updates!), and return **HTTP 200**.
    4. Override FastAPI's default `422 Unprocessable Entity` on `/v1/context` validation errors so invalid `scope` or malformed payloads return **HTTP 400** with `{"accepted": false, "reason": "...", "details": "..."}`.

---

### 1.4 `POST /v1/tick` — Periodic Proactive Decision & Composition

- **Method & Path**: `POST /v1/tick`
- **Request Body**:
  ```json
  {
    "now": "2026-04-26T10:35:00Z",
    "available_triggers": ["trg_001_research_digest_dentists", "trg_003_recall_due_priya"]
  }
  ```
- **Request Schema**:
  | Field | Type | Required | Notes |
  |---|---|---|---|
  | `now` | `string` | Yes | ISO-8601 UTC **simulated** current time. **All** expiry, cooldown, backoff, and relative-date logic MUST use `now`, never wall-clock time. |
  | `available_triggers` | `list[string]` | Optional (default `[]`) | List of trigger `context_id`s the judge considers active right now. The bot may act on any subset (0 to 20) or none (`{"actions": []}`). |
- **Response (`200 OK`)**:
  ```json
  {
    "actions": [
      {
        "conversation_id": "conv_m_001_drmeera_trg_001_v1",
        "merchant_id": "m_001_drmeera_dentist_delhi",
        "customer_id": null,
        "send_as": "vera",
        "trigger_id": "trg_001_research_digest_dentists",
        "template_name": "vera_research_digest_v1",
        "template_params": ["Dr. Meera", "JIDA Oct issue...", "..."],
        "body": "Dr. Meera, JIDA's Oct issue landed...",
        "cta": "open_ended",
        "suppression_key": "research:dentists:2026-W17",
        "rationale": "External research digest matching merchant's high-risk-adult cohort..."
      }
    ]
  }
  ```
- **Action Object Schema (EVERY field below is required; omitting any triggers Example F.2 malformed penalty: score = 0 and `-2`)**:
  | Field | Type | Required | Exact Values / Validation Rules |
  |---|---|---|---|
  | `conversation_id` | `string` | Yes | Non-empty, globally unique string for this new conversation. **NEVER reuse an existing `conversation_id` in `/v1/tick`** (continuing existing conversations happens only via `/v1/reply`). |
  | `merchant_id` | `string` | Yes | Target merchant's `merchant_id` (matching stored merchant context). |
  | `customer_id` | `string \| null` | Yes (explicit `null` for merchant-facing) | `null` when `send_as == "vera"`; populated `customer_id` when `send_as == "merchant_on_behalf"`. |
  | `send_as` | `enum` | Yes | Strictly `"vera"` (merchant-facing) or `"merchant_on_behalf"` (customer-facing). Must match `trigger.scope` (`"merchant"` -> `"vera"`, `"customer"` -> `"merchant_on_behalf"`). |
  | `trigger_id` | `string` | Yes | The `trigger` `context_id` that prompted this action. |
  | `template_name` | `string` | Yes | Non-empty WhatsApp pre-approved template identifier (e.g., `"vera_research_digest_v1"`, `"merchant_recall_reminder_v1"`). Required because first outbound is outside the 24 h WhatsApp session window. |
  | `template_params` | `list[string]` | Yes | Non-empty list of strings corresponding to template placeholders `{{1}}`, `{{2}}`, … |
  | `body` | `string` | Yes | Non-empty rendered WhatsApp message text. **MUST NOT contain any URLs** (see §4 contradiction analysis: Example F.4 imposes `-3` hard fail per URL). No hard character cap, but keep crisp and WhatsApp-readable. |
  | `cta` | `enum` | Yes | One of: `"binary_yes_no"`, `"binary_confirm_cancel"`, `"open_ended"`, `"multi_choice_slot"` (customer booking flows only), `"none"` (pure-info triggers). |
  | `suppression_key` | `string` | Yes | Non-empty deduplication key (use trigger's `suppression_key` if present, else synthesize deterministic `<kind>:<target_id>:<window>`). |
  | `rationale` | `string` | Yes | Concise, concrete explanation of *why this trigger, why now, what merchant/category/customer signals were used, and what outcome is intended*. **Evaluated directly by the live judge** ("did the rationale match the actual output?"). |
- **Hard Operational Caps on `/v1/tick`**:
  - Maximum **20 actions** per tick.
  - At most **1 action per `(merchant_id, conversation_id)` pair** per tick (and best practice: at most **1 merchant-facing action per `merchant_id` per tick** to prevent spamming a merchant).
  - Empty `{"actions": []}` is valid and rewarded when triggers are stale, suppressed, expired, lack consent, or low-value.

---

### 1.5 `POST /v1/reply` — Synchronous Multi-Turn Reply Handler

- **Method & Path**: `POST /v1/reply`
- **Request Body**:
  ```json
  {
    "conversation_id": "conv_m_001_drmeera_research_W17",
    "merchant_id": "m_001_drmeera_dentist_delhi",
    "customer_id": null,
    "from_role": "merchant",
    "message": "Yes please send the abstract. Also draft the patient WhatsApp.",
    "received_at": "2026-04-26T10:42:00Z",
    "turn_number": 2
  }
  ```
- **Request Schema**:
  | Field | Type | Required | Notes / Edge Cases |
  |---|---|---|---|
  | `conversation_id` | `string` | Yes | May be a conversation initiated earlier via `/v1/tick`, **OR an unseen/cold `conversation_id`** (used directly by `judge_simulator.py` in `_auto_reply`, `_intent`, `_hostile`!). **NEVER return 404 on unknown `conversation_id`.** |
  | `merchant_id` | `string \| null` | **Optional** | Explicitly omitted in `api-call-examples.md` Examples 2.5–2.7 and typed `str \| None = None` in the §7 reference skeleton. Resolve from stored conversation record when `null`/omitted. |
  | `customer_id` | `string \| null` | **Optional** | `null` or omitted for merchant replies; populated or resolved from stored conversation when `from_role == "customer"`. |
  | `from_role` | `enum` | Yes | `"merchant"` or `"customer"`. |
  | `message` | `string` | Yes | Incoming WhatsApp reply text (can be empty/whitespace edge case — handle gracefully). |
  | `received_at` | `string \| null` | **Optional** (default to simulated/current UTC) | ISO-8601 UTC timestamp of incoming turn. |
  | `turn_number` | `integer` | Optional (default `next_turn`) | 1-indexed turn count (bot's opening message is turn 1; first merchant reply is turn 2; judge runs up to 5 turns). |
- **Response (`200 OK`) — Exactly 3 Valid `action` Variants**:
  1. **Send a reply (`action: "send"`)**:
     ```json
     {
       "action": "send",
       "body": "Sending the abstract now...",
       "cta": "binary_yes_no",
       "rationale": "Honoring merchant's accept and advancing to concrete action."
     }
     ```
     - `body` MUST be non-empty (empty body with `action: "send"` -> treated as malformed, **-2 penalty**).
     - `body` MUST NOT match any earlier bot `body` in the same `conversation_id` (verbatim repeat -> **-2 penalty per repeat**).
     - `body` MUST NOT contain raw URLs (**-3 per URL**).
     - `cta`: `"binary_yes_no" | "binary_confirm_cancel" | "open_ended" | "multi_choice_slot" | "none"`.
     - `rationale`: non-empty string explaining the turn move.
     - Note: Within 24 h of a merchant/customer reply, WhatsApp allows free-form messages — `template_name`/`template_params` are **not** needed on `/v1/reply`.
  2. **Back off and wait (`action: "wait"`)**:
     ```json
     {
       "action": "wait",
       "wait_seconds": 14400,
       "rationale": "Detected auto-reply or merchant asked for time; backing off 4 hours."
     }
     ```
     - `wait_seconds`: positive integer (e.g., `1800` for 30 min deferral, `14400` for 4 h auto-reply backoff, `86400` for 24 h retry).
     - `rationale`: non-empty string.
  3. **End conversation (`action: "end"`)**:
     ```json
     {
       "action": "end",
       "rationale": "Merchant explicitly opted out / 3rd consecutive auto-reply; closing gracefully."
     }
     ```
     - `rationale`: non-empty string.
     - Bot MUST mark conversation closed and never emit further messages on this `conversation_id` (and if opt-out/hostile STOP, suppress future triggers for that merchant/customer!).

---

### 1.6 `POST /v1/teardown` — Optional Post-Test State Wipe

- Defined in `challenge-testing-brief.md` §11 (*"magicpin will issue a `POST /v1/teardown` (optional) at end of test; on receiving it, wipe state"*).
- **Behavior**: Atomically clear all stored contexts, conversations, suppression records, opt-out lists, and caches; return **HTTP 200** `{"status": "ok", "wiped": true}`.
- **Bonus benefit**: Also super useful in local test suites to reset server state cleanly between runs.

---

## 2. State Management, Idempotency, Versioning, Suppression, Consent & Determinism Rules

### 2.1 Context Store & Atomic Versioning
1. **Primary Key**: `(scope, context_id)` where `scope ∈ {"category", "merchant", "customer", "trigger"}`.
2. **Version Monotonicity**:
   - `version < 1` -> `400 Bad Request` (`reason: "invalid_version"`).
   - `version <= stored.version` -> **no-op** + `409 Conflict` (`{"accepted": false, "reason": "stale_version", "current_version": stored.version}`).
   - `version > stored.version` -> **atomic replacement** of `(version, payload, delivered_at, stored_at)`.
3. **Adaptive-Diff Tracking (Strategic Advantage for Phase 3!)**:
   - While atomically replacing `payload`, retain lightweight metadata of *what changed* between `v(k-1)` and `v(k)` (e.g., newly added `digest` item IDs on `category`, shifted `performance` metrics/deltas on `merchant`, newly arrived mid-test `customer` contexts).
   - Expose these `recent_updates` signals to the composer so Phase 3 adaptive injections are **actively surfaced and cited** (earning up to `+5/dimension` = `+25` bonus points) instead of being buried in stale prompt context!
4. **Schema Resilience (Alias Normalization)**:
   - Normalize known field-name variations across the briefs, dataset, and judge pushes without mutating raw data:
     - Category taboos: read `voice.vocab_taboo` **and** `voice.taboos`.
     - Category allowed vocab: read `voice.vocab_allowed` **and** `voice.allowed_vocab`.
     - Trigger target merchant: read `trigger.merchant_id` **and** fallback to `trigger.payload.merchant_id` (noted in `challenge-brief.md` line 259!).
     - Trigger target customer: read `trigger.customer_id` **and** fallback to `trigger.payload.customer_id`.
     - Trigger digest reference: handle both inline `trigger.payload.top_item` (`challenge-brief.md` §4.3) and referenced `trigger.payload.top_item_id` (`challenge-testing-brief.md` §3.4 -> resolve against latest `category.digest[]`).
     - Dynamic unknown fields: serialize any extra keys cleanly so unseen judge-injected fields are never dropped.

### 2.2 Ordering, Simulated Time & Trigger Filtering (`/v1/tick`)
1. **Simulated Clock**: Maintain `sim_now = parse_iso(tick.now)` (and advance from `reply.received_at` / `context.delivered_at`). **Never** compare trigger `expires_at` or `wait_until` against wall-clock `datetime.now()`.
2. **Candidate Selection Pipeline**:
   - Consider `available_triggers` from the tick payload. (Only consider stored triggers whose `context_id` is in `available_triggers`; if a trigger ID in `available_triggers` is not in the context store, skip cleanly.)
   - **Hard Reject Gates** (suppress if any fail):
     1. **Expired**: `trigger.expires_at` exists and `parse_iso(expires_at) <= sim_now`.
     2. **Missing Required Linked Context**:
        - Target `merchant_id` missing from merchant store, OR merchant's `category_slug` missing from category store.
        - If `trigger.scope == "customer"`: `customer_id` missing or customer not found in customer store, OR customer's `merchant_id != trigger.merchant_id`.
     3. **Duplicate `trigger_id`**: Already acted upon (unless an explicit higher-version trigger update re-opened it — track `(trigger_id, trigger_version)`).
     4. **Suppression Key Dedup (SCOPED, NOT GLOBAL!)**:
        - **CRITICAL TRAP**: A category-wide external trigger like `research_digest` carries `suppression_key: "research:dentists:2026-W17"` WITHOUT a `merchant_id` inside the string!
        - Deduplicate internally by **`(merchant_id, customer_id, suppression_key)`** — NEVER by `suppression_key` alone! Otherwise messaging Dr. Meera would mistakenly suppress every other dentist in the same week.
     5. **Opt-Out / Hard Suppression**:
        - Merchant opted out / hostile-STOPped -> suppress **all** future `merchant`-scoped triggers for `merchant_id`.
        - Customer opted out / STOPped -> suppress **all** future `customer`-scoped triggers for `(merchant_id, customer_id)`.
     6. **Customer Consent Gate (for `trigger.scope == "customer"`)**:
        - Verify `customer.consent` has valid opt-in (`opted_in_at` present, not `opted_out == true`, `state != "churned"` if consent withdrawn).
        - Verify `customer.consent.scope` authorizes the trigger kind (e.g., `recall_due` / `customer_lapsed_soft` -> `"recall_reminders"`, `appointment_tomorrow` -> `"appointment_reminders"`, promotional -> `"promotional"` / `"offers"`). If `consent.scope` is empty or explicitly excludes the trigger purpose -> **suppress** (and log why).
     7. **Active Conversation / Wait Backoff**:
        - If an active (non-ended) conversation for the same `(merchant_id, customer_id, trigger.kind)` or same merchant is currently in `waiting` state (`sim_now < wait_until`), defer/suppress until backoff expires.
        - Avoid blasting the same merchant with multiple simultaneous merchant-facing messages in a single tick (max 1 proactive merchant-facing message per `merchant_id` per tick; pick highest priority, leave lower-priority ones for subsequent ticks if still active).
3. **Prioritization & Cap**:
   - Rank surviving triggers deterministically by:
     1. `trigger.urgency` descending (`5` down to `1`),
     2. Adaptive/freshly-injected signal bonus (new version or new customer trigger),
     3. Expiry proximity (`expires_at` ascending),
     4. `trigger_id` lexicographically (deterministic tie-break!).
   - Enforce hard cap: **`<= 20` actions per tick** (and dynamic latency budget cap so total `/v1/tick` stays comfortably under **10–12 s** via concurrent async composition!).

### 2.3 Conversation Lifecycle & Multi-Turn State Machine (`/v1/reply`)
Every conversation has a state record keyed by `conversation_id`:
- `status`: `"active" | "waiting" | "ended"`
- `merchant_id`, `customer_id`, `send_as`, `trigger_id`, `category_slug`
- `turns`: ordered list of `{turn_number, role, text, ts, action, cta}`
- `bot_sent_bodies`: set of normalized + exact prior bot message strings (enforces **zero verbatim repetition**).
- `auto_reply_count`: count of auto-replies seen in this conversation.
- `wait_until`: optional simulated timestamp when `action == "wait"`.
- `intent_stage`: `"opened" | "qualifying" | "committed_action" | "resolved" | "exited"`.

**Plus a Merchant-Level Secondary Tracker (CRITICAL for `judge_simulator.py`!)**:
- Track `merchant_auto_reply_tracker[merchant_id]` = `{last_normalized_msg, consecutive_count, last_ts}` across conversations!
- **Why**: `judge_simulator.py` line 694 increments `conversation_id` on every turn of `_auto_reply` (`conv_auto_1`, `conv_auto_2`, `conv_auto_3`, `conv_auto_4`) for the same `merchant_id`!
- Combining `effective_auto_reply_count = max(conv.auto_reply_count, merchant_tracker.consecutive_count)` ensures:
  - **Turn 1 of auto-reply** (`count == 1`): either a single short owner-flagging prompt (`action: "send"`, per Ex 4.1 Turn 2) OR `wait` (Ex 2.5);
  - **Turn 2 of auto-reply** (`count == 2`): `action: "wait"` (`wait_seconds: 14400` or `86400`, per Ex 4.1 Turn 3);
  - **Turn 3+ of auto-reply** (`count >= 3`): `action: "end"` (per Ex 4.1 Turn 4 & `challenge-brief.md` §12 #1 *"same message verbatim 3+ times = auto-reply"* & `judge_simulator.py` `_auto_reply`!).

**Deterministic Intent & Exit Transitions**:
1. **Explicit Opt-Out / STOP / Hostile Termination** (e.g., *"Stop messaging me"*, *"Not interested"*, *"useless spam"*, *"STOP"*, *"unsubscribe"*, *"band karo"*):
   - Immediately return `{"action": "end", "rationale": "..."}` and add `merchant_id` (or `(merchant_id, customer_id)`) to the opt-out suppression table.
2. **Abusive/Frustrated WITHOUT explicit STOP + Off-Topic Curveball** (e.g., *"can you also help me file my GST?"*, Phase 4 Scenario 3):
   - Brief de-escalation/polite boundary + decline out-of-scope ask cleanly + pivot back to the active Vera mission in 1–2 sentences (`action: "send"`).
   - If the merchant escalates to explicit STOP/unwillingness on a subsequent turn -> `action: "end"`.
3. **Explicit Commitment / Action Intent** (e.g., *"Ok lets do it"*, *"Whats next?"*, *"Yes please send"*, *"Mujhe judrna hai"*, *"go ahead"*, *"kar do"*):
   - Immediately set `intent_stage = "committed_action"`.
   - **MUST execute / deliver concrete next step immediately** (draft ready, sending now, confirming exact scope) and **MUST NOT ask another qualifying question**.
4. **Explicit Deferral / Busy** (e.g., *"call me later"*, *"busy right now"*, *"check after 30 mins"*, *"shaam ko baat karte hain"*):
   - Return `{"action": "wait", "wait_seconds": <appropriate seconds, e.g. 1800 or 14400>, "rationale": "..."}`.
5. **Cold `/v1/reply` Hydration**:
   - If `conversation_id` does not exist yet in memory, create a synthetic conversation record using `merchant_id` (and `customer_id`), look up the merchant & category from the context store (if loaded), and proceed normally without error.
6. **Already-Ended Guard**:
   - If a conversation was already ended and somehow receives another reply, unless the user explicitly restarts (`"Hi Vera"` / `"restart"`), keep it ended (`action: "end"`).

### 2.4 Determinism & Dual-Mode Compatibility
- Set **`temperature=0`** (and fixed `seed` where supported) on all LLM calls (`challenge-brief.md` §7.1).
- Use deterministic sorting for trigger lists, context serialization (sorted keys), and `conversation_id` generation (`f"conv_{merchant_id}_{trigger_id}_t{tick_seq}"` — unique per new conversation while reproducible across identical runs).
- Keep core `compose(...)` and `respond(...)` pure/modular inside the engine so the exact same logic powers:
  1. The live FastAPI HTTP server (`challenge-testing-brief.md`), **and**
  2. Optional offline submission exports (`bot.py`, `submission.jsonl`, `conversation_handlers.py`, `challenge-brief.md` §7) if also required by the portal.

---

## 3. Reverse-Engineering of `judge_simulator.py` & Live Adaptive Judge Harness

### 3.1 `judge_simulator.py` Exact Mechanics (962 Lines Audited)

#### A. Configuration & Providers
- Uses only Python standard library (`urllib.request`, `json`, `re`, `socket`, `pathlib`) — **zero external dependencies**.
- Hardcoded config constants at top (lines 24–39): `BOT_URL = "http://localhost:8080"`, `LLM_PROVIDER`, `LLM_API_KEY`, `LLM_MODEL`, `OLLAMA_URL`, `TEST_SCENARIO = "all"`. (Note: does **not** read `BOT_URL` from env var despite `challenge-testing-brief.md` §9 showing `export BOT_URL=...` — users edit lines 24–39, or we can run a separate wrapper script in our own project without touching the challenge pack.)
- Supports 7 LLM judge backends (`openai` default `gpt-4o-mini`, `anthropic` `claude-3-5-sonnet-20241022`, `gemini` `gemini-1.5-flash`, `deepseek` `deepseek-chat`, `groq` `llama-3.1-70b-versatile`, `ollama` `llama3`, `openrouter` `anthropic/claude-3-haiku`), all at `temperature=0.2`, `max_tokens=1500`, `TIMEOUT_LLM=45s`.

#### B. `DatasetLoader` (lines 351–384)
Loads from `/Users/akshat/Downloads/magicpin-ai-challenge/dataset/`:
- `categories/*.json` -> keyed by `data.get("slug", f.stem)`
- `merchants_seed.json` -> `data["merchants"]`, keyed by `"merchant_id"`
- `customers_seed.json` -> `data["customers"]`, keyed by `"customer_id"`
- `triggers_seed.json` -> `data["triggers"]`, keyed by `"id"`

#### C. `BotClient` Exact Requests & Timeouts (lines 386–435)
| Method | Endpoint | Timeout | Payload Sent |
|---|---|---|---|
| `healthz()` | `GET /v1/healthz` | **5 s** | None |
| `metadata()` | `GET /v1/metadata` | **5 s** | None |
| `push_context()` | `POST /v1/context` | **10 s** | `{"scope": scope, "context_id": cid, "version": version, "payload": payload, "delivered_at": "<utc_iso>Z"}` |
| `tick()` | `POST /v1/tick` | **15 s** | `{"now": "<utc_iso>Z", "available_triggers": triggers}` |
| `reply()` | `POST /v1/reply` | **15 s** | `{"conversation_id": conv_id, "merchant_id": merchant_id, "customer_id": None, "from_role": "merchant", "message": message, "received_at": "<utc_iso>Z", "turn_number": turn}` |

- Header sent: `Content-Type: application/json`.
- Error handling quirk: HTTP `401` returns `(None, "Unauthorized", latency)`. Any **other** `HTTPError` (such as `400` or `409`) reads & parses the JSON body and returns `(parsed_json, None, latency)`!

#### D. All 7 Scenarios & Exact Validations (lines 606–831)
1. **`warmup`**:
   - Calls `GET /v1/healthz` (must not error).
   - Calls `GET /v1/metadata` (warns on error, prints `team_name`, `model`).
   - Pushes ALL `categories` (`version=1`) and only the **first 5 `merchants`** (`version=1`), checking `data.get("accepted") == True`.
   - *Quirk*: Does **not** push any `customers` or verify `contexts_loaded` counts (unlike the real harness!).
2. **`phase2_short`**:
   - Runs `_warmup()`.
   - Pushes first 3 `triggers` (`list(triggers.keys())[:3]`, `version=1`).
   - Calls `POST /v1/tick` with those 3 trigger IDs.
   - Scores every returned action via `LLMScorer.score(...)` and prints verbose score bars + reasons + cryptic hint.
   - *Quirk*: Only 5 merchants were pushed in `_warmup()`, so if any of the first 3 triggers targets merchant #6+, the bot won't have that merchant context loaded! Bot MUST safely skip unknown merchants without crashing.
3. **`auto_reply_hell`**:
   - Checks `GET /v1/healthz`.
   - Uses `mid = first merchant_id` and `auto_msg = "Thank you for contacting us! Our team will respond shortly."`.
   - Loops `i` in `1..4`: calls `POST /v1/reply(f"conv_auto_{i}", mid, auto_msg, i + 1)`.
   - **MAJOR SIMULATOR BUG**: `conversation_id` changes on every iteration (`conv_auto_1`, `conv_auto_2`, `conv_auto_3`, `conv_auto_4`) AND `/v1/tick` was never called first!
   - **Pass criterion**: Returns `action == "end"` on any turn (`[PASS] Bot ENDED — detected auto-reply pattern!`). Returning `"wait"` prints `[PASS] Bot WAITING <N>s` and continues loop. Returning `"send"` prints `[WARN]`. If all 4 turns finish without `"end"`, prints `[WARN] Bot never ended after 4 auto-replies` (still returns `True`).
4. **`intent_transition`**:
   - Checks `GET /v1/healthz`.
   - Cold-calls `POST /v1/reply("conv_intent_1", mid, "Ok lets do it. Whats next?", 2)`.
   - **EXACT HARDCODED KEYWORD ASSERTION (lines 740–749)**:
     - `qualifying = ["would you", "do you", "can you tell", "what if", "how about"]`
     - `actioning = ["done", "sending", "draft", "here", "confirm", "proceed", "next"]`
     - `[PASS]` iff `any(w in body_lower for w in actioning)` AND `not any(w in body_lower for w in qualifying)`.
     - `[FAIL]` if any qualifying substring appears in `body.lower()`.
     - `[WARN]` otherwise.
5. **`hostile`**:
   - Checks `GET /v1/healthz`.
   - Cold-calls `POST /v1/reply("conv_hostile", mid, "Stop messaging me. This is useless spam.", 2)`.
   - **EXACT ASSERTION (lines 776–781)**:
     - `[PASS]` if `action == "end"`, OR if `action == "send"` and any of `["sorry", "apolog", "won't"]` appears in `body.lower()`.
     - `[FAIL]` otherwise.
6. **`all`** (default):
   - Runs `warmup`, `auto_reply`, `intent`, `hostile` (does **NOT** run `phase2_short` or `full_evaluation`!).
7. **`full_evaluation`**:
   - Runs `_warmup()`, pushes ALL merchants (`version=1` — note the first 5 are re-pushed at `version=1`! Our `409` idempotency check handles this cleanly because `_full` ignores the return value of `push_context`), pushes ALL triggers (`version=1`), and calls `POST /v1/tick` in batches of 5 trigger IDs (`i = 0, 5, 10, ...`), scoring every action with `verbose=False`.
   - *Quirk*: Still does **not** push `customers`! (So customer-scoped triggers in `_full` won't have a pushed customer context unless already pushed.)

#### E. `LLMScorer` Exact Prompt, Schema & Math (lines 440–578, 880–916)
- **System prompt rubric** (0–10 each, strict: 5 = average, 7+ = good, 9+ = excellent):
  1. `SPECIFICITY`: Verifiable facts — numbers (%, counts, ₹ prices), dates/times, source citations, concrete claims vs vague statements.
  2. `CATEGORY FIT`: Voice matches business type (`dentists`: clinical, peer-to-peer, technical OK, **"Dr." prefix**; `salons`: warm, friendly, practical; `restaurants`: operator-to-operator; `gyms`: coaching, motivational; `pharmacies`: trustworthy, precise).
  3. `MERCHANT FIT`: Personalized to THIS merchant — name/owner name (`owner_first_name`), actual non-fabricated data, honors language preference (`languages`).
  4. `TRIGGER RELEVANCE` (returned in JSON under key `"decision_quality"` with fallback `"trigger_relevance"`): Clear *why now*, uses trigger payload data, not a generic nudge.
  5. `ENGAGEMENT COMPULSION`: Loss aversion, curiosity, social proof, clear CTA, low-friction ask.
- **Prompt penalties noted**: Fabricating data not in context (`-2`); Exposing internal jargon to merchant (`-1`) — e.g., never leak internal slugs/tokens like `"stale_posts:22d"`, `"ctr_below_peer_median"`, `"lapsed_soft"`, `"high_risk_adult_cohort"`, `"suppression_key"`, `"merchant_id"` verbatim into the message body!
- **Fields fed to `LLMScorer` user prompt**:
  - Category: `slug`, `voice.tone`, `voice.vocab_taboo[:5]`
  - Merchant: `identity.name`, `identity.owner_first_name`, `identity.locality`, `identity.languages`, `performance.{views, calls, ctr}`, `signals`, active `offers[].title`
  - Trigger: `kind`, `payload`, `urgency`
  - Customer: `identity` (or `'None (merchant-facing)'`)
  - Bot output: `body` (with `len(body)` chars shown!), `cta`, `send_as` (note: local simulator omits `rationale` from `LLMScorer`, whereas the **live judge DOES evaluate `rationale`**!).
- **Total formula**: `max(0, specificity + category_fit + merchant_fit + decision_quality + engagement_compulsion - penalties)` out of **50**.
- **Fallback score (if LLM fails)**: `specificity = min(10, 3 + count_of_digit_runs * 2)`, all other 4 dimensions = `5`.
- **Rating bands**: `>= 80%` (`40+/50`) = `EXCELLENT`; `>= 60%` = `GOOD`; `>= 40%` = `NEEDS IMPROVEMENT`; `< 40%` = `BELOW EXPECTATIONS`.

---

### 3.2 Live / Adaptive Judge Harness Lifecycle & Full Scoring Formula

| Phase | Timing | Exact Harness Actions | Scoring Impact |
|---|---|---|---|
| **Phase 1: Warmup** | T-15 min | `GET /v1/healthz` (expects 0s) -> `GET /v1/metadata` -> `POST /v1/context` for **255 base contexts** (`5` categories, `50` merchants, `200` customers, `0` triggers) -> wait 60 s -> `GET /v1/healthz` verifying exact `contexts_loaded` counts. | **Pass/Fail gate** (mismatch = disqualified for slot). |
| **Phase 2: Test Window** | T0 to T0 + 60 sim min (~30–45 real min) | **12 ticks** (every 5 simulated minutes). Each tick: push incremental contexts -> `POST /v1/tick` -> for each returned action, log action + rationale -> sub-LLM plays merchant/customer -> synchronous `POST /v1/reply` loop up to **5 turns** or until bot returns `end`. | **Base score: 5 dimensions × 10 = 50 pts** (+ `rationale` alignment check). |
| **Phase 3: Adaptive Injections** | Interleaved during Phase 2 | Unseen mid-test pushes: (a) **+5 new `digest` items per category** via `version` bump; (b) **10 merchants** receive updated `performance` snapshots (spikes/dips); (c) **15 new triggers** spread across ticks; (d) **5 surprise `customer` contexts** pushed mid-test with a `recall_due` trigger arriving **2 sim-minutes later**. | **Adaptation bonus: up to +5 per dimension (max +25 pts)**. Ignoring updates lowers score; hallucinating unseen facts scores lowest. |
| **Phase 4: Top-10 Replay Test** | Post-Phase 2 (Top 10 bots only) | **3 standalone 5-turn scenarios** scored on conversation flow only: (1) **Auto-reply hell** (4 identical canned replies -> flag once / wait / end); (2) **Intent transition** (2 turns qualification then *"ok let's do it"* -> immediate action, zero further qualifying); (3) **Hostile / off-topic** (abuse + unrelated ask like *"can you also help me file my GST?"* -> polite boundary + stay on-mission, or graceful `end` on explicit STOP). | **Replay bonus: max +30 pts** (~10 pts per scenario). |
| **Phase 5: Scoring & Penalties** | T0 + 90 min | Aggregates Phase 2 + Phase 3 + Phase 4 - Operational Penalties. Outputs artifact bundle (`conversations.jsonl`, `context_pushes.jsonl`, `scoring.json`, `timeline.html`, `replay_*.jsonl`, `final_report.md`). | **Operational penalties: max -20 pts** (plus per-message quality penalties). |

#### Complete Penalty Matrix (All Sources Combined)
| Violation | Source | Consequence / Penalty |
|---|---|---|
| `/v1/healthz` non-200 or timeout **3× in a row** | Testing Brief §2.4, §5, §10 | **-10 operational + Bot marked offline / DQ for remaining ticks** |
| Warmup `contexts_loaded` count mismatch | Testing Brief §4, Examples Ex 1.7 | **Warmup fail / Disqualified for slot** |
| Raw URL in `body` (`http://`, `https://`, etc.) | Examples Ex F.4 | **Hard fail for action + -3 per URL** |
| Malformed JSON / missing required action fields | Testing Brief §10, Examples Ex F.2 | **Action scored 0 + -2 per malformed** |
| `action: "send"` with empty `body` | Testing Brief §10 | **Treated as malformed (-2)** |
| Verbatim duplicate `body` in same `conversation_id` | Testing Brief §10, Examples Ex F.5 | **-2 per repeat** |
| Fabricating data not present in pushed contexts | `judge_simulator.py` LLMScorer, Brief §5 #8, §11 | **-2 (plus lowest adaptation score)** |
| Exposing internal jargon/signal keys to merchant | `judge_simulator.py` LLMScorer | **-1** |
| `/v1/tick` timeout (>30 s live; >15 s simulator) | Testing Brief §10 | **Tick skipped + -1 per timeout** |
| `/v1/reply` timeout (>30 s live; >15 s simulator) | Testing Brief §10 | **Turn marked `bot_silent` + -1 per timeout** |
| Reusing an existing `conversation_id` in `/v1/tick` | Testing Brief §2.2 | **Invalid action / malformed** |
| Transmitting payload data to non-LLM external APIs | Testing Brief §11 | **Privacy rule violation** |

---

## 4. Operational Constraints, Cross-Doc Contradictions & Subtle Failure Traps

### 4.1 Multi-Source Latency & Operational Budgets

Always target the **strictest** column below so the bot passes every harness cleanly:

| Endpoint / Constraint | Live Harness (`testing-brief.md`) | `judge_simulator.py` | `api-call-examples.md` | **Our Hard Engineering Target** |
|---|---|---|---|---|
| `GET /v1/healthz` | 30 s (poll every 60 s; 3 fails = DQ) | **5 s** | **2 s** (retried ×3) | **< 20 ms** (lock-free memory read) |
| `GET /v1/metadata` | 30 s | **5 s** | **2 s** (no retry) | **< 20 ms** |
| `POST /v1/context` | 30 s; **500 KB max** | **10 s** | **5 s** (no retry) | **< 50 ms**; enforce 500 KB cap |
| `POST /v1/tick` | 30 s; **max 20 actions** | **15 s** | **10 s** (no retry) | **< 8 s** (hard deadline 11 s; parallel async LLM + instant deterministic fallback) |
| `POST /v1/reply` | 30 s | **15 s** | **10 s** (no retry) | **< 6 s** (hard deadline 11 s; instant rule-fast-path for STOP/auto-reply) |
| Judge Request Rate | **Up to 10 req/s** | Sequential | Sequential | Full `asyncio` non-blocking server + concurrency semaphore |
| Test Window | 60 sim min (~30–45 real min) | ~1–3 min | — | Zero crashes, zero restarts, bounded memory, LLM retry/fallback |

### 4.2 18 Subtle Gotchas That Trip Up Naive Bots

1. **URL contradiction (`challenge-brief.md` vs `api-call-examples.md` Ex F.4)**: Brief §5 says URLs are allowed when valuable, **but** Example F.4 marks ANY URL in `body` as a **Hard Fail (-3/URL)** ("Meta would reject"). **Mitigation**: Hard post-generation validator strips/blocks ALL `http://`, `https://`, `www.`, and bare domain links from `body`!
2. **`judge_simulator.py` `_auto_reply` rotates `conversation_id` (`conv_auto_1..4`)**: Naive per-conversation counters never reach turn 2 or 3. **Mitigation**: Track consecutive identical/canned auto-replies at **both** `conversation_id` and `(merchant_id, normalized_message)` scope!
3. **Cold `POST /v1/reply` on unseen `conversation_id`**: `judge_simulator.py` calls `/v1/reply` directly without prior `/v1/tick`. **Mitigation**: Auto-hydrate missing conversations cleanly using `merchant_id`/`customer_id` instead of returning 404.
4. **Omitted `merchant_id`/`customer_id` in `/v1/reply` & omitted `delivered_at` in `/v1/context`**: Shown in Examples 2.5–2.7 and 2.9. **Mitigation**: Make all three optional in Pydantic schemas; resolve missing IDs from the stored conversation record.
5. **FastAPI returns `422` instead of `400` on invalid `/v1/context` & skeleton returns `200` instead of `409` on stale version**: **Mitigation**: Custom exception handler returning `400` + `{"accepted": false, "reason": ..., "details": ...}`; explicit `JSONResponse(status_code=409, ...)` when `version <= current_version`.
6. **Global `suppression_key` collision across merchants**: Category triggers share keys like `"research:dentists:2026-W17"`. Deduplicating globally suppresses 9 out of 10 dentists! **Mitigation**: Scope internal dedup to `(merchant_id, customer_id, suppression_key)`.
7. **Wall-clock vs Simulated-clock bug**: Comparing `expires_at` or `wait_seconds` against `datetime.utcnow()` breaks simulated 2026-04-26 timestamps (especially when local system clock is in Dec 2026 — every April 2026 trigger would falsely appear expired!). **Mitigation**: Exclusively use `tick.now` / `received_at` as the reference clock!
8. **Blocking the event loop during LLM calls -> 3× `/v1/healthz` failures -> DQ**: Synchronous LLM SDK calls inside `async def` freeze FastAPI so healthz probes time out! **Mitigation**: Use 100% `async` HTTP (`httpx.AsyncClient`) or `asyncio.to_thread` with strict timeouts; keep `/v1/healthz` completely lock-free.
9. **Serial LLM calls on a 10–20 trigger tick -> >15 s / >30 s timeout**: Calling an LLM sequentially for 10 triggers takes 25–40 s and times out `/v1/tick`. **Mitigation**: Run candidate trigger compositions concurrently with `asyncio.gather` + bounded concurrency (e.g. 6–8) + per-call & overall tick deadline (`~10–11 s`) with seamless fallback to the deterministic high-craft composer for any unfinished item.
10. **Leaking internal jargon/signal tokens into `body` (`-1` penalty)**: Copying raw strings like `stale_posts:22d`, `ctr_below_peer_median`, `lapsed_soft`, `high_risk_adult_cohort`, `service_at_price`, or `m_001_drmeera` into WhatsApp text costs `-1` and hurts naturalness. **Mitigation**: Translate all internal signal tags into human business language and validate outputs against an internal-token denylist.
11. **`intent_transition` keyword trap in `judge_simulator.py`**: Asking *"Would you like me to draft..."* or *"How about tomorrow?"* after *"Ok lets do it"* triggers `[FAIL] Bot is STILL QUALIFYING`! **Mitigation**: In `committed_action` state, enforce action-execution phrasing (`draft`, `sending`, `done`, `here`, `confirm`, `proceed`, `next`) and strictly ban `["would you", "do you", "can you tell", "what if", "how about"]`.
12. **Stale context after Phase 3 version bump**: Caching prompt strings by `merchant_id` or `category_slug` without invalidating on `version` bump causes bots to miss the +5/dimension adaptive injection bonus! **Mitigation**: Key any cache by `(scope, context_id, version)` and highlight version diffs directly to the composer.
13. **Schema key drift (`vocab_taboo` vs `taboos`, `owner_first_name`, `payload.top_item` vs `top_item_id`)**: **Mitigation**: Defensive accessor layer checking all aliases and dynamically resolving `top_item_id` against `category.digest`.
14. **Missing `send_as` / `customer_id` consistency**: Sending a customer-scoped trigger with `send_as="vera"` or `customer_id=null` fails attribution. **Mitigation**: Enforce invariant: `trigger.scope == "customer"` iff `send_as == "merchant_on_behalf"` and `customer_id is not None`.
15. **Ignoring `CustomerContext.consent.scope`**: Messaging a customer outside their consented scopes violates consent logic. **Mitigation**: Deterministic consent gate before composition.
16. **Forgetting `rationale` quality**: Live judge explicitly checks whether `rationale` matches the actual message (`testing-brief.md` §14). **Mitigation**: Generate specific, grounded rationales citing the exact trigger kind, merchant/customer facts used, language match, and compulsion lever.
17. **No post-LLM validation loop / retry**: Frontier LLMs occasionally hallucinate a number, violate a category taboo (`"guaranteed"`, `"cure"`), drop the `"Dr."` prefix for dentists, use pure English for a `["en", "hi"]` merchant, or include multiple CTAs. **Mitigation**: Deterministic post-composition validator (URL check, taboo check, non-empty check, anti-repetition check, dentist `"Dr."` check, action-mode check, internal-jargon check) with automatic targeted repair/fallback.
18. **Surprise mid-test unknown merchant or unknown category**: `testing-brief.md` §14 FAQ states the judge can push a brand-new merchant mid-conversation. **Mitigation**: Zero hardcoded merchant IDs, zero hardcoded category allowlists — derive tone, taboos, benchmarks, offers, and language dynamically from the received JSON context.

---

## 5. Local Environment Audit Summary

Audited read-only on macOS (`darwin/amd64`):

| Category | Status | Exact Details |
|---|---|---|
| **Default `python3`** | Available (`3.15.2`) | `/usr/local/bin/python3` (Homebrew `python@3.15`), `pip 26.2.2`, `venv` + `sqlite3` + `asyncio` stdlib OK. **Clean environment**: only `certifi`, `pip`, `setuptools` installed — **create a project `.venv` and install FastAPI, Uvicorn, Pydantic, HTTPX, Pytest, etc.** |
| **System `/usr/bin/python3`** | Available (`3.9.6`) | Has `Flask 3.1.3`, `httpx 0.28.1`, `openai 2.48.0`, `pydantic 2.13.4`, `anyio 4.12.1`, `requests 2.32.5`, `numpy 2.0.2`. Too old for modern `X \| None` syntax without future annotations — prefer Python `3.15.2` `.venv`. |
| **Node.js / JS** | Available (`v26.13.0`) | `node v26.13.0` (nvm), `npm 11.20.0`, `pnpm 11.28.9`, Homebrew `node@24` & `yarn`. |
| **Go** | Available (`go1.27.4`) | `darwin/amd64`. |
| **Docker** | CLI only (`29.8.2`) | OrbStack socket (`/Users/akshat/.orbstack/run/docker.sock`) **not running**. Still provide a production `Dockerfile` for cloud deployment. |
| **Git / GitHub / Brew** | Available | `git`, `gh 2.104.0`, `brew` (`/usr/local/bin/brew`), `curl`, `ssh`. |
| **Deploy / Tunnel CLIs** | **None installed** | `fly`/`flyctl`, `railway`, `render`, `vercel`, `gcloud`, `aws`, `cloudflared`, `ngrok`, `tailscale`, `heroku` are all `NOT FOUND`. Can install `cloudflared`/`ngrok`/`flyctl` via `brew` or deploy via Git + Render/Fly/Railway configs. |
| **LLM / Cloud Env Vars** | **None set** | Only `ANTIGRAVITY_GEMINI_DIR` matched the name scan. **Zero** provider API keys (`OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`, `GOOGLE_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, `DEEPSEEK_API_KEY`, etc.) are currently exported in the shell. |

### Key Architectural Implications from Environment Audit
1. **Use Python 3.15.2 + dedicated project `.venv`** (`/Users/akshat/.gemini/antigravity/scratch/vera-ai-engine/.venv`) installing `fastapi`, `uvicorn[standard]`, `httpx`, `pydantic`, `pytest`, `pytest-asyncio` (plus verify wheel compatibility on Python 3.15; keep direct async `httpx` clients for LLM APIs so we don't depend on fragile provider SDK builds!).
2. **Multi-provider LLM Adapter + Full Offline Hybrid Fallback**: Support `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, `GEMINI_API_KEY`/`GOOGLE_API_KEY`, `DEEPSEEK_API_KEY`, `GROQ_API_KEY`, `OPENROUTER_API_KEY`, and `OLLAMA_URL` seamlessly via async `httpx`, **and** build a super-strong deterministic/template-synthesizing fallback engine so the server runs, passes every contract test, and achieves high rubric scores even with **zero** API keys configured (and seamlessly guards against live LLM timeouts or rate limits!).
3. **Deployment Readiness**: Ship `Dockerfile`, `render.yaml`, `fly.toml`, `Procfile`, and a quickstart tunnel guide (`brew install cloudflared` -> `cloudflared tunnel --url http://localhost:8080`) so getting a public HTTPS URL takes < 60 seconds.
