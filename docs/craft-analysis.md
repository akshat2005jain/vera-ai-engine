# Vera AI Challenge — Messaging Craft & Dataset Intelligence Report

> **Owner**: `craft-researcher`  
> **Scope**: Complete dataset JSON schema anatomy, messaging craft synthesis across `engagement-design.md`, `engagement-research.md`, `challenge-brief.md`, `examples/case-studies.md`, `examples/api-call-examples.md`, and `judge_simulator.py`, plus decision/signal-selection, multi-turn reply playbooks, and zero-overfitting generalization blueprints.

---

## Table of Contents

1. [JSON Schema Anatomy & Dataset Intelligence](#1-json-schema-anatomy--dataset-intelligence)
2. [Rubric & Case-Study Craft Synthesis (9–10/10 vs Anti-Patterns)](#2-rubric--case-study-craft-synthesis-91010-vs-anti-patterns)
3. [Decision & Signal-Selection Blueprint (`POST /v1/tick`)](#3-decision--signal-selection-blueprint-post-v1tick)
4. [Multi-Turn Reply Craft Blueprint (`POST /v1/reply` & Top-10 Replay Test)](#4-multi-turn-reply-craft-blueprint-post-v1reply--top-10-replay-test)
5. [Zero-Overfitting Generalization Strategy (Unseen Judge Injections)](#5-zero-overfitting-generalization-strategy-unseen-judge-injections)
6. [Post-LLM Deterministic Quality & Grounding Guardrails](#6-post-llm-deterministic-quality--grounding-guardrails)

---

## 1. JSON Schema Anatomy & Dataset Intelligence

Every outbound message is composed from **4 context layers**: `CategoryContext`, `MerchantContext`, `TriggerContext`, and optional `CustomerContext` (present only when `trigger.scope == "customer"`).

### 1.1 `CategoryContext` (`dataset/categories/{slug}.json`, 5 categories)

All 5 seed categories (`dentists`, `gyms`, `salons`, `pharmacies`, `restaurants`) follow a consistent top-level structure with **vertical-specific keys inside `peer_stats` and optional metadata inside `digest[]`**:

| Field | Type | Values / Structure & Nuances |
|---|---|---|
| `slug` | `str` | `"dentists"`, `"gyms"`, `"salons"`, `"pharmacies"`, `"restaurants"` (unseen verticals possible in Phase 3) |
| `display_name` | `str` | Human-readable vertical title (e.g., `"Dentists"`, `"Gyms & Fitness"`) |
| `voice` | `dict` | See sub-fields below |
| `voice.tone` | `str` | Seed values: `peer_clinical`, `energetic_disciplined`, `warm_practical`, `trustworthy_precise`, `warm_busy_practical` |
| `voice.register` | `str` | Seed values: `respectful_collegial`, `coach_to_member`, `approachable_expert`, `neighbourhood_pharmacist`, `fellow_operator` |
| `voice.code_mix` | `str` | Seed values: `hindi_english_natural`, `english_primary_some_hindi` |
| `voice.vocab_allowed` | `list[str]` | Domain vocabulary to weave in naturally (e.g., `fluoride varnish`, `caries`, `IOPA`, `covers`, `AOV`, `balayage`, `schedule H`, `sub-potency`/`molecule`, `EMOM`, `HIIT`) |
| `voice.vocab_taboo` *(alias: `taboos`)* | `list[str]` | **Schema drift alert**: Category JSONs & `api-call-examples.md` use `vocab_taboo`; `challenge-testing-brief.md §3.1` uses `taboos`. Always read `voice.get("vocab_taboo") or voice.get("taboos") or []`. Note some entries include parenthetical caveats (e.g., `"FDA-approved (use only when actually applicable)"`, `"best price (without supporting data)"`). |
| `voice.salutation_examples` | `list[str]` | E.g. `["Dr. {first_name}", "Doc"]`, `["Hi {first_name}", "{salon_name} team"]`, `["Hi {pharmacist_name}", "{pharmacy_name} team"]`, `["Hi {chef_or_owner_first_name}", "{restaurant_name} team"]`, `["Hi {first_name}", "{gym_name} team", "Coach"]` |
| `voice.tone_examples` | `list[str]` | 2–3 gold-standard cadence/style exemplars for the vertical |
| `offer_catalog[]` | `list[dict]` | Each item: `id`, `title`, `value` (`str` — numeric string like `"299"`, `"0"`, `"20%"`, or symbolic `"BOGO"`, `"free_delivery"`, `"free_addon"`), `audience` (`all`, `new_user`, `repeat_user`, `senior`), `type` (`service_at_price`, `free_service`, `free_addon`, `free_trial`, `membership`, `bogo`, `percentage_discount`). **Rule**: Service+price patterns strongly preferred over generic `%` discounts except where category norms explicitly use `%` (e.g., pharmacy `Senior Citizen 15% OFF`). |
| `peer_stats` | `dict` | Common keys across all 5: `scope`, `avg_rating`, `avg_review_count` *(alias: `avg_reviews` in briefs!)*, `avg_views_30d`, `avg_calls_30d`, `avg_directions_30d`, `avg_ctr`, `avg_photos`, `avg_post_freq_days`. **Vertical-specific keys**: dentists=`retention_6mo_pct` (`0.42`); salons=`retention_3mo_pct` (`0.55`); restaurants=`retention_30d_pct` (`0.18`); gyms=`monthly_churn_pct` (`0.08`), `trial_to_paid_pct` (`0.32`); pharmacies=`delivery_share_pct` (`0.35`), `repeat_customer_pct` (`0.62`). |
| `digest[]` | `list[dict]` | 5 items per category. Common keys: `id`, `kind` (`alert`, `cde`, `compete`, `compliance`, `research`, `seasonal`, `supply`, `tech`, `trend`), `title`, `source`, `summary`, `actionable`. Optional keys: `trial_n` (`int`), `patient_segment` (`str`), `date` (`str` ISO date or datetime), `credits` (`int`). **Note**: Phase 3 pushes updated `category` `version: 2+` with 5 *new* digest items — always detect newly added digest IDs! |
| `patient_content_library[]` | `list[dict]` | Patient/customer-reading-level reshareable content (2–3 items/category): `id`, `title`, `channel` (`"whatsapp"`), `length_seconds` (`int`), `body`. Powers reciprocity follow-ons ("Want me to draft a 60-sec WhatsApp you can share with patients?"). |
| `seasonal_beats[]` | `list[dict]` | 4–5 items: `month_range` (e.g., `"Nov-Feb"`, `"Apr-Jun"`, `"Feb 14"`), `note` (quantified seasonal behavior & strategic guidance). |
| `trend_signals[]` | `list[dict]` | 4–5 items: `query`, `delta_yoy` (`float`, e.g. `0.62` = +62%), `segment_age` (e.g. `"28-45"`, `"parents_25-40"`, `"office_25-45"`, `"all"`), `skew` (`balanced`, `female`, `male`). |
| `regulatory_authorities` | `list[str]` | Vertical regulators (e.g., `DCI`, `IDA`, `CDSCO`, `State FDA`, `DCGI`, `FSSAI`, `GST Council`, `FDA India`). |
| `professional_journals` | `list[str]` | Trusted trade/clinical publications (`JIDA`, `Salon India`, `Pharmabiz`, `FoodService India`, etc.). |

---

### 1.2 `MerchantContext` (`merchants_seed.json`, 10 seeds → 50 expanded)

| Field | Type | Values / Structure & Nuances |
|---|---|---|
| `merchant_id` | `str` | Pattern: `m_NNN_{owner}_{cat}_{city}` |
| `category_slug` | `str` | Join key to `CategoryContext.slug` |
| `identity` | `dict` | `name`, `city`, `locality`, `place_id`, `verified` (`bool`), `languages` (`list[str]` ISO-2: `en`, `hi`, `mr`, `ta`, `te`, `kn`), `owner_first_name`, `established_year` (`int`). **CRITICAL BUG TRAP**: Seed dentists store `"owner_first_name": "Meera"` / `"Bharat"` (no `"Dr."`), while `generate_dataset.py` stores `"owner_first_name": "Dr. Asha"`, `"Dr. Vikram"` (WITH `"Dr."`). Always strip any leading `"Dr."`/`"Dr "` before applying `"Dr. {name}"` so you NEVER emit `"Dr. Dr. Asha"`. |
| `subscription` | `dict` | `status` (`active`, `expired`, `trial`), `plan` (`Basic`, `Pro`, `Trial`), `days_remaining` (`int`, optional when expired), `days_since_expiry` (`int | None`, present when expired), `renewed_at` (`str`, optional). |
| `performance` | `dict` | `window_days` (`30`), `views`, `calls`, `directions`, `ctr` (`float`, e.g. `0.021` = 2.1%), `leads`, `delta_7d`: `{views_pct, calls_pct, ctr_pct?}` (`ctr_pct` is optional — omitted on some seeds and all generated merchants!). |
| `offers[]` | `list[dict]` | `id`, `title`, `status` (`active`, `expired`), `started` (`str`, optional), `ended` (`str`, optional). **Empty `[]` on 3 seed merchants (`m_002`, `m_004`, `m_010`) and ALL 40 generated merchants!** Never claim a `CategoryContext.offer_catalog` item is already active on a merchant unless it appears in `merchant.offers` with `status == "active"`. |
| `conversation_history[]` | `list[dict]` | `ts`, `from` (`vera`, `merchant`), `body`, `engagement` (`merchant_replied`, `merchant_no_reply`, `intent_action`, `intent_planning`, `intent_question`). Empty `[]` on generated merchants and `m_007`, `m_010`. **High-leverage**: Contains live threads (`m_001` asked for whitening/aligners; `m_006` asked about corporate thali; `m_008` asked about kids yoga; `m_009` asked for recall list; `m_002` & `m_004` ignored past expiry/renewal nudges). |
| `customer_aggregate` | `dict` | Polymorphic per vertical: `total_unique_ytd` (universal except gyms), `lapsed_180d_plus`, `lapsed_90d_plus`, `retention_6mo_pct`, `retention_3mo_pct`, `high_risk_adult_count` (`m_001`: 124), `delivery_orders_30d`, `dine_in_orders_30d`, `delivery_share_pct`, `repeat_customer_pct`, `total_active_members` (gyms), `monthly_churn_pct`, `trial_to_paid_pct`, `chronic_rx_count` (pharmacies). Generated merchants ONLY have `total_unique_ytd`. |
| `signals` | `list[str]` | Derived internal flags (32 unique values across seeds), some parameterized with `:value` (`stale_posts:22d`, `renewal_due_soon:12d`, `dormant_with_vera_14d`, `dormant_with_vera_38d`). **NEVER print raw snake_case signal tokens in messages** (`-1` internal jargon penalty!). Empty `[]` on generated merchants → compute derived signals dynamically from `performance` vs `peer_stats`, `verified`, `subscription`, and `offers`! |
| `review_themes[]` | `list[dict]` | `theme`, `sentiment` (`pos`, `neg`), `occurrences_30d` (`int`), `common_quote` (`str`, optional). Gold mine for merchant specificity (e.g., `Priya is the best for balayage`, `had to wait 30 min on Sunday afternoon`, `delivery_late`). Empty `[]` on generated merchants. |

---

### 1.3 `CustomerContext` (`customers_seed.json`, 15 seeds → 200 expanded)

Only populated when `trigger.scope == "customer"`.

| Field | Type | Values / Structure & Nuances |
|---|---|---|
| `customer_id`, `merchant_id` | `str` | Foreign key to merchant (`c_NNN_{name}_for_{mid}`) |
| `identity` | `dict` | `name`, `phone_redacted` (`"<phone>"` or `null`!), `language_pref` (inconsistent formats: `en`, `english`, `hi`, `hi-en mix`, `kn-en mix`, `ta-en mix`, `te-en mix` — normalize!), `age_band` (`20-25`..`65-75`, `child_7-12`, `child_under_12`, `unknown`), `senior_citizen` (`bool`, optional). **Proxy-recipient trap**: Child names encode parents (`"Aanya (parent: Sneha)"`, `"Karthik (parent: Sumitra)"`), and seniors may use `"channel": "whatsapp_via_son"`. Always address the actual phone holder appropriately! |
| `relationship` | `dict` | `first_visit`, `last_visit`, `visits_total`, `services_received` (`list[str]`, may contain `"..."` truncation marker!), `lifetime_value` (`int` INR). Optional vertical keys: `favourite_dish` (restaurants), `chronic_conditions` (pharmacies). |
| `state` | `str` | Enum: `new`, `active`, `lapsed_soft` (3–6mo), `lapsed_hard` (6mo+), `churned` (12mo+) |
| `preferences` | `dict` | `channel` (`whatsapp`, `whatsapp_via_parent`, `whatsapp_via_son`, `none_recorded`), `reminder_opt_in` (`bool`), `preferred_slots` (optional, e.g., `weekday_evening`, `saturday_afternoon`, `morning_delivery`). Optional rich keys: `preferred_stylist` (`"Priya"`), `wedding_date`, `office_nearby`, `family_size`, `training_focus`, `health_focus`, `delivery_address` (`"saved"`), `household_size`. |
| `consent` | `dict` | `opted_in_at` (`str | null`), `scope` (`list[str]`, 17 observed values such as `recall_reminders`, `appointment_reminders`, `treatment_followup`, `bridal_package_followup`, `promotional_offers`, `winback_offers`, `refill_reminders`, `delivery_notifications`, `recall_alerts`, `kids_program_updates`, etc.). **Hard Suppression Seed**: `c_015_anonymous_for_m010` has `phone_redacted: null`, `channel: "none_recorded"`, `reminder_opt_in: false`, `opted_in_at: null`, `scope: []`. |

---

### 1.4 `TriggerContext` (`triggers_seed.json`, 25 seeds → 100 expanded)

| Field | Type | Values / Structure & Nuances |
|---|---|---|
| `id` | `str` | Unique trigger ID (`trg_NNN_...`) |
| `scope` | `str` | `"merchant"` \| `"customer"` |
| `kind` | `str` | **26 unique kinds** in expanded dataset (see §1.5) |
| `source` | `str` | `"external"` \| `"internal"` |
| `merchant_id` | `str` | Always populated (note `challenge-brief.md` mentions `payload.merchant_id` in prose, but actual JSON puts `merchant_id` at top level — read `trigger.get("merchant_id") or trigger.get("payload", {}).get("merchant_id")` defensively!) |
| `customer_id` | `str \| null` | Populated iff `scope == "customer"` |
| `payload` | `dict` | Kind-specific structured data. **Cross-reference join keys to `category.digest[]`**: `top_item_id` (`trg_001`, `trg_002`), `digest_item_id` (`trg_022`), `alert_id` (`trg_018`), or inline `top_item` (`challenge-brief.md`). **Generated triggers (75 of 100)** have `{"placeholder": true, "metric_or_topic": "<kind>"}`! |
| `urgency` | `int` | `1` (low/cadence) to `5` (critical safety/recall, e.g., `trg_018_supply_atorvastatin_recall`) |
| `suppression_key` | `str` | Dedup key (e.g., `research:dentists:2026-W17`, `recall:c_001_priya_for_m001:6mo`) |
| `expires_at` | `str` | ISO-8601 UTC or IST (`+05:30`) timestamp — always parse timezone-aware and suppress if `expires_at <= now`! |

---

### 1.5 What `generate_dataset.py` Generates & Critical Anomalies

Using fixed `SEED = 20260426`, `generate_dataset.py` deterministically expands the seeds into:
- **5** `categories/*.json` (copied verbatim)
- **50** `merchants/*.json` (10 seeds + 40 generated, 10 per category across 10 Indian cities × 10 localities)
- **200** `customers/*.json` (15 seeds + 185 generated, ~4 per merchant)
- **100** `triggers/*.json` (25 rich seeds + 75 placeholder triggers across 15 kinds × 5 each)
- **30** canonical test pairs in `test_pairs.json` (sorted alphabetically by `kind`, taking up to 2 triggers per kind until 30 pairs are filled — covering `active_planning_intent` through `regulation_change`, meaning the final 6 alphabetically-later kinds `renewal_due`, `research_digest`, `review_theme_emerged`, `seasonal_perf_dip`, `supply_alert`, `trial_followup`, `wedding_package_followup`, `winback_eligible` are NOT in the 30 pairs, though they ARE in `triggers_seed.json` and tested in `judge_simulator.py` / live Phase 2!).

#### Exact 30 Canonical Test Pairs (`test_pairs.json`) & Trap Audit

| Test ID | Trigger ID | Kind | Scope | Cat | Seed? | Critical Trap / Handling Note |
|---|---|---|---|---|---|---|
| T01 | `trg_013_corporate_thali_planning` | `active_planning_intent` | merchant | restaurants | Yes | Case Study 6 anchor — deliver full tiered corporate thali draft, do NOT fabricate building names! |
| T02 | `trg_016_kids_yoga_program_drafting` | `active_planning_intent` | merchant | gyms | Yes | Direct continuation of Padma's kids yoga ask; note Vera's last msg in `conversation_history` already suggested 4-week/₹2,499 — advance, don't repeat! |
| T03 | `trg_076_appointment_tomorrow_...` | `appointment_tomorrow` | customer | salons | No (placeholder) | `c_state=lapsed_hard`, `c_scope=['promotional_offers']`, no slot time in payload — do NOT invent an appointment time! |
| T04 | `trg_077_appointment_tomorrow_...` | `appointment_tomorrow` | customer | salons | No (placeholder) | Merchant `sub=expired`, `c_scope=['promotional_offers']`, no slot time in payload — handle cautiously / check merchant active status. |
| T05 | `trg_020_summer_demand_shift` | `category_seasonal` | merchant | pharmacies | Yes | Rich payload (`ORS +40%`, `sunscreen +38%`, `antifungal +45%`, `cold/cough -60%`) + counter-visibility shelf action. |
| T06 | `trg_022_cde_webinar_dentists` | `cde_opportunity` | merchant | dentists | Yes | Join `digest_item_id: d_2026W17_ida_webinar` (`May 2, 7pm, 2 credits, Dr. R. Mehta, Primescan 2 / Trios 5, free for IDA`). |
| T07 | `trg_019_chronic_refill_grandfather` | `chronic_refill_due` | customer | pharmacies | Yes | Case Study 10 anchor — `whatsapp_via_son`, `hi`, `senior_citizen`, 3 molecules, runs out Apr 28, free delivery >₹499, senior 15% off. Do NOT invent total price or phone number! |
| T08 | `trg_081_chronic_refill_due_...` | `chronic_refill_due` | customer | **dentists** | No (placeholder) | **CATEGORY MISMATCH TRAP**: `chronic_refill_due` randomly generated onto an expired dentist with a `new` customer (`promotional_offers` only). Suppress! |
| T09 | `trg_023_competitor_opened_dentist` | `competitor_opened` | merchant | dentists | Yes | `Smile Studio`, 1.3km away, `Dental Cleaning @ ₹199` vs Dr. Meera's `₹299`. Don't advise price war — differentiate via reviews/trust/value-add! |
| T10 | `trg_056_competitor_opened_...` | `competitor_opened` | merchant | restaurants | No (placeholder) | Placeholder payload on `m_006` Mylari — NEVER invent a competitor name/distance! Ground on Mylari's strong rating/thali volume & local visibility defense, or suppress if ungrounded. |
| T11 | `trg_008_curious_ask_studio11` | `curious_ask_due` | merchant | salons | Yes | Case Study 4 anchor — beat CS4's 44/50 by anchoring with `calls +20% w/w` + `"Is it balayage or hair spa?"` from her reviews/offers! |
| T12 | `trg_096_curious_ask_due_...` | `curious_ask_due` | merchant | restaurants | No (placeholder) | `m_006` Mylari — anchor on 12,400 views, 145 leads, active Weekday Lunch Thali ₹149, `thali_quality` (22 pos reviews). |
| T13 | `trg_015_winback_rashmi` | `customer_lapsed_hard` | customer | gyms | Yes | Case Study 8 anchor — 57 days lapsed, `weight_loss`, `weekday_evening`, no-shame tone, leverage real active offer (`3 FREE Trial Classes`, NOT unverified HIIT class unless in context!). |
| T14 | `trg_071_customer_lapsed_soft_...` | `customer_lapsed_soft` | customer | dentists | No (placeholder) | `owner_first_name: "Dr. Asha"` (watch double-Dr. bug!), customer `state=churned`, `services_received: []`, merchant `offers: []`. |
| T15 | `trg_072_customer_lapsed_soft_...` | `customer_lapsed_soft` | customer | pharmacies | No (placeholder) | Customer `state=active` (conflicts with `lapsed_soft` trigger!), `last_visit: 2026-04-01`. Adapt tone warmly without falsely claiming they lapsed! |
| T16 | `trg_025_dormancy_glamour` | `dormant_with_vera` | merchant | salons | Yes | `m_004` Glamour Lounge: expired 38d, calls -30%, previously ignored expiry msg — lead with zero-pressure value/winback insight, not billing nag! |
| T17 | `trg_046_dormant_with_vera_...` | `dormant_with_vera` | merchant | restaurants | No (placeholder) | Generated merchant `m_029` (active Pro, empty history) — re-engage using actual `performance` vs `peer_stats` + top `digest` / `seasonal_beats`. |
| T18 | `trg_006_festival_diwali` | `festival_upcoming` | merchant | salons | Yes | **HORIZON TRAP**: `days_until: 188`, `urgency: 1` (April 26 for Oct 31 Diwali!). In live ticks: suppress or deprioritize; if forced to compose, tie to *current* Apr–May mini-bridal window in `salons.digest` rather than absurdly claiming "Diwali is right around the corner"! |
| T19 | `trg_061_festival_upcoming_...` | `festival_upcoming` | merchant | gyms | No (placeholder) | Placeholder payload on `m_037` Pooja Gym — do NOT invent a festival name! Use `gyms.seasonal_beats` for the current month (`now`) or suppress. |
| T20 | `trg_021_unverified_gbp_sunrise` | `gbp_unverified` | merchant | pharmacies | Yes | `m_010` Sunrise Medicos: `verified: false`, `postcard_or_phone_call`, `+30%` uplift, 720 views vs 1,400 peer avg! |
| T21 | `trg_010_ipl_match_delhi` | `ipl_match_today` | merchant | restaurants | Yes | Case Study 5 anchor — `DC vs MI`, `Arun Jaitley Stadium`, `7:30pm`, `is_weeknight: false` + `restaurants.digest` (`-12%` Sat covers) → **contrarian** delivery-only BOGO recommendation! |
| T22 | `trg_012_milestone_mylari` | `milestone_reached` | merchant | restaurants | Yes | `145` reviews approaching `150` (`is_imminent: true`, just 5 away!) + celebrate `thali_quality` (22 pos mentions). |
| T23 | `trg_041_milestone_reached_...` | `milestone_reached` | merchant | restaurants | No (placeholder) | Placeholder payload — anchor on real `performance` milestone (e.g., views/calls vs `peer_stats`), never invent review count! |
| T24 | `trg_004_perf_dip_bharat` | `perf_dip` | merchant | dentists | Yes | `calls -50%` (4 vs 12 baseline), `views -22%`, `unverified_gbp`, `no_active_offers`, renewal in 12d — diagnose root causes (`unverified GBP` + no offer) cleanly! |
| T25 | `trg_031_perf_dip_...` | `perf_dip` | merchant | salons | No (placeholder) | Generated merchant `m_023` (`sub=expired`) — use exact `performance.delta_7d` numbers from `m_023`, never invent numbers! |
| T26 | `trg_024_perf_spike_zen` | `perf_spike` | merchant | gyms | Yes | `calls +15%` (vs 18 baseline), `likely_driver: kids_yoga_post`, `ctr 6.2%` vs `4.5%` peer avg — reinforce momentum & suggest doubling down! |
| T27 | `trg_036_perf_spike_...` | `perf_spike` | merchant | pharmacies | No (placeholder) | `m_010` Sunrise Medicos (`views +2%`, `calls +5%`, `unverified_gbp`) — use exact small positive deltas truthfully without exaggerating! |
| T28 | `trg_003_recall_due_priya` | `recall_due` | customer | dentists | Yes | Case Study 2 anchor — `hi-en mix`, `weekday_evening`, 2 concrete slots (`Wed 5 Nov, 6pm` / `Thu 6 Nov, 5pm`), active offer `Dental Cleaning @ ₹299`. (Note: do NOT invent "complimentary fluoride" unless in merchant offers!) |
| T29 | `trg_066_recall_due_...` | `recall_due` | customer | **gyms** | No (placeholder) | **CATEGORY MISMATCH / PLACEHOLDER TRAP**: `recall_due` on `m_008` Zen Yoga with `promotional_offers` consent only — suppress or reframe strictly as gentle check-in ONLY if consent allows (safer: suppress on consent-scope/vertical mismatch in ticks!). |
| T30 | `trg_002_compliance_dci_radiograph` | `regulation_change` | merchant | dentists | Yes | Join `top_item_id: d_2026W17_dci_radiograph` — DCI circular `2026-11-04`, effective `2026-12-15`, IOPA max `1.5 → 1.0 mSv`, E-speed/RVG pass vs D-speed fails! |

#### Additional Dataset Anomalies Discovered Across All 100 Triggers
1. **7 Category-vs-Trigger Mismatches** in expanded data: `chronic_refill_due` on dentists (`trg_081`), gyms (`trg_082`, `trg_083`), restaurants (`trg_084`, `trg_085`); `recall_due` on gyms (`trg_066`, `trg_069`).
2. **4 Non-Opted-In Customer Triggers** in expanded data: `trg_070`, `trg_079`, `trg_085`, `trg_089` all target customers with `preferences.reminder_opt_in == false` (even though `consent.scope` has `["promotional_offers"]`). Plus seed `c_015` has `reminder_opt_in: false`, `phone_redacted: null`, `consent.scope: []`.
3. **26 Trigger Kinds Across Dataset**: `active_planning_intent`, `appointment_tomorrow`, `category_seasonal`, `cde_opportunity`, `chronic_refill_due`, `competitor_opened`, `curious_ask_due`, `customer_lapsed_hard`, `customer_lapsed_soft`, `dormant_with_vera`, `festival_upcoming`, `gbp_unverified`, `ipl_match_today`, `milestone_reached`, `perf_dip`, `perf_spike`, `recall_due`, `regulation_change`, `renewal_due`, `research_digest`, `review_theme_emerged`, `seasonal_perf_dip`, `supply_alert`, `trial_followup`, `wedding_package_followup`, `winback_eligible`.

---

## 2. Rubric & Case-Study Craft Synthesis (9–10/10 vs Anti-Patterns)

### 2.1 Alignment of Rubric Dimensions & Hard Penalties

Across `challenge-brief.md §8`, `examples/case-studies.md`, `examples/api-call-examples.md`, and `judge_simulator.py`, every outbound action is scored **0–10 across 5 dimensions (max 50)** plus **Phase 3 adaptation bonus (max +5/dim)**, **Phase 4 Top-10 replay (max +30)**, and **hard penalties**:

| Dimension | `judge_simulator.py` Key | What Earns **9–10/10** | What Drops Score to **≤6/10** |
|---|---|---|---|
| **1. Specificity** | `specificity` | Concrete, verifiable numbers from context (counts, %, ₹ prices, deltas vs peer median, exact dates/times, batch numbers), **explicit source citation** (`JIDA Oct 2026 p.14`, `DCI circular 2026-11-04`, `CDSCO alert Apr 2026`) on research/compliance/supply messages. | Generic claims ("increase your sales", "boost visibility"), `% off` when `service @ ₹price` exists, missing citation on clinical/compliance claims (**caps score at 7!**), vague time anchors. |
| **2. Category Fit** | `category_fit` | Exact `voice.tone` + `voice.register` + `voice.code_mix`, 1–3 natural `vocab_allowed` terms, **zero** `vocab_taboo` terms, proper salutation (`Dr.` for dentists; respectful `Namaste` for senior/pharmacy families), proper merchant-vs-customer register shift within the vertical. | Hype/promo tone for clinical/regulated verticals (`AMAZING DEAL!`), using any `vocab_taboo` phrase, missing `Dr.` prefix for dentists, dumping clinical jargon (`IOPA`, `caries`) on a patient, guilt-tripping gym customers. |
| **3. Merchant Fit** *(+ Customer Fit)* | `merchant_fit` | Owner first name (`Dr. Meera`, `Lakshmi`, `Suresh`, `Karthik`, `Ramesh`), business name & locality, merchant's actual KPIs/offers/review themes/customer aggregates/conversation history. On `scope=customer`: honors `language_pref` (`hi-en mix`, `ta-en mix`, `hi`), `preferred_slots`, `preferred_stylist`, `favourite_dish`, and proxy recipients (`parent:`, `whatsapp_via_son`). | Generic `"Hi"` without owner name (**-1 pt**), treating all customers with identical pure-English templates (**-2 pts**), ignoring existing active offers or active conversation thread, inventing data not in merchant JSON. |
| **4. Decision Quality / Trigger Relevance** | `decision_quality` *(fallback: `trigger_relevance`)* | Clear *"why right now"* tied directly to trigger payload; **adds domain judgment beyond templating** (e.g., contrarian Saturday IPL advice, seasonal dip reframe, value-first rescue instead of cold renewal nag); right send-vs-suppress choice; `rationale` matches `body` 100%. | Generic profile nudge disconnected from trigger; blindly echoing trigger when category digest/season calls for a contrarian pivot; messaging expired/duplicate/unconsented triggers; rationale contradicting message body. |
| **5. Engagement Compulsion** | `engagement_compulsion` | Combines 2–3 behavioral levers (specificity, loss aversion, social proof, effort externalization, curiosity, reciprocity, asking the merchant), **single primary CTA placed in the final sentence**, low-friction commitment (`"Reply YES — takes 5 min"`, `"no commitment, no auto-charge"`). | Long preambles (`"I hope you are doing well"`), buried CTA, multiple competing CTAs (`"Reply 1 for X, 2 for Y, 3 for Z"` on non-booking msgs), high-friction asks ("fill this form"), re-introducing Vera mid-thread. |

#### Hard Penalties & Cross-Document Gotchas
1. **Fabrication / Hallucination**: `-2` in `judge_simulator.py` AND **caps score at 5/dimension** in `case-studies.md`! **CRITICAL LESSON FROM THE CASE STUDIES THEMSELVES**: Even the official case studies lost points or carried warnings where they stepped outside JSON:
   - *Case Study 3* (Kavya): Lost 1 pt for assuming a `"30-day skin-prep program @ ₹2,499"` existed in Studio11's offers (it is NOT in `m_003.offers` or `salons.offer_catalog`!).
   - *Case Study 6* (Mylari): Flagged for naming `"Embassy Tech, RMZ Eco, Sigma Soft"` (not in `m_006` JSON!).
   - *Case Study 8* (Rashmi): Referenced a `"Tue/Thu evening HIIT class"` and `"First Month @ ₹499"` — whereas `m_007.offers` only has `"3 FREE Trial Classes"`!
   - *Case Study 9* (Apollo): Said `"22 of your chronic-Rx customers"` — whereas `m_009` only gives `chronic_rx_count: 240`!
   - *Case Study 10* (Mr. Sharma): Invented `"₹1,420 (₹240 saved)"` and phone `"9876543210"` — neither is in JSON!
   - **OUR STRICT RULE**: Ground **100%** of numbers, prices, offers, slots, batch IDs, quotes, and citations in the received JSON (or exact arithmetic on JSON values, e.g., `150 - 145 = 5 reviews away`). If a specific count/price isn't in JSON, phrase truthfully (`"across your 240 chronic-Rx customers"`, `"your regular monthly pack with 15% senior discount + free delivery over ₹499"`).
2. **URLs in Message Body**: `challenge-brief.md §5.4` says URLs are allowed, **BUT `api-call-examples.md F.4` imposes `-3` per URL / hard Meta fail!** **SAFE RULE: ZERO URLs (`http://`, `https://`, `www.`) in any message body.**
3. **Internal Jargon Leakage**: `-1` penalty in `judge_simulator.py`. Never emit raw enum/schema keys (`lapsed_soft`, `ctr_below_peer_median`, `stale_posts:22d`, `merchant_on_behalf`, `MerchantContext`, `d_2026W17_*`, `trg_*`).
4. **Anti-Repetition**: `-2` per verbatim repeat in the same `conversation_id`.
5. **Plagiarism Check**: `case-studies.md` explicitly warns the judge runs a similarity check against the 10 case studies and penalizes near-duplicates. Never copy case-study phrasing verbatim; internalize the *structural levers* and generate original wording.
6. **Malformed Action / Empty Body**: `-2` penalty and scored `0`.
7. **Timeouts (>30s; target <10s)**: `-1` per timeout; action dropped.
8. **Healthz Failures (3× consecutive)**: `-10` and disqualified.

---

### 2.2 The 8 Compulsion Levers — When to Deploy Each

| Lever | Mechanism | Best Trigger Families | Concrete Grounded Pattern |
|---|---|---|---|
| **1. Specificity / Verifiability** | Anchors trust with checkable numbers/sources | **ALL** (mandatory baseline) | `"2,100-patient trial (38% lower recurrence) — JIDA Oct 2026, p.14"` |
| **2. Loss Aversion** | Highlights avoidable loss or closing window | `perf_dip`, `regulation_change`, `supply_alert`, `ipl_match_today`, `competitor_opened`, `gbp_unverified` | `"Saturday IPL shifts dine-in covers -12%"`, `"₹50,000+ H1 audit penalty"`, `"calls down 50% this week"` |
| **3. Social Proof / Peer Anchor** | Benchmarks against local category peers | `perf_dip`, `gbp_unverified`, `research_digest`, `dormant_with_vera`, `winback_eligible` | `"Your CTR is 2.1% vs 3.0% metro solo-practice avg"`, `"Salons adding 'walk-in available' see +23% calls"` |
| **4. Effort Externalization** | Bot absorbs the work; merchant just approves | `active_planning_intent`, `curious_ask_due`, `research_digest`, `supply_alert`, `review_theme_emerged` | `"I've drafted a starter version below — just say edit or go"`, `"Live in 5 min"` |
| **5. Curiosity Gap** | Teases an actionable insight worth seeing | `research_digest`, `competitor_opened`, `perf_spike`, `category_seasonal` | `"2-min abstract relevant to your 124 high-risk adults — want the takeaway?"` |
| **6. Reciprocity** | Gives concrete value *before* asking anything | `dormant_with_vera`, `winback_eligible`, `seasonal_perf_dip`, `curious_ask_due` | Reassuring Karthik that `-30%` views is normal Apr–Jun lull (saves wasted ad spend) before pitching retention challenge |
| **7. Asking the Merchant** | Invites operator expertise (underused in prod Vera!) | `curious_ask_due`, `perf_spike`, `milestone_reached` | `"Calls are up 20% this week — is it balayage or hair spa driving the rush? Tell me in 1 line and I'll turn it into a GBP post"` |
| **8. Single Binary Commitment** | Zero cognitive friction at the finish line | All action/booking/confirm triggers | `"Reply YES to draft"`, `"Reply CONFIRM to dispatch"`, `"Reply 1 for Wed, 2 for Thu, or suggest a time"` (booking only) |

---

### 2.3 Lessons from `engagement-design.md` & `engagement-research.md`

- **Portfolio Diversity Drives Frequency**: Functional nudges ("fix your profile", "renew subscription") only occur a few times/month. Reaching 3–5×/week engagement requires curiosity-driven (`curious_ask_due`, `competitor_opened`), knowledge-driven (`research_digest`, `cde_opportunity`, `category_seasonal`), and customer-driven (`recall_due`, `chronic_refill_due`, `trial_followup`) messages using the **same unified composer**.
- **Two Surfaces, One Composer**: Merchant-facing (`send_as="vera"`) and customer-facing (`send_as="merchant_on_behalf"`) share the same 4-context composition pipeline; only the recipient framing, voice softening (no clinical/operator jargon to end-customers), consent check, and attribution change.
- **Historical Prod-Vera Pain Points to Beat** (explicit evaluation differentiators from `challenge-brief.md §3`):
  1. **Auto-reply pollution** (40–70% of prod replies are WA Business away messages) → detect fast, don't burn turns.
  2. **Intent-handoff failures** (merchant says `"Mujhe magicpin judrna hai"` / `"Ok let's do it"`, prod Vera goes back to qualifying) → switch instantaneously to action execution.
  3. **Generic discount copy** (`"Flat 10% off"`) → prefer category `service @ ₹price` / concrete value-add.
  4. **Missing social proof & curious-ask levers** → weave peer benchmarks and merchant-expertise questions naturally.

---

## 3. Decision & Signal-Selection Blueprint (`POST /v1/tick`)

### 3.1 Deterministic Pre-Composition Gate (Send vs. Suppress)

Run these deterministic checks **before** calling any LLM (saves latency within the 30s tick budget and earns Decision Quality points for restraint):

```
For each trigger_id in available_triggers:
  1. HYDRATION CHECK
     - Trigger exists in store? If not → SUPPRESS.
     - Merchant exists & Category exists? If not → SUPPRESS.
     - If trigger.scope == "customer": Customer exists & customer.merchant_id == merchant.merchant_id? If not → SUPPRESS.

  2. EXPIRY & DEDUP CHECK
     - Parse trigger.expires_at (tz-aware) <= parse(tick.now) → SUPPRESS (stale trigger; ALWAYS compare against simulated `tick.now`, never wall-clock time!).
     - Scoped dedup `(merchant_id, customer_id, suppression_key)` already sent in ledger? → SUPPRESS. *(CRITICAL: Never deduplicate globally on `suppression_key` alone — category-wide keys like `research:dentists:2026-W17` or `alert:atorvastatin:2026-04` omit `merchant_id` and apply independently to each merchant!)*
     - Trigger ID already sent? → SUPPRESS.

  3. OPT-OUT & COOLDOWN CHECK
     - Merchant (or customer, if customer-scoped) in hard opt-out / STOP / 30d hostile suppression set? → SUPPRESS.
     - Active conversation with this recipient currently in `wait` backoff (`now < wait_until`)? → SUPPRESS.
     - Active open conversation already running for same `(merchant_id, customer_id, trigger.kind)`? → SUPPRESS.

  4. CUSTOMER CONSENT & REACHABILITY GATE (if scope == "customer")
     - `customer.identity.phone_redacted is None` → SUPPRESS.
     - `customer.preferences.channel == "none_recorded"` → SUPPRESS.
     - `customer.preferences.reminder_opt_in is False` → SUPPRESS.
     - `customer.consent.opted_in_at is None` or `len(customer.consent.scope) == 0` → SUPPRESS.
     - Consent-scope compatibility check (see §3.2): suppress clinical/refill/booking outreach if consent is strictly mismatched on an ungrounded placeholder trigger.

  5. SEMANTIC COHERENCE & GROUNDING GATE
     - Detect obvious cross-vertical placeholder corruption: if `trigger.payload.get("placeholder") is True` AND trigger kind is tightly vertical-bound (e.g., `chronic_refill_due` when category has no pharmacy/medical/Rx signals or customer has no chronic/Rx services) → SUPPRESS.
     - Detect extreme premature horizon on low-urgency event triggers: e.g., `festival_upcoming` with `payload.days_until > 45` and `urgency <= 1` when other actionable triggers exist (or in multi-trigger ticks) → SUPPRESS or defer unless explicitly standalone and reframable to current-month seasonal beat.

  6. RANKING & TICK BUDGET CAP
     - Score remaining candidates: `priority = urgency * 10 + recency_injection_bonus + active_intent_bonus + seed_richness_bonus`.
     - Enforce **max 1 proactive merchant-scoped action per merchant per tick** (so a merchant receiving `perf_dip` + `renewal_due` in the same tick gets the single highest-value message first, never double-blasted).
     - Enforce **max 1 action per `(merchant_id, customer_id)` per tick**.
     - Enforce hard **max 20 actions per tick** (and latency budget cap — e.g., batch/parallelize async LLM calls so total `/v1/tick` finishes in <12s, well under 30s).
```

### 3.2 Consent-Scope Compatibility Matrix (`scope == "customer"`)

| Trigger Family | Valid `consent.scope` Indicators (substring/semantic match) | If Customer Only Has `promotional_offers` |
|---|---|---|
| `recall_due` | `recall`, `appointment`, `reminder`, `treatment`, `checkup` | Allow ONLY if customer is genuinely lapsed (`lapsed_soft`/`lapsed_hard`) AND message frames around an active offer cleanly; suppress if placeholder + wrong vertical (`T29`). |
| `chronic_refill_due` | `refill`, `delivery`, `recall`, `rx`, `prescription`, `reminder` | **SUPPRESS** if placeholder + non-pharmacy (`T08`); if pharmacy with real `molecule_list` & `reminder_opt_in=true`, verify scope includes refill/delivery/recall. |
| `appointment_tomorrow` | `appointment`, `reminder`, `booking` | If payload lacks actual appointment date/time (`placeholder: true`, e.g., `T03`/`T04`), do NOT fabricate a slot time — either suppress (expired merchant `T04`) or confirm cleanly without inventing times. |
| `wedding_package_followup` / `trial_followup` | `bridal`, `wedding`, `trial`, `program`, `appointment`, `followup`, `promotional` | Send if opted in and merchant is active. |
| `customer_lapsed_soft` / `customer_lapsed_hard` | `winback`, `renewal`, `recall`, `promotional`, `offers` | Send if `reminder_opt_in == true`; if customer `state == "active"` contradicts `customer_lapsed_soft` (`T15`), check `last_visit` vs `now` and NEVER falsely claim they haven't visited in months! |

### 3.3 Signal Selection: Picking the Single Strongest Signal Bundle

Before prompting the LLM, run a deterministic **Context Enricher** that computes a compact, verified **Fact Sheet** for the composer:

1. **Resolve Cross-References**:
   - Digest link: Look up `payload.top_item_id` / `payload.digest_item_id` / `payload.alert_id` in `category.digest[]`, or use inline `payload.top_item`. If none specified and trigger is knowledge/seasonal/dormancy/placeholder, pick the single highest-relevance item from `category.digest[]` (preferring **newly injected Phase 3 items**!).
   - Review link: Match `payload.theme` against `merchant.review_themes[]` to pull `common_quote` and `occurrences_30d`.
   - History link: Pull last 3 turns of `merchant.conversation_history[]`, noting latest `engagement` tag (`intent_question`, `intent_planning`, `intent_action`, `merchant_no_reply`) and any explicit merchant topic preference (e.g., Dr. Meera's `"whitening and aligners"`).
   - Seasonal link: Match `tick.now` month (e.g., April → `"Apr-Jun"`, `"Apr-May"`, `"Mar-Apr"`) against `category.seasonal_beats[]` and `category.digest[kind="seasonal"]`.

2. **Compute Verified Numeric Comparisons (Zero Mental Math by LLM)**:
   - Compare `merchant.performance` against `category.peer_stats` (`views` vs `avg_views_30d`, `calls` vs `avg_calls_30d`, `ctr` vs `avg_ctr`, plus vertical retention/churn keys).
   - Detect **Contrarian / Reframe Conditions** automatically:
     - `is_weeknight == false` + digest item warning about weekend dip → flag `CONTRARIAN_REFRAME`.
     - `is_expected_seasonal == true` or `seasonal_perf_dip` + matching `seasonal_beats` lull → flag `ANXIETY_REFRAME`.
     - `competitor_opened` with lower price than merchant's active offer → flag `DIFFERENTIATE_DONT_DISCOUNT`.
     - `merchant.subscription.status == "expired"` or previous `merchant_no_reply` on renewal/expiry → flag `VALUE_FIRST_NOT_BILLING`.
     - `merchant.identity.verified == false` during a `perf_dip` → flag `UNVERIFIED_ROOT_CAUSE`.

3. **Compose Around the "1 + 1 + 1" Focus Rule**:
   - **1 Primary Trigger Hook** ("why right now" — directly from `trigger.payload` / resolved digest item).
   - **1 Sharpest Merchant or Customer Anchor** (the single most relevant metric, cohort count, active offer, review theme, or preference).
   - **1 Optional Category Benchmark or Citation** (peer median, source citation, or seasonal pattern).
   - *Never cram 4 unrelated signals into one WhatsApp bubble.*

### 3.4 Output Field Specifications (`POST /v1/tick`)

| Field | Exact Specification |
|---|---|
| `conversation_id` | Unique per proactive send, human-decodable: `conv_{merchant_short}_{kind_short}_{customer_short_or_seq}` (e.g., `conv_m001_research_digest_1`, `conv_m001_recall_c001_1`). **NEVER** reuse an existing `conversation_id` in `/v1/tick`. |
| `merchant_id` | Exact `merchant.merchant_id`. |
| `customer_id` | `null` if `trigger.scope == "merchant"`; exact `customer.customer_id` if `trigger.scope == "customer"`. |
| `send_as` | `"vera"` if `trigger.scope == "merchant"`; `"merchant_on_behalf"` if `trigger.scope == "customer"`. |
| `trigger_id` | Exact `trigger.id`. |
| `template_name` | `{vera|merchant}_{trigger_kind}_v1` (sanitized snake_case). |
| `template_params` | 2–5 concrete, non-empty strings matching the key dynamic facts in `body` (recipient name, primary fact/anchor, CTA/slot). |
| `body` | Concise WhatsApp message (typically 250–450 chars; crisp, scannable, no walls of text, **0 URLs**, **0 taboo words**, **0 internal jargon**, **0 fabricated facts**). CTA lands in the **final sentence**. |
| `cta` | Strict enum: `"binary_yes_no"`, `"binary_confirm_cancel"`, `"open_ended"`, `"multi_choice_slot"` (customer booking flows with concrete slots only), `"none"` (pure-info alerts or final opt-out). |
| `suppression_key` | Echo `trigger.suppression_key` if non-empty; else synthesize `{kind}:{merchant_id}:{customer_id or iso_week}`. Internally deduplicate by `(merchant_id, customer_id, suppression_key)` so category-wide keys don't block other merchants in the same vertical. |
| `rationale` | 2–3 crisp sentences explicitly citing: (1) trigger & why now, (2) exact merchant/customer/category data used (including any contrarian judgment or language/proxy choice), (3) compulsion levers + CTA type. **Must strictly match `body`** — judge penalizes mismatch! |

---

## 4. Multi-Turn Reply Craft Blueprint (`POST /v1/reply` & Top-10 Replay Test)

### 4.1 Critical Edge Cases Discovered in `judge_simulator.py` & `api-call-examples.md`

1. **Cold / Orphan `conversation_id` Calls**: In `judge_simulator.py` (`_intent`, `_hostile`, `_auto_reply`), the harness sends `POST /v1/reply` with brand-new `conversation_id`s (`conv_intent_1`, `conv_hostile`, `conv_auto_1`) **without calling `/v1/tick` first**! Our `/v1/reply` handler MUST gracefully hydrate context from `body.merchant_id` (and `body.customer_id` if present), loading `MerchantContext`, `CategoryContext`, `merchant.conversation_history`, and any active triggers for that merchant.
2. **Cross-Conversation Auto-Reply Tracking**: `judge_simulator.py` line 694 tests auto-reply detection by sending `conv_auto_1`, `conv_auto_2`, `conv_auto_3`, `conv_auto_4` (4 different `conversation_id`s!) for the **same `merchant_id`** and identical `message` text! Therefore, auto-reply repetition MUST be tracked on **BOTH**:
   - `conv_auto_reply_count[conversation_id]` (same conversation, as in live Replay Scenario 1 / Example 4.1), AND
   - `merchant_auto_reply_count[(merchant_id, normalized_msg_hash)]` (sliding window across conversations, as in `judge_simulator.py`).
3. **Action-Transition Keyword Sensitivity**: `judge_simulator.py` line 740 checks commitment responses using explicit lexical detectors:
   - **BANNED qualifying substrings** on commitment turns: `"would you"`, `"do you"`, `"can you tell"`, `"what if"`, `"how about"`!
   - **EXPECTED actioning words**: `"done"`, `"sending"`, `"draft"`, `"here"`, `"confirm"`, `"proceed"`, `"next"`.
   - Designing our action-transition responses to genuinely execute immediately AND include crisp action language (e.g., `"Here's the draft..."`, `"Sending now..."`, `"Reply CONFIRM to proceed"`) while avoiding all 5 qualifying phrases guarantees a 10/10 pass on both `judge_simulator.py` AND the live LLM Replay Judge!
4. **Per-Turn Language Adaptation**: Detect the language/code-mix of `body.message` on EVERY turn (`en`, `hi`, `hi-en mix`, `ta-en`, `te-en`, `kn-en`, `mr-en`). If the merchant switches from English to Hindi/Hinglish mid-conversation, immediately mirror their language in the reply!
5. **Anti-Repetition Floor**: Store every outbound bot `body` per `conversation_id`. Reject/regenerate any reply that matches (exact or >0.85 Jaccard/normalized overlap) a prior bot turn (`-2` penalty).

---

### 4.2 Complete 9-Intent Classification & Response Playbook

Classify each inbound message (fast deterministic classifier first for high-precision patterns like `STOP`, exact auto-replies, explicit commitment; LLM intent classifier + responder for nuanced turns):

| # | Inbound Intent | Signals / Examples | `action` | Response Craft Playbook | State Transition |
|---|---|---|---|---|---|
| **1** | **Accept / Explicit Commitment** | `"Yes"`, `"Ok let's do it"`, `"What's next?"`, `"Send me the abstract"`, `"Go ahead"`, `"Mujhe judrna hai"`, `"Haan bhejo"`, `"CONFIRM"`, `"1"`, `"2"` | `"send"` *(or `"end"` only after final confirmation already delivered)* | **IMMEDIATE ACTION MODE.** Deliver the promised artifact right now (e.g., concise summary of the digest item, copy-pasteable WhatsApp/GBP draft, confirmed slot summary, replacement workflow steps). **ZERO qualifying questions** (ban `"would you"`, `"do you"`, `"can you tell"`, `"what if"`, `"how about"`). End with one concrete next step (`"Reply CONFIRM to schedule/send"`, `cta: "binary_confirm_cancel"`) or clean execution confirmation (`"Done — blocked Wed 5 Nov, 6pm..."`). | `active` → `executing` → `completed` |
| **2** | **Curiosity / Info Question** | `"What would it look like?"`, `"How much does it cost?"`, `"Which competitor?"`, `"Can you explain more?"`, `"Kya missing hai?"` | `"send"` | Answer the exact question directly in 2–3 tight lines using **only verified context facts** (if a detail isn't in context, state clearly what you *do* have and offer to fill in the missing piece — zero fabrication!). Provide a concrete mini-preview/starter artifact so momentum builds, ending with a single binary CTA (`cta: "binary_yes_no"`). | `active` → `active` |
| **3** | **Price / Effort Objection** | `"Too expensive"`, `"Don't have time"`, `"Already running discounts"`, `"Won't work in my area"` | `"send"` | Acknowledge calmly in ≤1 sentence (never argue or hard-sell). Reframe with **effort externalization** (`"I draft it — takes 2 min to review"`) or **zero-cost lever** (existing active offer, free GBP tag/post, or verified peer stat from context). End with one ultra-low-friction binary ask (`cta: "binary_yes_no"`). If they object a **second consecutive time** with reluctance, back off cleanly (`wait` or `end`). | `active` → `objection_handled` (max 1 reframe; 2nd hard pushback → `end`) |
| **4** | **Deferral / Busy Human** | `"Busy with a patient right now"`, `"Ping me evening"`, `"Next week"`, `"Baad mein baat karte hain"`, `"In kitchen right now"` | `"wait"` *(or brief `"send"` only if confirmation needed, prefer `"wait"`)* | Respect their time immediately! Return `action: "wait"` with calibrated `wait_seconds`: `"few mins / 30 min"` → `1800`, `"later today / evening"` → `14400`, `"tomorrow"` → `86400`, `"next week"` → `259200`. Clear rationale explaining exact backoff reason. | `active` → `waiting(wait_until)` |
| **5** | **Auto-Reply / Canned WA Business** | `"Thank you for contacting..."`, `"Our team will respond shortly"`, `"I am an automated assistant"`, `"Aapki jaankari ke liye shukriya... team tak pahuncha"`, `"Currently closed / business hours"`, OR identical message repeated `>=2` times | **Hit 1**: `"wait"` (`14400`)<br>**Hit 2**: `"wait"` (`86400`)<br>**Hit 3+**: `"end"` | **Top-10 Replay Scenario 1 ("Auto-reply hell").** Track count across both `conversation_id` and `(merchant_id, normalized_msg_hash)`. Hit 1: back off 4h (`wait: 14400`) without spamming the automated responder. Hit 2: back off 24h (`wait: 86400`). Hit 3+: immediately `action: "end"` with clear rationale (`"Auto-reply 3x in a row — zero human engagement signal; closing conversation"`). *(Note: returning `wait` on Hits 1–2 and `end` on Hit 3 passes both `judge_simulator.py` with zero warnings AND Replay Scenario 1 cleanly without burning turns!)* | `auto_1(wait)` → `auto_2(wait)` → `ended` |
| **6** | **Opt-Out / STOP / Hard No** | `"STOP"`, `"Unsubscribe"`, `"Not interested"`, `"Stop messaging me"`, `"Mat bhejo"`, `"Band karo"`, `"Don't contact again"` | `"end"` | **Immediate graceful termination.** Return `action: "end"`, log permanent/30-day opt-out in suppression store for this `merchant_id` (or `customer_id` if customer-scoped), suppress all future triggers for this recipient. Zero guilt-trip, zero parting pitch. | `ended` + `suppressed_opt_out` |
| **7** | **Hostile / Angry** | **7a (Abusive/spam rejection)**: `"Why are you bothering me. This is useless. Stop."`<br>**7b (Operational anger, no STOP)**: `"My listing still shows closed! Why isn't it updated?"` | **7a**: `"end"`<br>**7b**: `"send"` | **Top-10 Replay Scenario 3a.** For **7a** (spam/stop hostility): return `action: "end"` immediately + 30-day merchant suppression (zero defensiveness, zero argument). For **7b** (angry about a real GBP/order issue without opt-out): 1-line calm apology + immediate factual explanation/fix step (like prod Pattern A: *"Google updates take 24-48h on unverified listings"*), no sales pitch, `cta: "binary_yes_no"` or `"open_ended"`. If hostility escalates on the next turn → `action: "end"`. | **7a**: `ended` + `suppressed_30d`<br>**7b**: `deescalating` (next hostile → `ended`) |
| **8** | **Off-Topic / Curveball** | `"Can you also help me file my GST?"`, `"Book me a train ticket"`, `"Write a poem"`, `"What stock should I buy?"` | `"send"` | **Top-10 Replay Scenario 3b.** 1-sentence polite boundary (`"GST filing is best left to your CA — that's outside what I can handle directly."`) + immediate graceful pivot back to the active Vera mission / original trigger (`"Coming back to [original topic] — want me to [single next step]?"`), `cta: "open_ended"` or `"binary_yes_no"`. If user sends **2+ consecutive off-topic curveballs** refusing to engage on mission → `action: "end"` politely. | `active` (track `off_topic_streak`; `>=2` → `ended`) |
| **9** | **Hybrid / Compound Messages** | `"This is annoying, also can you file my GST?"` or `"Yes send it, and by the way..."` | Prioritize by safety hierarchy | Apply strict **Priority Order**: `opt_out / hard_hostile_stop` > `auto_reply` > `explicit_commitment` > `deferral` > `operational_anger` > `off_topic` > `objection` > `curiosity`. If hostile + off-topic WITHOUT `"stop"`/`"unsubscribe"`, de-escalate briefly + decline off-topic politely + offer clean mission option or easy exit (`"Say STOP anytime if you'd rather not hear from me"`). | Per highest-priority branch |

### 4.3 Multi-Turn Lifecycle & State Transitions (`send` vs `wait` vs `end`)

```
                    ┌──────────────────────────────────────────┐
                    │         POST /v1/tick (Turn 1)           │
                    │  Proactive send → state = AWAITING_REPLY │
                    └────────────────────┬─────────────────────┘
                                         │ POST /v1/reply (Turn 2..5)
             ┌───────────────────────────┼───────────────────────────┐
             ▼                           ▼                           ▼
      action: "send"               action: "wait"              action: "end"
  - Accept → execute/deliver    - Human deferral            - Explicit STOP / opt-out
  - Curiosity → answer+draft    - Auto-reply hit 1 (4h)     - Hostile + stop/spam
  - 1st objection → reframe     - Auto-reply hit 2 (24h)    - Auto-reply hit 3+
  - Off-topic (1st) → pivot                                 - 2nd hard refusal/objection
  - Ops anger → fix calmly                                  - Goal fully completed & user
                                                              says "thanks/ok bye"
                                                            - Turn >= 5 with no open ask
```

---

## 5. Zero-Overfitting Generalization Strategy (Unseen Judge Injections)

The real judge tests adaptation during **Phase 3 (Adaptive Context Injection)**: new digest items (`version: 2+`), shifted merchant performance snapshots, brand-new triggers, surprise customer contexts pushed 2 minutes before `recall_due`, and potentially **brand-new unseen categories** (e.g., `car_service`, `clinics`, `pet_care`, `coaching`, `optical`, `electronics`).

### 5.1 Zero Hardcoded Vertical Logic

**Rule**: Never branch on `if category.slug == "dentists"`. Derive *every* vertical behavior dynamically from the received `CategoryContext` JSON:

| Craft Element | Dynamic Extraction Rule (Works on ANY Unseen Category JSON) |
|---|---|
| **Tone & Register** | Read `voice.tone`, `voice.register`, `voice.code_mix`, and inject `voice.tone_examples[]` directly as style-transfer anchors (few-shot style conditioning from the payload itself!). |
| **Salutation** | Read `voice.salutation_examples[]` + `merchant.identity.owner_first_name` + `merchant.identity.name`. Auto-detect prefix patterns (e.g., if `salutation_examples` contains `"Dr. "` and `owner_first_name` doesn't already start with `"Dr."`, prepend `"Dr. "`; otherwise use `owner_first_name` directly; fall back to `"{name} team"` if owner name missing). |
| **Vocabulary & Compliance Taboos** | Extract `vocab_allowed[]` (suggest weaving 1–3 naturally on merchant-facing sends; soften on customer-facing sends), `vocab_taboo` / `taboos` (hard post-LLM blocklist!), `regulatory_authorities[]`, and `professional_journals[]`. |
| **Offer Economics** | Inspect `merchant.offers[]` where `status == "active"` first (ground truth!). Inspect `category.offer_catalog[]` only to learn the vertical's preferred offer format (`service_at_price` vs `free_trial` vs `membership` vs `percentage_discount`) and suggest *candidate* offers when `merchant.offers` is empty (always clearly framed as a *suggestion*, never claiming it's live). |
| **Dynamic Peer Benchmarking** | Never hardcode metric names! Map `category.peer_stats` keys dynamically to `merchant.performance` and `merchant.customer_aggregate`: strip `avg_` and `_30d` prefixes (`avg_ctr` → `ctr`, `avg_views_30d` → `views`, `avg_calls_30d` → `calls`), and match identical keys directly (`retention_6mo_pct`, `monthly_churn_pct`, `trial_to_paid_pct`, `repeat_customer_pct`, `delivery_share_pct`, or ANY unseen vertical metric like `avg_ticket_size` / `rebooking_rate`). Compute exact `%` deltas in Python. |
| **Knowledge & Digest Matching** | Join `trigger.payload` keys (`top_item_id`, `digest_item_id`, `alert_id`, `item_id`) against `category.digest[].id`. If no explicit ID, score `category.digest[]` items by: (1) **newly added in latest version diff (+100)**, (2) matching `digest.kind` to trigger kind (`regulation_change`→`compliance`, `supply_alert`→`alert`/`supply`, `cde_opportunity`→`cde`, `category_seasonal`→`seasonal`), (3) token overlap with trigger payload + merchant `signals` + `review_themes` + `customer_aggregate` keys. |
| **Seasonal & Trend Matching** | Parse `tick.now` month (1–12) and match against `seasonal_beats[].month_range` (handling ranges like `"Nov-Feb"`, `"Apr-Jun"`, single months `"Jan"`, dates `"Feb 14"`). Rank `trend_signals[]` by `delta_yoy` and relevance to merchant city/offers/review themes. |
| **Customer Personalization** | Dynamically serialize ALL non-null fields of `customer.identity`, `customer.relationship`, and `customer.preferences` (including unseen vertical keys like `vehicle_model`, `pet_breed`, `prescription_power`!). Automatically detect proxy channels (`channel` containing `via_` or `name` containing `parent:` / `guardian:` / `senior_citizen == true`) and instruct the composer to address the message holder respectfully. |

### 5.2 Phase 3 Version-Diff Intelligence (Capturing the +5/Dimension Adaptation Bonus)

Whenever `POST /v1/context` arrives with `version > prev_version`, our state store MUST compute and attach a structured `_diff` object:
- **Category v(N-1) → v(N)**: `new_digest_ids`, `updated_digest_ids`, `new_trend_signals`, `new_seasonal_beats`, `new_offer_catalog_ids`.
- **Merchant v(N-1) → v(N)**: `perf_changes` (exact before→after for `views`, `calls`, `ctr`, `delta_7d`), `new_signals`, `new_offers`, `new_review_themes`, `new_conversation_turns`.
- **Customer v(N-1) → v(N)**: `state_change` (e.g., `active → lapsed_soft`), `consent_change`, `new_services`.

When composing a message for a merchant/category with a non-empty `_diff`:
- Surface `RECENT_CONTEXT_UPDATES` prominently in the composer prompt so the bot **explicitly references the fresh shift or new digest item** (e.g., noticing a sudden mid-test call drop or newly dropped compliance circular) rather than producing a stale v1 message!

### 5.3 Universal Trigger-Kind Archetype Router (Handles Unseen Trigger Kinds)

Instead of hardcoding 26 separate prompt templates (which break on unseen trigger kinds like `weather_heatwave`, `local_news_event`, `inventory_shortage`, `service_anniversary`), map ANY trigger dynamically into **6 universal craft archetypes**:

| Archetype | Routing Condition (Schema-Driven) | Prompt Strategy & Default CTA |
|---|---|---|
| **A. Urgent Compliance / Safety Alert** | `urgency >= 4` AND (`source == "external"` OR `kind` contains `alert`/`recall`/`regulation`/`compliance` OR linked digest `kind in {"alert", "compliance"}`) | Direct, serious, zero fluff. Mandatory citation/batch/deadline. Bound risk accurately (no panic). Tie to merchant's affected cohort from `customer_aggregate`. Offer end-to-end remediation workflow. `cta: "binary_yes_no"` or `"open_ended"`. |
| **B. Knowledge / Digest / Trend / CDE** | `scope == "merchant"` AND (`kind` contains `digest`/`research`/`cde`/`trend`/`seasonal` OR linked digest exists) | Peer-to-peer insight lead. Mandatory source citation + concrete trial/metric number. Tie explicitly to merchant's cohort/KPI/locality. Offer reciprocity artifact (abstract / patient WhatsApp draft / GBP post). `cta: "open_ended"` or `"binary_yes_no"`. |
| **C. Performance / Competitor / Review / Event Reframe** | `scope == "merchant"` AND (`kind` contains `perf`/`dip`/`spike`/`competitor`/`review`/`ipl`/`festival`/`weather`/`news`/`gbp`/`milestone`) | Anchor on exact metric delta or event fact. **Apply contrarian/strategic check first** (seasonal lull? weekend IPL dip? price-war trap? unverified root cause?). Celebrate milestones/spikes with concrete next lever. `cta: "binary_yes_no"` or `"open_ended"`. |
| **D. Active Intent / Planning Continuation** | `kind` contains `planning`/`intent` OR latest `conversation_history[-1].from == "merchant"` with `intent_*` | Zero re-introduction! Deliver a complete, editable starter artifact (tiered pricing/schedule/post) grounded in merchant's locality, offers, and services. Follow-on offer to execute distribution. `cta: "binary_yes_no"` or `"open_ended"`. |
| **E. Relationship / Winback / Curious Ask / Renewal** | `scope == "merchant"` AND (`kind` contains `curious`/`dormant`/`winback`/`renewal`) | If `expired` or `merchant_no_reply` history: **lead with value/peer insight, never a cold invoice**. For `curious_ask`: ask 1 sharp, hypothesis-anchored question grounded in merchant's recent trend/reviews + promise fast deliverable. `cta: "open_ended"` or `"binary_yes_no"`. |
| **F. Customer-on-Behalf Outreach** | `scope == "customer"` (`send_as = "merchant_on_behalf"`) | Warm, respectful, jargon-free consumer voice speaking as `{owner/merchant_name}`. Honor `language_pref`, `channel` proxy (parent/son), `preferred_slots`, `preferred_stylist`/`favourite_dish`, and `state` (zero shame for lapsed!). Include ONLY verified offers/slots from JSON. `cta: "multi_choice_slot"` (if ≥2 concrete slots in payload), `"binary_confirm_cancel"` (refill dispatch), or `"binary_yes_no"`. |

---

## 6. Post-LLM Deterministic Quality & Grounding Guardrails

Every composed `/v1/tick` and `/v1/reply` message passes through a **<5ms deterministic verifier** before leaving our server (triggering a fast targeted repair pass if any hard rule fails):

1. **Zero URLs Check**: Reject/strip any `https?://` or `www.` substring (prevents `-3` Meta rejection penalty).
2. **Taboo Word Firewall**: Check message against `category.voice.vocab_taboo` / `taboos` (stripping parenthetical notes like `(without supporting data)` when matching core phrases) + universal banned hype (`"guaranteed"`, `"miracle"`, `"100% safe"`).
3. **Internal Jargon Firewall**: Reject if body contains any raw token from `merchant.signals` (snake_case with `_` or `:`), `trigger.id`, `trigger.kind`, `digest.id`, `merchant_id`, `customer_id`, `"merchant_on_behalf"`, `"lapsed_soft"`, `"lapsed_hard"`, `"MerchantContext"`, `"CategoryContext"` (prevents `-1` jargon penalty).
4. **Salutation Sanity**: Catch `"Dr. Dr."` duplication; verify owner first name or customer/proxy name is used appropriately.
5. **Number & Citation Provenance Audit**: Extract all numbers/percentages/₹ amounts/batch codes from `body`; verify every non-trivial figure appears in the serialized context fact sheet (or in a small allowed set of benign operational micro-anchors like `"2-min"`, `"5 min"`, `"10 min"`, `"1"`, `"2"` for slot choices). Flag/repair any hallucinated counts, prices, phone numbers, or citations!
6. **Anti-Repetition & Case-Study Plagiarism Guard**: Reject verbatim or >0.80 token-overlap duplicates against prior bot turns in the same `conversation_id`, and check n-gram overlap against the 10 `case-studies.md` bodies to ensure original wording.
7. **Action-Transition Compliance Guard (Reply Only)**: When inbound intent is `accept` / explicit commitment, verify the draft does NOT contain any qualifying phrases (`"would you"`, `"do you"`, `"can you tell"`, `"what if"`, `"how about"`) and DOES contain clear execution/next-step language.
8. **CTA & Rationale Consistency Check**: Verify `body` is non-empty, ends with the single CTA sentence when `cta != "none"`, and `rationale` is concise and non-empty.

---

*End of Messaging Craft & Dataset Intelligence Report.*
