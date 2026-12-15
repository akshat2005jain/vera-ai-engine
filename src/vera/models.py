"""HTTP wire schemas and internal state/composition models for Vera AI Engine."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


# =============================================================================
# Enums & Constants
# =============================================================================

ContextScope = Literal["category", "merchant", "customer", "trigger"]
VALID_SCOPES: frozenset[str] = frozenset({"category", "merchant", "customer", "trigger"})

SendAs = Literal["vera", "merchant_on_behalf"]
CTAType = Literal[
    "binary_yes_no",
    "binary_confirm_cancel",
    "open_ended",
    "multi_choice_slot",
    "none",
]
VALID_CTAS: frozenset[str] = frozenset(
    {"binary_yes_no", "binary_confirm_cancel", "open_ended", "multi_choice_slot", "none"}
)

ReplyAction = Literal["send", "wait", "end"]
FromRole = Literal["merchant", "customer"]


# =============================================================================
# HTTP Wire Models (Pydantic v2)
# =============================================================================


class ContextPushRequest(BaseModel):
    """Request schema for POST /v1/context."""

    model_config = ConfigDict(extra="allow")

    scope: ContextScope
    context_id: str = Field(min_length=1)
    version: int = Field(ge=1)
    payload: dict[str, Any]
    delivered_at: str | None = None


class TickRequest(BaseModel):
    """Request schema for POST /v1/tick."""

    model_config = ConfigDict(extra="allow")

    now: str = Field(min_length=1)
    available_triggers: list[str] = Field(default_factory=list)


class TickAction(BaseModel):
    """Single proactive message action returned by POST /v1/tick."""

    conversation_id: str = Field(min_length=1)
    merchant_id: str = Field(min_length=1)
    customer_id: str | None = None
    send_as: SendAs
    trigger_id: str = Field(min_length=1)
    template_name: str = Field(min_length=1)
    template_params: list[str] = Field(min_length=1)
    body: str = Field(min_length=1)
    cta: CTAType
    suppression_key: str = Field(min_length=1)
    rationale: str = Field(min_length=1)


class TickResponse(BaseModel):
    """Response schema for POST /v1/tick."""

    actions: list[TickAction] = Field(default_factory=list)


class ReplyRequest(BaseModel):
    """Request schema for POST /v1/reply."""

    model_config = ConfigDict(extra="allow")

    conversation_id: str = Field(min_length=1)
    from_role: FromRole
    message: str
    merchant_id: str | None = None
    customer_id: str | None = None
    received_at: str | None = None
    turn_number: int | None = None


class ReplyResponse(BaseModel):
    """Response schema for POST /v1/reply (serialize with exclude_none=True)."""

    action: ReplyAction
    body: str | None = None
    cta: CTAType | None = None
    wait_seconds: int | None = None
    rationale: str = Field(min_length=1)

    def to_wire_dict(self) -> dict[str, Any]:
        """Serialize strictly omitting null fields per the HTTP contract."""
        return self.model_dump(exclude_none=True)


# =============================================================================
# Internal State & Pipeline Dataclasses
# =============================================================================


@dataclass(slots=True)
class ContextRecord:
    """Stored versioned context item with atomic update diff metadata."""

    scope: str
    context_id: str
    version: int
    payload: dict[str, Any]
    delivered_at: str
    stored_at: str
    diff: dict[str, Any] = field(default_factory=dict)
    updated_at_sim: str | None = None


@dataclass(slots=True)
class ConversationTurn:
    """Single message turn inside a conversation."""

    turn_number: int
    role: str  # "bot" | "merchant" | "customer"
    text: str
    ts: str
    action: str | None = None  # "send" | "wait" | "end" | None
    cta: str | None = None
    intent: str | None = None


@dataclass(slots=True)
class ConversationRecord:
    """Stateful multi-turn conversation record."""

    conversation_id: str
    merchant_id: str | None = None
    customer_id: str | None = None
    category_slug: str | None = None
    send_as: str = "vera"
    trigger_id: str | None = None
    trigger_kind: str | None = None
    trigger_payload: dict[str, Any] = field(default_factory=dict)
    status: str = "active"  # "active" | "waiting" | "ended"
    intent_stage: str = "opened"  # "opened" | "qualifying" | "committed_action" | "objection_handled" | "deescalating" | "resolved" | "exited"
    language: str = "en"
    turns: list[ConversationTurn] = field(default_factory=list)
    bot_sent_bodies: list[str] = field(default_factory=list)
    auto_reply_count: int = 0
    off_topic_streak: int = 0
    objection_count: int = 0
    hostile_count: int = 0
    wait_until: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class CandidateTrigger:
    """Hydrated, validated, prioritized trigger ready for enrichment and composition."""

    trigger_id: str
    trigger_version: int
    trigger: dict[str, Any]
    merchant_id: str
    merchant: dict[str, Any]
    merchant_version: int = 1
    merchant_diff: dict[str, Any] = field(default_factory=dict)
    category_slug: str = ""
    category: dict[str, Any] = field(default_factory=dict)
    category_version: int = 1
    category_diff: dict[str, Any] = field(default_factory=dict)
    customer_id: str | None = None
    customer: dict[str, Any] | None = None
    customer_version: int | None = None
    customer_diff: dict[str, Any] = field(default_factory=dict)
    send_as: str = "vera"
    suppression_key: str = ""
    priority_score: float = 0.0
    has_fresh_update: bool = False
    selection_reasons: list[str] = field(default_factory=list)


@dataclass(slots=True)
class FactSheet:
    """Zero-overfitting grounded 1+1+1 fact bundle produced by enricher.build_fact_sheet."""

    # Routing & trigger identity
    archetype: str  # URGENT_COMPLIANCE | KNOWLEDGE_DIGEST | PERF_EVENT_REFRAME | ACTIVE_PLANNING | RELATIONSHIP_WINBACK | CUSTOMER_OUTREACH
    send_as: str  # "vera" | "merchant_on_behalf"
    trigger_id: str
    trigger_kind: str
    trigger_source: str
    trigger_urgency: int
    trigger_summary: str
    trigger_facts: list[str] = field(default_factory=list)
    trigger_payload: dict[str, Any] = field(default_factory=dict)
    is_placeholder_trigger: bool = False

    # Category voice & norms (dynamically extracted — zero hardcoded slugs)
    category_slug: str = ""
    category_display_name: str = ""
    voice_tone: str = ""
    voice_register: str = ""
    voice_code_mix: str = ""
    voice_tone_examples: list[str] = field(default_factory=list)
    vocab_allowed: list[str] = field(default_factory=list)
    vocab_taboo: list[str] = field(default_factory=list)
    regulatory_authorities: list[str] = field(default_factory=list)
    professional_journals: list[str] = field(default_factory=list)

    # Merchant identity & state
    merchant_id: str = ""
    merchant_name: str = ""
    owner_first_name: str = ""
    salutation: str = ""  # Normalized (e.g. "Dr. Asha", never "Dr. Dr. Asha")
    salutation_title: str = ""  # e.g. "Dr." if vertical uses a title prefix
    locality: str = ""
    city: str = ""
    verified: bool = True
    subscription_status: str = "active"
    subscription_plan: str = ""
    subscription_days_remaining: int | None = None
    subscription_days_since_expiry: int | None = None
    target_language: str = "en"
    merchant_languages: list[str] = field(default_factory=list)

    # Grounded merchant analytics & context
    performance_facts: list[str] = field(default_factory=list)
    peer_comparisons: list[str] = field(default_factory=list)
    active_offers: list[str] = field(default_factory=list)
    expired_offers: list[str] = field(default_factory=list)
    suggested_catalog_offers: list[str] = field(default_factory=list)
    humanized_signals: list[str] = field(default_factory=list)
    review_highlights: list[str] = field(default_factory=list)
    customer_aggregate_facts: list[str] = field(default_factory=list)
    recent_history_summary: str = ""
    last_merchant_intent: str | None = None
    last_merchant_message: str | None = None
    had_unanswered_nudges: bool = False

    # Cross-referenced category knowledge
    matched_digest: dict[str, Any] | None = None
    required_citation: str | None = None
    matched_seasonal_beat: dict[str, Any] | None = None
    matched_trend_signal: dict[str, Any] | None = None
    matched_patient_content: dict[str, Any] | None = None

    # Customer context (populated when send_as == "merchant_on_behalf")
    customer_id: str | None = None
    customer_name: str | None = None
    recipient_salutation: str = ""  # Final addressee (accounts for proxy parent/son)
    is_proxy_recipient: bool = False
    proxy_relation: str | None = None
    proxy_recipient_name: str | None = None
    proxy_subject_name: str | None = None
    is_senior_citizen: bool = False
    customer_state: str | None = None
    customer_facts: list[str] = field(default_factory=list)
    customer_preferences: dict[str, Any] = field(default_factory=dict)
    concrete_slots: list[str] = field(default_factory=list)

    # Strategic intelligence, Phase 3 updates & guardrails metadata
    strategic_flags: list[str] = field(default_factory=list)
    strategic_guidance: list[str] = field(default_factory=list)
    fresh_updates: list[str] = field(default_factory=list)
    recommended_cta: CTAType = "open_ended"
    template_name: str = ""
    suppression_key: str = ""
    allowed_numbers: set[str] = field(default_factory=set)
    raw_internal_tokens: set[str] = field(default_factory=set)
    now_iso: str = ""


@dataclass(slots=True)
class ValidationResult:
    """Output of deterministic post-generation guardrails."""

    passed: bool
    issues: list[str] = field(default_factory=list)
    hard_violations: list[str] = field(default_factory=list)
    cleaned_body: str = ""
