"""Conversation session state management for HomeAI."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

CONVERSATION_SESSION_TTL = 600

STAGE_IDLE = "idle"
STAGE_ANALYZING = "analyzing"
STAGE_CLARIFYING = "clarifying"
STAGE_PROPOSING = "proposing"
STAGE_AWAITING_CONFIRMATION = "awaiting_confirmation"
STAGE_EXECUTING = "executing"

INTENT_SIMPLE = "simple"
INTENT_AMBIGUOUS = "ambiguous"
INTENT_COMPLEX = "complex"
INTENT_QUERY = "query"
INTENT_CHITCHAT = "chitchat"

DIRECT_EXECUTE_INTENTS = {INTENT_SIMPLE, INTENT_QUERY}
NEEDS_CLARIFICATION_INTENTS = {INTENT_AMBIGUOUS}
NEEDS_CONFIRMATION_INTENTS = {INTENT_COMPLEX}


@dataclass
class ConversationSession:
    session_id: str
    stage: str = STAGE_IDLE
    intent_type: str = ""
    pending_plan: dict[str, Any] = field(default_factory=dict)
    scene_draft: dict[str, Any] = field(default_factory=dict)
    clarification_context: str = ""
    entity_options: list[dict[str, Any]] = field(default_factory=list)
    created_scenes: list[str] = field(default_factory=list)
    messages_history: list[dict[str, str]] = field(default_factory=list)
    created_at: float = 0.0
    last_active: float = 0.0

    def __post_init__(self) -> None:
        now = time.monotonic()
        if not self.created_at:
            self.created_at = now
        if not self.last_active:
            self.last_active = now

    def touch(self) -> None:
        self.last_active = time.monotonic()

    def is_expired(self, ttl_sec: int = CONVERSATION_SESSION_TTL) -> bool:
        return time.monotonic() - self.last_active > ttl_sec

    def advance_stage(self, new_stage: str) -> None:
        self.stage = new_stage
        self.touch()

    def reset(self) -> None:
        self.stage = STAGE_IDLE
        self.intent_type = ""
        self.pending_plan = {}
        self.scene_draft = {}
        self.clarification_context = ""
        self.entity_options = []
        self.messages_history = []
        self.touch()

    def add_to_history(self, role: str, content: str) -> None:
        self.messages_history.append({"role": role, "content": content})
        if len(self.messages_history) > 20:
            self.messages_history = self.messages_history[-20:]
        self.touch()

    def pending_plan_summary(self) -> str:
        plan = self.pending_plan
        if not plan:
            return "\uff08\u65e0\u5f85\u786e\u8ba4\u65b9\u6848\uff09"
        parts = [f"\u573a\u666f\u540d\uff1a{plan.get('scene_name', '\u672a\u547d\u540d')}"]
        operations = plan.get("operations", [])
        if operations:
            op_lines = []
            for op in operations:
                entity = op.get("target", {}).get("entity_id", "?")
                service = op.get("service", "?")
                data = op.get("data", {})
                detail = ""
                if "brightness_pct" in data:
                    detail = f" \u4eae\u5ea6{data['brightness_pct']}%"
                elif "position" in data:
                    detail = f" \u4f4d\u7f6e{data['position']}%"
                elif "color_temp_kelvin" in data:
                    detail = f" \u8272\u6e29{data['color_temp_kelvin']}K"
                op_lines.append(f"  {entity} \u2192 {service}{detail}")
            parts.append("\u64cd\u4f5c\uff1a\n" + "\n".join(op_lines))
        scripts = plan.get("scripts", [])
        if scripts:
            parts.append("\u811a\u672c\uff1a" + "\u3001".join(s.get("name", "?") for s in scripts))
        return "\n".join(parts)


class SessionStore:

    def __init__(self) -> None:
        self._sessions: dict[str, ConversationSession] = {}

    def get_or_create(self, session_id: str) -> ConversationSession:
        session = self._sessions.get(session_id)
        if session is None or session.is_expired():
            session = ConversationSession(session_id=session_id)
            self._sessions[session_id] = session
        else:
            session.touch()
        return session

    def get(self, session_id: str) -> ConversationSession | None:
        session = self._sessions.get(session_id)
        if session is None:
            return None
        if session.is_expired():
            del self._sessions[session_id]
            return None
        session.touch()
        return session

    def remove(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def cleanup_expired(self) -> list[str]:
        expired = [
            sid for sid, s in self._sessions.items() if s.is_expired()
        ]
        for sid in expired:
            del self._sessions[sid]
        return expired

    @property
    def active_count(self) -> int:
        self.cleanup_expired()
        return len(self._sessions)
