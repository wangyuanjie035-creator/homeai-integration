"""HomeAI Conversation Agent \u2014 multi-turn AI conversation for HAOS control."""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from homeassistant.core import HomeAssistant


class _IntentResponse:
    """Minimal IntentResponse stub with as_dict()."""
    __slots__ = ("_text",)

    def __init__(self, text: str) -> None:
        self._text = text

    @property
    def speech(self) -> dict[str, Any]:
        return {"plain": {"speech": self._text, "extra_data": None}}

    @speech.setter
    def speech(self, value: dict[str, Any]) -> None:
        self._text = value.get("plain", {}).get("speech", "")

    def as_dict(self) -> dict[str, Any]:
        return {"speech": self.speech}

    @property
    def language(self) -> str:
        return "zh"


try:
    from homeassistant.components.conversation import (
        AbstractConversationAgent,
        ConversationInput,
        ConversationResult,
    )
except ImportError:

    class AbstractConversationAgent:
        _attr_supported_languages: list[str] = []

        @property
        def supported_languages(self) -> list[str]:
            return []

    class ConversationInput:
        def __init__(
            self,
            text: str = "",
            conversation_id: str | None = None,
            language: str = "zh",
            agent_id: str | None = None,
        ) -> None:
            self.text = text
            self.conversation_id = conversation_id
            self.language = language
            self.agent_id = agent_id

    class ConversationResult:
        def __init__(
            self,
            response: dict[str, Any] | None = None,
            conversation_id: str | None = None,
        ) -> None:
            self.response = response or {
                "speech": {"plain": {"speech": "", "extra_data": None}}
            }
            self.conversation_id = conversation_id

from .ai_provider import (
    AIProviderResult,
    async_chat_json_with_history,
)
from .conversation_prompts import (
    confirmation_prompt,
    scene_planner_prompt,
)
from .conversation_router import (
    build_fast_clarification,
    classify_intent_fast,
    fast_chitchat_reply,
    fast_query_reply,
    parse_confirmation_fast,
    parse_simple_action,
    resolve_clarification_choice,
)
from .conversation_state import (
    INTENT_AMBIGUOUS,
    INTENT_CHITCHAT,
    INTENT_COMPLEX,
    INTENT_QUERY,
    INTENT_SIMPLE,
    STAGE_AWAITING_CONFIRMATION,
    STAGE_CLARIFYING,
    STAGE_IDLE,
    STAGE_PROPOSING,
    ConversationSession,
    SessionStore,
)
from .const import (
    AI_PROVIDER_DISABLED,
    CONF_AI_PROVIDER,
    DOMAIN,
    SCENE_STORE_FILE,
)

_LOGGER = logging.getLogger(__name__)

SUPPORTED_LANGUAGES = ["zh", "zh-Hans", "zh-CN", "zh-Hant", "en"]


class HomeAIConversationAgent(AbstractConversationAgent):

    _attr_supported_languages = SUPPORTED_LANGUAGES

    def __init__(self, hass: HomeAssistant) -> None:
        super().__init__()
        self.hass = hass
        self._sessions = SessionStore()

    @property
    def supported_languages(self) -> list[str]:
        return SUPPORTED_LANGUAGES

    async def async_process(self, user_input: ConversationInput) -> ConversationResult:
        text = user_input.text.strip()
        if not text:
            return _reply("\u4f60\u597d\uff0c\u6709\u4ec0\u4e48\u53ef\u4ee5\u5e2e\u4f60\u7684\uff1f", user_input.conversation_id)

        conversation_id = user_input.conversation_id or _make_conv_id()
        session = self._sessions.get_or_create(conversation_id)

        if session.stage == STAGE_IDLE:
            return await self._handle_new_input(session, text, conversation_id)

        if session.stage == STAGE_CLARIFYING:
            return await self._handle_clarification_response(session, text, conversation_id)

        if session.stage in (STAGE_PROPOSING, STAGE_AWAITING_CONFIRMATION):
            return await self._handle_confirmation_response(session, text, conversation_id)

        session.reset()
        return await self._handle_new_input(session, text, conversation_id)

    async def _handle_new_input(
        self, session: ConversationSession, text: str, conversation_id: str
    ) -> ConversationResult:
        session.reset()
        session.add_to_history("user", text)

        from .agent_runtime import (
            _assist_request_text_implies_schedule_scenes,
            _handle_trip_plan_request,
            schedule_scene_activations_from_text,
            text_implies_scene_design,
            text_implies_trip_planning,
            text_implies_weather_query,
            try_activate_scene_from_text,
            try_delete_scene_reply,
            weather_query_reply,
        )

        delete_reply = await try_delete_scene_reply(self.hass, text)
        if delete_reply:
            session.reset()
            return _reply(delete_reply, conversation_id)

        scene_reply = await try_activate_scene_from_text(self.hass, text)
        if scene_reply:
            session.reset()
            return _reply(scene_reply, conversation_id)

        if _assist_request_text_implies_schedule_scenes(text):
            runtime = self._get_runtime()
            if runtime is None:
                return _reply("请先配置并启用 HomeAI 集成。", conversation_id)
            result = await schedule_scene_activations_from_text(
                self.hass,
                runtime,
                text,
                conversation_id or _make_conv_id(),
            )
            session.reset()
            return _reply(str(result.get("message") or "定时任务已处理。"), conversation_id)

        if text_implies_trip_planning(text):
            runtime = self._get_runtime()
            if runtime is None:
                return _reply("请先配置并启用 HomeAI 集成。", conversation_id)
            result = await _handle_trip_plan_request(
                self.hass,
                runtime,
                {"text": text, "hint": text},
                conversation_id or _make_conv_id(),
            )
            session.reset()
            return _reply(str(result.get("message") or "行程已记录。"), conversation_id)

        if (
            text_implies_weather_query(text)
            and not text_implies_scene_design(text)
            and not _assist_request_text_implies_schedule_scenes(text)
        ):
            reply = await weather_query_reply(self.hass, text)
            if reply:
                session.reset()
                return _reply(reply, conversation_id)

        catalog = self._build_entity_catalog()
        intent_type = classify_intent_fast(text, catalog)
        session.intent_type = intent_type
        _LOGGER.info("HomeAI fast intent: %s \u2190 %s", intent_type, text[:80])

        if intent_type == INTENT_SIMPLE:
            return await self._execute_simple_action(session, text, conversation_id)

        if intent_type == INTENT_QUERY:
            return await self._handle_query(session, text, conversation_id)

        if intent_type == INTENT_AMBIGUOUS:
            return await self._handle_ambiguous(session, text, conversation_id)

        if intent_type == INTENT_CHITCHAT:
            session.reset()
            return _reply(fast_chitchat_reply(text), conversation_id)

        config = self._get_config()
        if config.get(CONF_AI_PROVIDER) == AI_PROVIDER_DISABLED:
            return _reply(
                "这类需求需要 AI 规划（请在 HomeAI 集成中启用 AI 并配置模型）。"
                "简单控制可直接说：打开客厅灯、启动回家场景。",
                conversation_id,
            )

        return await self._handle_complex(session, text, config, conversation_id)

    async def _handle_clarification_response(
        self, session: ConversationSession, text: str, conversation_id: str
    ) -> ConversationResult:
        session.add_to_history("user", text)
        catalog = self._build_entity_catalog()
        entities = catalog.get("controllable_entities", [])
        options = [str(o) for o in (session.entity_options or [])]

        action = resolve_clarification_choice(text, options, entities)
        if not action:
            combined = f"{session.clarification_context} {text}"
            action = parse_simple_action(combined, entities)

        if action:
            result = await self._run_parsed_action(action)
            session.reset()
            if result.get("ok"):
                return _reply(str(result.get("reply")), conversation_id)
            return _reply(str(result.get("error")), conversation_id)

        session.reset()
        return _reply("还是没匹配到具体设备，请直接说设备名，例如「打开客厅灯」。", conversation_id)

    async def _handle_confirmation_response(
        self, session: ConversationSession, text: str, conversation_id: str
    ) -> ConversationResult:
        session.add_to_history("user", text)
        config = self._get_config()

        content = parse_confirmation_fast(text)
        confirmed = content.get("confirmed")
        cancelled = bool(content.get("cancel"))

        if confirmed is None and config.get(CONF_AI_PROVIDER) != AI_PROVIDER_DISABLED:
            confirm_result = await self._check_confirmation(config, session, text)
            if confirm_result.ok and confirm_result.content is not None:
                content = confirm_result.content
                confirmed = content.get("confirmed")
                cancelled = bool(content.get("cancel"))

        if cancelled:
            plan_name = session.pending_plan.get("scene_name", "\u65b9\u6848")
            session.reset()
            return _reply(f"\u5df2\u53d6\u6d88\u300c{plan_name}\u300d\u3002\u6709\u4ec0\u4e48\u5176\u4ed6\u9700\u8981\u5417\uff1f", conversation_id)

        if confirmed is True:
            return await self._execute_pending_plan(session, conversation_id)

        modifications = str(content.get("modifications") or "").strip()
        if modifications:
            return await self._refine_plan(session, modifications, config, conversation_id)

        default_response = str(content.get("response") or "\u8bf7\u95ee\u60a8\u786e\u8ba4\u521b\u5efa\u8fd9\u4e2a\u65b9\u6848\u5417\uff1f").strip()
        return _reply(default_response, conversation_id)

    async def _run_parsed_action(self, action: dict[str, Any]) -> dict[str, Any]:
        entity_id = str(action.get("entity_id") or "").strip()
        service = str(action.get("service") or "").strip()
        data = action.get("data") or {}
        reply = str(action.get("reply") or "好的，已执行。")

        if not entity_id or not service:
            return {"ok": False, "error": "无法解析具体操作。"}

        domain = entity_id.split(".", 1)[0] if "." in entity_id else ""
        from .agent_runtime import SCENE_PLAN_ALLOWED_SERVICES

        allowed = {
            d: tuple(sorted(s)) for d, s in SCENE_PLAN_ALLOWED_SERVICES.items()
        }
        if domain not in allowed or service not in allowed[domain]:
            return {"ok": False, "error": "出于安全考虑，暂不支持该操作。"}

        if self.hass.states.get(entity_id) is None:
            return {"ok": False, "error": f"未找到设备 {entity_id}。"}

        try:
            from .agent_runtime import build_homeassistant_service_data

            service_data: dict[str, Any] = {"entity_id": entity_id}
            if isinstance(data, dict) and data:
                service_data.update(
                    build_homeassistant_service_data(domain, service, data)
                )
            await self.hass.services.async_call(
                domain, service, service_data, blocking=False
            )
            _LOGGER.info("HomeAI fast executed: %s.%s", domain, service)
            return {"ok": True, "reply": reply}
        except Exception as exc:
            _LOGGER.exception("HomeAI fast action failed: %s", exc)
            return {"ok": False, "error": f"执行失败：{exc}。"}

    async def _execute_simple_action(
        self, session: ConversationSession, text: str, conversation_id: str
    ) -> ConversationResult:
        entity_catalog = self._build_entity_catalog()
        entity_list = entity_catalog.get("controllable_entities", [])

        action = parse_simple_action(text, entity_list)
        if action:
            result = await self._run_parsed_action(action)
            session.reset()
            if result.get("ok"):
                return _reply(str(result.get("reply")), conversation_id)
            return _reply(str(result.get("error")), conversation_id)

        config = self._get_config()
        if config.get(CONF_AI_PROVIDER) == AI_PROVIDER_DISABLED:
            session.reset()
            return await self._fallback_no_ai(session, text, conversation_id)

        action_prompt = (
            "\u4f60\u662f Home Assistant \u8bbe\u5907\u63a7\u5236\u52a9\u624b\u3002\u6839\u636e\u7528\u6237\u6307\u4ee4\uff0c\u4ece\u53ef\u7528\u5b9e\u4f53\u4e2d\u9009\u62e9\u6b63\u786e\u7684\u8bbe\u5907\u5e76\u786e\u5b9a\u64cd\u4f5c\u3002\n"
            "\u8fd4\u56de\u7eaf JSON \u5bf9\u8c61\uff0c\u4e0d\u8981 markdown\uff0c\u4e0d\u8981\u4ee3\u7801\u5757\u3002\n"
            '{"entity_id":"light.xxx","service":"turn_on|turn_off|open_cover|close_cover|set_cover_position","data":{"brightness_pct":50},"reply":"\u4e2d\u6587\u56de\u590d"}\n'
            "\n"
            "\u53ef\u7528\u5b9e\u4f53\uff08\u53ea\u80fd\u4ece\u8fd9\u91cc\u9009\u62e9 entity_id\uff09\uff1a\n"
            + json.dumps(entity_list, ensure_ascii=False)
            + "\n\n"
            "data \u5b57\u6bb5\u53ef\u9009\u3002\u5bf9\u4e8e light.turn_on \u53ef\u8bbe brightness_pct (1-100) \u548c color_temp_kelvin (2000-6500)\u3002\n"
            "\u5bf9\u4e8e cover.set_cover_position \u5fc5\u987b\u8bbe position (0-100)\u3002\n"
            "reply \u5b57\u6bb5\u662f\u6267\u884c\u540e\u544a\u77e5\u7528\u6237\u7684\u4e2d\u6587\u56de\u590d\u3002"
        )

        messages = [{"role": "user", "content": f"\u7528\u6237\u6307\u4ee4\uff1a{text}"}]
        result = await async_chat_json_with_history(
            self.hass, config, system_prompt=action_prompt, messages=messages
        )
        if not result.ok or result.content is None:
            session.reset()
            return await self._fallback_no_ai(session, text, conversation_id)

        content = result.content
        entity_id = str(content.get("entity_id") or "").strip()
        service = str(content.get("service") or "").strip()
        data = content.get("data") or {}
        reply = str(content.get("reply") or "\u597d\u7684\uff0c\u5df2\u6267\u884c\u3002").strip()

        if not entity_id or not service:
            session.reset()
            return await self._handle_ambiguous(session, text, config, conversation_id)

        parsed = {
            "entity_id": entity_id,
            "service": service,
            "data": data if isinstance(data, dict) else {},
            "reply": reply,
        }
        result = await self._run_parsed_action(parsed)
        session.reset()
        if result.get("ok"):
            return _reply(str(result.get("reply")), conversation_id)
        return _reply(str(result.get("error")), conversation_id)

    async def _handle_ambiguous(
        self, session: ConversationSession, text: str, _config: dict[str, Any], conversation_id: str
    ) -> ConversationResult:
        entities = self._build_entity_catalog().get("controllable_entities", [])
        question, options, context = build_fast_clarification(text, entities)

        session.advance_stage(STAGE_CLARIFYING)
        session.clarification_context = context
        session.entity_options = options

        lines = [question]
        if options:
            lines.append("可选（说序号或名称）：")
            for i, opt in enumerate(options, 1):
                lines.append(f"  {i}. {opt}")
        session.add_to_history("assistant", question)
        return _reply("\n".join(lines), conversation_id)

    async def _handle_complex(
        self, session: ConversationSession, text: str, config: dict[str, Any], conversation_id: str
    ) -> ConversationResult:
        from .agent_runtime import (
            build_scene_planning_context,
            format_scene_planning_block_for_llm,
            format_situation_summary_zh,
        )

        planning_ctx = build_scene_planning_context(self.hass)
        entity_catalog = planning_ctx.get("entity_catalog") or self._build_entity_catalog()
        env_block = format_scene_planning_block_for_llm(planning_ctx)
        situation_summary = format_situation_summary_zh(planning_ctx)

        prompt = scene_planner_prompt().format(environment_block=env_block)
        messages = [{"role": "user", "content": f"\u7528\u6237\u9700\u6c42\uff1a{text}"}]
        result = await async_chat_json_with_history(
            self.hass, config, system_prompt=prompt, messages=messages
        )
        if not result.ok or result.content is None:
            return _reply(
                "\u62b1\u6b49\uff0cAI \u6682\u65f6\u65e0\u6cd5\u751f\u6210\u573a\u666f\u65b9\u6848\u3002\u60a8\u53ef\u4ee5\u5c1d\u8bd5\u66f4\u5177\u4f53\u5730\u63cf\u8ff0\u9700\u6c42\u3002",
                conversation_id,
            )

        content = result.content
        existing_match = str(content.get("existing_scene_match") or "").strip()
        if existing_match:
            msg = (
                f"\u60a8\u5bb6\u91cc\u5df2\u6709\u300c{existing_match}\u300d\u573a\u666f\uff0c\u4e0e\u60a8\u7684\u9700\u6c42\u5f88\u76f8\u4f3c\u3002\n"
                f"\u8981\u76f4\u63a5\u5f00\u542f\u5b83\u5417\uff1f\u8fd8\u662f\u4ecd\u7136\u521b\u5efa\u65b0\u573a\u666f\uff1f"
            )
            session.advance_stage(STAGE_PROPOSING)
            session.pending_plan = content
            session.add_to_history("assistant", msg)
            return _reply(msg, conversation_id)

        plan = self._sanitize_scene_plan(content, entity_catalog)
        if plan is None or not plan.get("operations"):
            return _reply(
                "AI \u751f\u6210\u7684\u65b9\u6848\u4e2d\u6ca1\u6709\u627e\u5230\u53ef\u5b89\u5168\u6267\u884c\u7684\u8bbe\u5907\u64cd\u4f5c\u3002\u8bf7\u68c0\u67e5\u60a8\u7684\u8bbe\u5907\u914d\u7f6e\u6216\u6362\u4e00\u79cd\u63cf\u8ff0\u8bd5\u8bd5\u3002",
                conversation_id,
            )

        session.advance_stage(STAGE_PROPOSING)
        session.pending_plan = plan

        explanation_lines = [situation_summary, ""]
        explanation_lines.append(
            f"\u6211\u4e3a\u60a8\u89c4\u5212\u4e86\u300c{plan.get('scene_name', '\u65b0\u573a\u666f')}\u300d\uff1a"
        )
        explanation_lines.append("")
        for op in plan.get("operations", []):
            desc = self._describe_operation(op)
            explanation_lines.append(f"  - {desc}")
        scripts = plan.get("scripts", [])
        if scripts:
            explanation_lines.append("")
            explanation_lines.append("\u5efa\u8bae\u7684\u81ea\u52a8\u5316\uff1a")
            for s in scripts:
                explanation_lines.append(f"  - {s.get('name', '\u811a\u672c')}\uff1a{s.get('trigger', '')} \u2192 {s.get('action', '')}")
        explanation = str(plan.get("explanation") or "").strip()
        if explanation:
            explanation_lines.append("")
            explanation_lines.append(f"\u8bf4\u660e\uff1a{explanation}")
        explanation_lines.append("")
        explanation_lines.append("\u662f\u5426\u521b\u5efa\u5e76\u6267\u884c\u8fd9\u4e2a\u573a\u666f\uff1f\u8fd8\u662f\u9700\u8981\u4fee\u6539\uff1f")

        reply = "\n".join(explanation_lines)
        session.add_to_history("assistant", reply)
        return _reply(reply, conversation_id)

    async def _execute_pending_plan(
        self, session: ConversationSession, conversation_id: str
    ) -> ConversationResult:
        plan = session.pending_plan
        scene_name = plan.get("scene_name", "\u65b0\u573a\u666f")
        operations = plan.get("operations", [])
        if not operations:
            session.reset()
            return _reply("\u65b9\u6848\u4e2d\u6ca1\u6709\u53ef\u6267\u884c\u7684\u64cd\u4f5c\uff0c\u5df2\u6e05\u9664\u3002", conversation_id)

        ha_scene_entities: dict[str, Any] = {}
        executed_count = 0

        for op in operations:
            domain = str(op.get("domain") or "").strip()
            service = str(op.get("service") or "").strip()
            target = op.get("target", {}) or {}
            entity_id = str(target.get("entity_id") or "").strip()
            data = op.get("data", {})

            if not domain or not service or not entity_id:
                continue

            try:
                from .agent_runtime import build_homeassistant_service_data

                service_data: dict[str, Any] = {"entity_id": entity_id}
                if isinstance(data, dict) and data:
                    service_data.update(
                        build_homeassistant_service_data(domain, service, data)
                    )
                await self.hass.services.async_call(
                    domain, service, service_data, blocking=False
                )
                executed_count += 1
            except Exception as exc:
                _LOGGER.warning("HomeAI plan execution failed for %s: %s", entity_id, exc)

            if domain in ("light", "cover", "input_boolean", "climate", "fan", "switch"):
                scene_op_state: dict[str, Any] = {}
                self._build_scene_entity_state(scene_op_state, domain, service, data)
                if scene_op_state:
                    ha_scene_entities[entity_id] = scene_op_state

        if ha_scene_entities:
            from .agent_runtime import _finalize_homeai_scene, _make_scene_id

            from .agent_runtime import ensure_domain_data

            library = ensure_domain_data(self.hass)["scene_library"]
            scene_id = _make_scene_id(scene_name, set(library.keys()))
            try:
                entity_id = await _finalize_homeai_scene(
                    self.hass, scene_id, scene_name, ha_scene_entities
                )
                await self._save_scene_to_store(scene_id, {
                    "name": scene_name,
                    "entities": ha_scene_entities,
                    "entity_id": entity_id,
                })
            except Exception as exc:
                _LOGGER.warning("HomeAI scene.create failed: %s", exc)
                entity_id = ""
            session.created_scenes.append(scene_name)
            msg = (
                f"\u5df2\u521b\u5efa\u5e76\u6267\u884c\u300c{scene_name}\u300d\u573a\u666f\u3002"
                f"\u4ee5\u540e\u53ef\u8bf4\u300c\u5f00\u542f{scene_name}\u300d\u3002"
                f"\u5728\u300c\u8bbe\u7f6e \u2192 \u5b9e\u4f53\u300d\u53ef\u6539\u663e\u793a\u540d\u79f0\uff1b"
                f"\u8bf4\u300c\u5220\u9664{scene_name}\u573a\u666f\u300d\u53ef\u5220\u9664\u3002"
                f"\u52a8\u6001\u573a\u666f\u4e0d\u652f\u6301\u5728\u573a\u666f\u7f16\u8f91\u5668\u91cc\u9010\u6b65\u6539\u8bbe\u5907\u3002"
                + (" \u811a\u672c\u5efa\u8bae\u8bf7\u5728\u81ea\u52a8\u5316\u754c\u9762\u624b\u52a8\u521b\u5efa\u3002" if plan.get("scripts") else "")
            )
            if entity_id:
                msg += f" \u5b9e\u4f53\uff1a{entity_id}"
        elif executed_count > 0:
            msg = f"\u5df2\u6267\u884c\u300c{scene_name}\u300d\u4e2d\u7684 {executed_count} \u4e2a\u64cd\u4f5c\u3002"
        else:
            msg = "\u65b9\u6848\u5df2\u5904\u7406\uff0c\u4f46\u672a\u80fd\u6267\u884c\u4efb\u4f55\u64cd\u4f5c\u3002\u8bf7\u68c0\u67e5\u8bbe\u5907\u72b6\u6001\u3002"

        session.reset()
        return _reply(msg, conversation_id)

    async def _refine_plan(
        self, session: ConversationSession, modifications: str, config: dict[str, Any], conversation_id: str
    ) -> ConversationResult:
        from .agent_runtime import (
            build_scene_planning_context,
            format_scene_planning_block_for_llm,
        )

        planning_ctx = build_scene_planning_context(self.hass)
        entity_catalog = planning_ctx.get("entity_catalog") or self._build_entity_catalog()
        previous_plan = json.dumps(session.pending_plan, ensure_ascii=False, indent=2)
        env_block = format_scene_planning_block_for_llm(planning_ctx)
        env_block += "\n\n\u5f53\u524d\u65b9\u6848\uff1a\n" + previous_plan

        prompt = (
            "\u4f60\u662f Home Assistant \u573a\u666f\u4fee\u6539\u52a9\u624b\u3002\u6839\u636e\u7528\u6237\u7684\u4fee\u6539\u610f\u89c1\u8c03\u6574\u573a\u666f\u65b9\u6848\u3002\n"
            "\u8fd4\u56de\u7eaf JSON \u5bf9\u8c61\uff0c\u4e0d\u8981 markdown\uff0c\u4e0d\u8981\u4ee3\u7801\u5757\u3002\n"
            "\u53ea\u80fd\u4f7f\u7528\u3010\u5bb6\u4e2d\u53ef\u63a7\u8bbe\u5907\u3011\u4e2d\u7684 entity_id\u3002\n"
            "\u53ef\u63a7\u57df\uff1alight, cover, climate, fan, humidifier, water_heater, switch(\u53d6\u6696\u5668), scene, script\u3002\n"
            + env_block
        )

        messages = [{"role": "user", "content": f"\u4fee\u6539\u8981\u6c42\uff1a{modifications}"}]
        result = await async_chat_json_with_history(
            self.hass, config, system_prompt=prompt, messages=messages
        )
        if not result.ok or result.content is None:
            return _reply("\u65b9\u6848\u4fee\u6539\u5931\u8d25\uff0cAI \u672a\u8fd4\u56de\u6709\u6548\u7ed3\u679c\u3002", conversation_id)

        plan = self._sanitize_scene_plan(result.content, entity_catalog)
        if plan is None or not plan.get("operations"):
            return _reply("\u4fee\u6539\u540e\u7684\u65b9\u6848\u6ca1\u6709\u53ef\u5b89\u5168\u6267\u884c\u7684\u64cd\u4f5c\uff0c\u8bf7\u91cd\u65b0\u8bf4\u660e\u4fee\u6539\u8981\u6c42\u3002", conversation_id)

        session.pending_plan = plan
        session.advance_stage(STAGE_PROPOSING)

        lines = [f"\u5df2\u6309\u60a8\u7684\u8981\u6c42\u4fee\u6539\uff1a\u300c{plan.get('scene_name', '\u573a\u666f')}\u300d", ""]
        for op in plan.get("operations", []):
            lines.append(f"  - {self._describe_operation(op)}")
        lines.append("")
        lines.append("\u662f\u5426\u786e\u8ba4\u521b\u5efa\uff1f\u6216\u8005\u7ee7\u7eed\u4fee\u6539\uff1f")
        reply = "\n".join(lines)
        session.add_to_history("assistant", reply)
        return _reply(reply, conversation_id)

    async def _handle_query(
        self, session: ConversationSession, text: str, conversation_id: str
    ) -> ConversationResult:
        reply = await fast_query_reply(self.hass, text)
        session.reset()
        if reply:
            return _reply(reply, conversation_id)
        return _reply(
            "暂时只能快速回答天气、灯光和场景列表。更复杂的问题请具体说明要查什么设备。",
            conversation_id,
        )

    async def _check_confirmation(
        self, config: dict[str, Any], session: ConversationSession, text: str
    ) -> AIProviderResult:
        summary = session.pending_plan_summary()
        prompt = confirmation_prompt().format(pending_plan_summary=summary)
        messages = [{"role": "user", "content": f"\u7528\u6237\u56de\u590d\uff1a{text}"}]
        return await async_chat_json_with_history(
            self.hass, config, system_prompt=prompt, messages=messages
        )

    async def _fallback_no_ai(
        self, session: ConversationSession, text: str, conversation_id: str
    ) -> ConversationResult:
        session.reset()
        text_lower = text.lower()
        if any(kw in text_lower for kw in ("\u5f00\u706f", "\u6253\u5f00\u706f", "turn on light")):
            lights = self._area_lights()
            if lights:
                try:
                    await self.hass.services.async_call(
                        "light", "turn_on", {"entity_id": lights[0]}, blocking=False
                    )
                    return _reply("\u597d\u7684\uff0c\u5df2\u5f00\u706f\u3002", conversation_id)
                except Exception:
                    pass
            return _reply("\u672a\u627e\u5230\u53ef\u63a7\u5236\u7684\u706f\uff0c\u8bf7\u68c0\u67e5\u8bbe\u5907\u3002", conversation_id)
        if any(kw in text_lower for kw in ("\u5173\u706f", "\u5173\u95ed\u706f", "turn off light")):
            lights = self._area_lights()
            if lights:
                try:
                    await self.hass.services.async_call(
                        "light", "turn_off", {"entity_id": lights[0]}, blocking=False
                    )
                    return _reply("\u597d\u7684\uff0c\u5df2\u5173\u706f\u3002", conversation_id)
                except Exception:
                    pass
            return _reply("\u672a\u627e\u5230\u53ef\u63a7\u5236\u7684\u706f\uff0c\u8bf7\u68c0\u67e5\u8bbe\u5907\u3002", conversation_id)
        return _reply(
            "AI \u670d\u52a1\u672a\u542f\u7528\uff0c\u6211\u53ea\u80fd\u5728\u6709\u9650\u7684\u89c4\u5219\u8303\u56f4\u5185\u63a7\u5236\u8bbe\u5907\u3002\u8bf7\u5728\u96c6\u6210\u8bbe\u7f6e\u4e2d\u914d\u7f6e AI \u63a5\u53e3\u3002",
            conversation_id,
        )

    def _get_config(self) -> dict[str, Any]:
        domain_data = self.hass.data.get(DOMAIN, {})
        entries = domain_data.get("entries", {})
        if not entries:
            return {}
        first_entry = next(iter(entries.values()), {})
        return first_entry.get("config", {})

    def _get_runtime(self) -> dict[str, Any] | None:
        domain_data = self.hass.data.get(DOMAIN, {})
        entries = domain_data.get("entries", {})
        if not entries:
            return None
        return next(iter(entries.values()), None)

    def _build_entity_catalog(self) -> dict[str, Any]:
        from .agent_runtime import _build_entity_capability_catalog
        return _build_entity_capability_catalog(self.hass)

    async def _list_existing_scenes(self) -> list[dict[str, Any]]:
        try:
            from .agent_runtime import _list_scene_catalog
            return await _list_scene_catalog(self.hass)
        except Exception:
            return []

    def _build_environment_context(self) -> dict[str, Any]:
        from .agent_runtime import build_scene_planning_context

        return build_scene_planning_context(self.hass)

    def _sanitize_scene_plan(
        self, content: dict[str, Any], catalog: dict[str, Any]
    ) -> dict[str, Any] | None:
        scene_name = str(content.get("scene_name") or "AI \u573a\u666f").strip()[:60]
        description = str(content.get("description") or "").strip()[:160]
        operations_raw = content.get("operations") or []
        if not operations_raw:
            return None

        from .agent_runtime import SCENE_PLAN_ALLOWED_SERVICES, _sanitize_operation_data

        controllable = {
            item["entity_id"]: item
            for item in catalog.get("controllable_entities", [])
        }
        allowed = {
            domain: tuple(sorted(services))
            for domain, services in SCENE_PLAN_ALLOWED_SERVICES.items()
        }

        safe_ops: list[dict[str, Any]] = []
        for op in operations_raw:
            entity_id = str(
                op.get("entity_id")
                or op.get("target", {}).get("entity_id", "")
            ).strip()
            service = str(op.get("service") or "").strip()
            domain = str(op.get("domain") or "").strip()
            if not domain and "." in entity_id:
                domain = entity_id.split(".", 1)[0]

            if not domain or not service or not entity_id:
                continue
            if domain not in allowed or service not in allowed[domain]:
                continue
            if entity_id not in controllable:
                continue
            if self.hass.states.get(entity_id) is None:
                continue

            data = op.get("data") or {}
            clean_data = (
                _sanitize_operation_data(domain, service, data)
                if isinstance(data, dict) and data
                else {}
            )
            clean_op: dict[str, Any] = {
                "domain": domain,
                "service": service,
                "target": {"entity_id": entity_id},
            }
            if clean_data:
                clean_op["data"] = clean_data
            safe_ops.append(clean_op)

        if not safe_ops:
            return None

        return {
            "scene_name": scene_name,
            "description": description or scene_name,
            "operations": safe_ops,
            "scripts": content.get("scripts") or [],
            "explanation": str(content.get("explanation") or "").strip()[:200],
            "alternatives": content.get("alternatives") or [],
        }

    def _describe_operation(self, op: dict[str, Any]) -> str:
        domain = str(op.get("domain") or "")
        service = str(op.get("service") or "")
        target = op.get("target", {}) or {}
        entity_id = str(target.get("entity_id") or "?")
        state = self.hass.states.get(entity_id)
        name = state.attributes.get("friendly_name", entity_id) if state else entity_id
        data = op.get("data", {})

        if domain == "light":
            if service == "turn_off":
                return f"\u5173\u95ed {name}"
            pct = data.get("brightness_pct")
            color = data.get("color_temp_kelvin")
            parts = [f"{name} \u5f00\u542f"]
            if pct is not None:
                parts.append(f"\u4eae\u5ea6 {pct}%")
            if color is not None:
                parts.append(f"\u8272\u6e29 {color}K")
            return "\uff0c".join(parts)
        if domain == "cover":
            if service == "close_cover":
                return f"\u5173\u95ed {name}"
            if service == "open_cover":
                return f"\u6253\u5f00 {name}"
            if service == "set_cover_position":
                pos = data.get("position", "?")
                return f"{name} \u5f00\u5230 {pos}%"
        if domain == "scene":
            return f"\u6fc0\u6d3b {name}"
        if domain == "script":
            return f"\u8fd0\u884c {name}"
        if domain == "input_boolean":
            return f"{'\u5f00' if service == 'turn_on' else '\u5173'} {name}"
        if domain == "climate":
            if service == "set_temperature":
                t = data.get("temperature", "?")
                return f"{name} \u8bbe\u7f6e\u4e3a {t}\u00b0C"
            if service == "set_hvac_mode":
                return f"{name} \u6a21\u5f0f {data.get('hvac_mode', '')}"
            return f"{'\u5f00\u542f' if service == 'turn_on' else '\u5173\u95ed'} {name}"
        if domain == "fan":
            if service == "set_percentage":
                return f"{name} \u98ce\u901f {data.get('percentage', '?')}%"
            return f"{'\u5f00' if service == 'turn_on' else '\u5173'} {name}"
        if domain == "switch":
            return f"{'\u5f00' if service == 'turn_on' else '\u5173'} {name}"
        if domain == "humidifier":
            return f"{'\u5f00' if service == 'turn_on' else '\u5173'} {name}"
        return f"{name} \u2192 {service}"

    def _area_lights(self) -> list[str]:
        from .agent_runtime import _entities_for_area
        from .const import CONF_LIGHTS_AREA_ID

        domain_data = self.hass.data.get(DOMAIN, {})
        entries = domain_data.get("entries", {})
        for runtime in entries.values():
            area_id = runtime.get("config", {}).get(CONF_LIGHTS_AREA_ID, "")
            if area_id:
                return _entities_for_area(self.hass, area_id, {"light"})
        return sorted(
            e.entity_id for e in self.hass.states.async_all("light")
        )

    @staticmethod
    def _build_scene_entity_state(
        state_dict: dict[str, Any], domain: str, service: str, data: dict[str, Any]
    ) -> None:
        if domain == "light":
            if service == "turn_off":
                state_dict["state"] = "off"
                return
            if service == "turn_on":
                state_dict["state"] = "on"
                pct = data.get("brightness_pct")
                if pct is not None:
                    state_dict["brightness"] = max(1, min(255, round(float(pct) * 255 / 100)))
                ct = data.get("color_temp_kelvin")
                if ct is not None:
                    state_dict["color_temp_kelvin"] = int(ct)
                return
        if domain == "cover":
            if service == "close_cover":
                state_dict["state"] = "closed"
                state_dict["current_position"] = 0
                return
            if service == "open_cover":
                state_dict["state"] = "open"
                state_dict["current_position"] = 100
                return
            if service == "set_cover_position":
                pos = data.get("position", 0)
                state_dict["state"] = "open" if int(pos) > 0 else "closed"
                state_dict["current_position"] = int(pos)
        if domain == "input_boolean":
            state_dict["state"] = "on" if service == "turn_on" else "off"
        if domain == "switch":
            state_dict["state"] = "on" if service == "turn_on" else "off"
        if domain == "climate":
            if service == "turn_off":
                state_dict["state"] = "off"
                return
            if service == "set_hvac_mode" and data.get("hvac_mode"):
                state_dict["hvac_mode"] = str(data["hvac_mode"])
                state_dict["state"] = str(data["hvac_mode"])
            if service == "set_temperature" and data.get("temperature") is not None:
                state_dict["temperature"] = float(data["temperature"])
            elif service == "turn_on":
                state_dict.setdefault("state", "heat")
        if domain == "fan":
            if service == "turn_off":
                state_dict["state"] = "off"
                return
            state_dict["state"] = "on"
            if data.get("percentage") is not None:
                state_dict["percentage"] = int(data["percentage"])

    async def _save_scene_to_store(
        self, scene_id: str, scene_data: dict[str, Any]
    ) -> None:
        store_path = Path(self.hass.config.config_dir) / SCENE_STORE_FILE
        library: dict[str, Any] = {}
        if store_path.exists():
            try:
                library = json.loads(store_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                pass
        library[scene_id] = {
            "scene_id": scene_id,
            "name": scene_data.get("name", scene_id),
            "entities": scene_data.get("entities", {}),
            "created_at": datetime.now().isoformat(),
        }
        store_path.write_text(
            json.dumps(library, ensure_ascii=False, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    def _rule_based_query_reply(self, text: str) -> str:
        text_lower = text.lower()
        if any(
            k in text_lower
            for k in (
                "\u5929\u6c14",
                "\u6c14\u6e29",
                "\u4e0b\u96e8",
                "\u6e29\u5ea6",
                "\u51fa\u884c",
                "\u9884\u62a5",
                "weather",
                "temperature",
                "rain",
            )
        ):
            return "\u5929\u6c14\u67e5\u8be2\u9700\u8981\u5728\u7ebf\u9884\u62a5\u6570\u636e\uff0c\u8bf7\u91cd\u8bd5\u4e00\u6b21\u6216\u786e\u8ba4 weather \u5b9e\u4f53\u5df2\u52a0\u8f7d\u9010\u65e5\u9884\u62a5\u3002"
        if "\u706f" in text_lower and ("\u72b6\u6001" in text_lower or "\u5f00" in text_lower or "\u5173" in text_lower):
            lights = []
            for s in self.hass.states.async_all("light"):
                name = s.attributes.get("friendly_name", s.entity_id)
                lights.append(f"{name}\uff1a{'\u5f00' if s.state == 'on' else '\u5173'}")
            if lights:
                return "\u5f53\u524d\u706f\u72b6\u6001\uff1a\n" + "\n".join(f"  {l}" for l in lights)
            return "\u672a\u627e\u5230\u4efb\u4f55\u706f\u8bbe\u5907\u3002"
        return "\u62b1\u6b49\uff0c\u6211\u65e0\u6cd5\u56de\u7b54\u8fd9\u4e2a\u95ee\u9898\u3002\u8bf7\u5c1d\u8bd5\u5728\u96c6\u6210\u8bbe\u7f6e\u4e2d\u542f\u7528 AI \u529f\u80fd\u4ee5\u83b7\u5f97\u66f4\u597d\u7684\u4f53\u9a8c\u3002"


def _make_conv_id() -> str:
    return uuid.uuid4().hex


def _reply(text: str, conversation_id: str | None = None) -> ConversationResult:
    return ConversationResult(
        response=_IntentResponse(text),
        conversation_id=conversation_id,
    )
