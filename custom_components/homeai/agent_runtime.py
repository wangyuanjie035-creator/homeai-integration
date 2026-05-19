"""Agent runtime helpers for HomeAI voice workflows."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import uuid
from copy import deepcopy
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Callable, Iterable

from homeassistant.components import mqtt
from homeassistant.core import HomeAssistant
from homeassistant.helpers import area_registry as ar
from homeassistant.helpers import device_registry as dr
from homeassistant.helpers import entity_registry as er

from .ai_provider import async_chat_json
from .const import (
    AI_PROVIDER_DISABLED,
    CONF_AI_BASE_URL,
    CONF_AI_FALLBACK_PROVIDER,
    CONF_AI_MODEL,
    CONF_AI_PROVIDER,
    CONF_AGENT_RESULT_TOPIC_PREFIX,
    CONF_AGENT_STATUS_TOPIC,
    CONF_COVERS_AREA_ID,
    CONF_HOMECOMING_SCENE,
    CONF_LEAVING_SCENE,
    CONF_LIGHTS_AREA_ID,
    DEFAULT_AGENT_SPEECH_TOPIC,
    DOMAIN,
    SCENE_STORE_FILE,
    STATE_HOME_EMPTY,
)

_LOGGER = logging.getLogger(__name__)

IntentHandler = Callable[[HomeAssistant, dict[str, Any], dict[str, Any]], Any]

AUTO_EXECUTE_DOMAINS = {
    "light",
    "cover",
    "scene",
    "input_boolean",
    "script",
    "climate",
    "fan",
    "humidifier",
    "water_heater",
}
SCENE_STATE_DOMAINS = {
    "light",
    "cover",
    "input_boolean",
    "climate",
    "fan",
    "switch",
}
COMFORT_SWITCH_KEYWORDS = (
    "取暖",
    "暖气",
    "加热",
    "地暖",
    "电热",
    "暖风机",
    "heater",
    "radiator",
    "warm",
    "floor_heat",
    "heated",
)
DOMAIN_CATEGORY_ZH: dict[str, str] = {
    "light": "灯光",
    "climate": "空调/暖气",
    "fan": "风扇",
    "humidifier": "加湿器",
    "water_heater": "热水器",
    "cover": "窗帘/百叶",
    "switch": "取暖/开关",
    "scene": "场景",
    "script": "脚本",
    "input_boolean": "辅助开关",
}
SCENE_PLAN_ALLOWED_SERVICES: dict[str, set[str]] = {
    "light": {"turn_on", "turn_off"},
    "cover": {"open_cover", "close_cover", "set_cover_position"},
    "scene": {"turn_on"},
    "input_boolean": {"turn_on", "turn_off"},
    "script": {"turn_on"},
    "climate": {"set_hvac_mode", "set_temperature", "turn_on", "turn_off"},
    "fan": {"turn_on", "turn_off", "set_percentage"},
    "humidifier": {"turn_on", "turn_off", "set_humidity"},
    "water_heater": {"set_temperature", "turn_on", "turn_off"},
    "switch": {"turn_on", "turn_off"},
}
CONTEXT_ONLY_DOMAINS = {
    "sensor",
    "binary_sensor",
    "device_tracker",
    "weather",
    "event",
}
HIGH_RISK_DOMAINS = {"switch", "lock", "alarm_control_panel", "camera"}
HIGH_RISK_KEYWORDS = (
    "cnc",
    "router",
    "vacuum",
    "修边机",
    "吸尘",
    "吸尘器",
    "电源",
    "插座",
    "门锁",
    "锁",
    "报警",
    "安防",
    "camera",
    "摄像",
)
MAX_CATALOG_ITEMS_PER_GROUP = 80


def ensure_domain_data(hass: HomeAssistant) -> dict[str, Any]:
    """Return the mutable HomeAI domain storage."""
    return hass.data.setdefault(
        DOMAIN,
        {
            "entries": {},
            "services_registered": False,
            "scene_library": {},
            "scene_store_loaded": False,
        },
    )


async def ensure_scene_library_loaded(hass: HomeAssistant) -> dict[str, Any]:
    """Load persisted scene metadata once per HA process."""
    domain_data = ensure_domain_data(hass)
    if domain_data["scene_store_loaded"]:
        return domain_data["scene_library"]

    store_path = Path(hass.config.config_dir) / SCENE_STORE_FILE
    library = await hass.async_add_executor_job(_read_scene_store, store_path)
    domain_data["scene_library"] = library
    domain_data["scene_store_loaded"] = True
    return library


async def restore_stored_scenes(hass: HomeAssistant) -> None:
    """Recreate dynamic scenes from persisted metadata."""
    library = await ensure_scene_library_loaded(hass)
    for scene in library.values():
        entities = scene.get("entities", {})
        scene_id = scene.get("scene_id")
        if scene_id and entities:
            await _create_or_update_scene(hass, scene_id, entities)


async def publish_agent_state(hass: HomeAssistant, runtime: dict[str, Any]) -> None:
    """Expose current agent status through a state entity and MQTT."""
    pending = runtime.get("pending_proposal") or {}
    library = ensure_domain_data(hass)["scene_library"]
    payload = {
        "pending_proposal_id": pending.get("proposal_id"),
        "pending_scene_name": pending.get("scene_name"),
        "pending_summary": pending.get("summary"),
        "pending_operations": pending.get("operations", []),
        "pending_rejected_operations": pending.get("rejected_operations", []),
        "pending_safety_notes": pending.get("safety_notes", []),
        "last_request_type": runtime.get("agent_last_request_type"),
        "last_response": runtime.get("agent_last_response"),
        "last_scene_applied": runtime.get("last_scene_applied"),
        "last_scene_entity_id": runtime.get("last_scene_entity_id") or "",
        "entity_catalog_summary": runtime.get("entity_catalog_summary", {}),
        "stored_scenes": sorted(scene.get("name", scene_id) for scene_id, scene in library.items()),
        "stored_scenes_count": len(library),
        "updated_at": _now_iso(),
    }
    state = "awaiting_confirmation" if pending.get("proposal_id") else "idle"
    hass.states.async_set("sensor.homeai_agent", state, payload)
    await mqtt.async_publish(
        hass,
        runtime["config"][CONF_AGENT_STATUS_TOPIC],
        json.dumps({"state": state, **payload}, ensure_ascii=False),
        qos=1,
    )


async def publish_ai_provider_state(hass: HomeAssistant, runtime: dict[str, Any]) -> None:
    """Expose AI provider health as a lightweight Home Assistant state."""
    provider_state = runtime.setdefault("ai_provider_state", {})
    config = runtime["config"]
    state = str(provider_state.get("state") or "disabled")
    payload = {
        "provider": provider_state.get("provider")
        or config.get(CONF_AI_PROVIDER, AI_PROVIDER_DISABLED),
        "fallback_provider": config.get(CONF_AI_FALLBACK_PROVIDER, AI_PROVIDER_DISABLED),
        "base_url": config.get(CONF_AI_BASE_URL, ""),
        "model": provider_state.get("model") or config.get(CONF_AI_MODEL, ""),
        "last_error": provider_state.get("last_error", ""),
        "last_elapsed_ms": provider_state.get("last_elapsed_ms", 0),
        "last_success": provider_state.get("last_success"),
        "updated_at": provider_state.get("updated_at") or _now_iso(),
    }
    hass.states.async_set("sensor.homeai_ai_provider", state, payload)


def _assist_request_text_implies_scene_suggest(text: str) -> bool:
    """Broad Assist intent '帮我 {command}' maps kind=request -> get_context.

    Phrases like '帮我创建场景' must generate a draft (suggest_scene), not only dump context.
    """
    t = (text or "").strip()
    if len(t) < 2:
        return False
    deny = (
        "列出",
        "有哪些",
        "列出所有",
        "几个场景",
        "什么场景",
        "可用场景",
        "全部场景",
        "打开场景",
        "激活场景",
        "切换场景",
        "执行场景",
        "运行场景",
    )
    if any(x in t for x in deny):
        return False
    if re.search(r"(创建|新建|设计|生成|规划|建立|做一?个|编一?个).{0,12}场景", t):
        return True
    if re.search(r"场景.{0,10}(创建|新建|设计|生成|规划|做|弄)", t):
        return True
    if any(x in t for x in ("做个场景", "配个场景", "搭配场景", "配一套场景")):
        return True
    if "智能场景" in t and re.search(r"(创建|新建|设计|生成|帮我|做一个|做一)", t):
        return True
    tl = t.lower()
    if re.search(
        r"\b(create|make|build|design|generate|plan)\s+.{0,16}\bscene\b",
        tl,
    ):
        return True
    if re.search(r"\bscene\b.{0,12}\b(create|make|build)\b", tl):
        return True
    return False


def _assist_request_text_implies_schedule_scenes(text: str) -> bool:
    """Detect timed scene activation requests routed from Assist '帮我 {command}'."""
    t = (text or "").strip()
    if len(t) < 6:
        return False
    schedule_kw = (
        "预设",
        "预定",
        "定时",
        "点钟",
        "明天",
        "后天",
        "明早",
        "明晚",
        "早上",
        "上午",
        "中午",
        "下午",
        "晚上",
        "夜里",
        "几点",
        "启动",
        "执行",
        "运行",
        "开启",
    )
    scene_kw = (
        "场景",
        "离家",
        "回家",
        "出门",
        "到家",
        "睡觉",
        "睡眠",
        "看电影",
        "观影",
        "聚餐",
        "行程",
        "安排",
    )
    has_time = bool(re.search(r"\d{1,2}\s*点", t)) or any(k in t for k in schedule_kw)
    has_marker = any(k in t for k in scene_kw)
    return has_time and has_marker


def _strip_assist_command_prefix(text: str) -> str:
    """Remove leading Assist wrappers like 帮我 / 请."""
    t = (text or "").strip()
    for prefix in ("请帮我", "麻烦帮我", "帮我", "请"):
        if t.startswith(prefix):
            t = t[len(prefix) :].strip()
    return t


def _assist_request_text_implies_activate_scene(text: str) -> bool:
    """Route「开启雨天傍晚归家」to scene activation, not device wildcard."""
    t = (text or "").strip()
    if not re.search(r"(?:启动|开启|执行|运行|打开)", t):
        return False
    if _assist_request_text_implies_schedule_scenes(t):
        return False
    if re.search(r"\d{1,2}\s*点", t):
        return False
    if text_implies_scene_design(t):
        return False
    if any(x in t for x in ("灯", "窗帘", "空调", "取暖器", "暖气")):
        return False
    return True


def text_implies_trip_planning(text: str) -> bool:
    """Day plan / itinerary — not a weather-only query."""
    t = (text or "").strip()
    if len(t) < 8:
        return False
    if text_implies_scene_design(t):
        return False
    if _assist_request_text_implies_schedule_scenes(t):
        return False
    if any(k in t for k in ("行程", "出行计划", "旅行计划")):
        return True
    trip_markers = ("出门", "回来", "到家", "聚餐", "聚会", "看电影", "观影")
    plan_markers = ("规划", "安排", "制定", "计划", "帮我")
    if any(k in t for k in plan_markers) and any(k in t for k in trip_markers):
        return True
    if "明天" in t and any(k in t for k in trip_markers) and "天气" not in t:
        return True
    return False


def _extract_scene_activate_name(text: str) -> str | None:
    """Parse 开启/启动 + scene name from utterance."""
    t = (text or "").strip()
    m = re.match(
        r"^(?:请|帮我|麻烦)?(?:启动|开启|执行|运行|打开)(?:一下|下)?\s*(.+?)(?:场景)?[。.!！?？]*$",
        t,
    )
    if not m:
        return None
    name = m.group(1).strip()
    if len(name) < 2:
        return None
    return name


async def try_activate_scene_from_text(hass: HomeAssistant, text: str) -> str | None:
    """Activate a scene by friendly name when user says 开启某某场景."""
    name = _extract_scene_activate_name(text)
    if not name:
        return None
    entity_id = _find_scene_entity_id(hass, name)
    if not entity_id:
        return f"没有找到名为「{name}」的场景，请检查名称或先在设置→实体中查看。"
    await hass.services.async_call(
        "scene",
        "turn_on",
        {"entity_id": entity_id},
        blocking=False,
    )
    state = hass.states.get(entity_id)
    label = (
        state.attributes.get("friendly_name", entity_id) if state else entity_id
    )
    return f"好的，已启动「{label}」。"


def _assist_request_text_implies_device_control(text: str) -> bool:
    """Route Assist '帮我 开取暖器' to direct execution instead of get_context."""
    from .conversation_router import has_control_verb

    t = (text or "").strip()
    if not has_control_verb(t):
        return False
    if text_implies_weather_query(t) or text_implies_scene_design(t):
        return False
    if text_implies_trip_planning(t):
        return False
    if _assist_request_text_implies_schedule_scenes(t):
        return False
    if _assist_request_text_implies_activate_scene(t):
        return False
    if _assist_request_text_implies_scene_suggest(t):
        return False
    if any(x in t for x in ("上下文", "环境怎么样", "家里怎么样", "当前情况")):
        return False
    return True


async def _execute_device_control(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Execute a single-device control parsed from natural language."""
    from .conversation_router import (
        build_fast_clarification,
        is_ambiguous_control,
        parse_simple_action,
    )

    raw = str(payload.get("text") or payload.get("hint") or "").strip()
    text = _strip_assist_command_prefix(raw)
    scene_reply = await try_activate_scene_from_text(hass, raw)
    if scene_reply:
        return _response("execute_control", session_id, "executed", scene_reply)
    scene_reply = await try_activate_scene_from_text(hass, text)
    if scene_reply:
        return _response("execute_control", session_id, "executed", scene_reply)
    catalog = _build_entity_capability_catalog(hass)
    entities = catalog.get("controllable_entities", [])
    action = parse_simple_action(text, entities)
    if action:
        entity_id = str(action["entity_id"])
        domain = entity_id.split(".", 1)[0]
        service = str(action["service"])
        data = build_homeassistant_service_data(
            domain, service, action.get("data") or {}
        )
        service_data: dict[str, Any] = {"entity_id": entity_id}
        if data:
            service_data.update(data)
        try:
            await hass.services.async_call(
                domain, service, service_data, blocking=False
            )
        except Exception as exc:
            _LOGGER.exception("HomeAI device control failed: %s", exc)
            return _error_response(
                "execute_control", session_id, f"执行失败：{exc}"
            )
        return _response(
            "execute_control",
            session_id,
            "executed",
            str(action.get("reply") or "好的，已执行。"),
            entity_id=entity_id,
            service=service,
        )

    if is_ambiguous_control(text, entities):
        question, options, _ctx = build_fast_clarification(text, entities)
        lines = [question]
        if options:
            lines.extend(f"{idx}. {label}" for idx, label in enumerate(options, 1))
        return _response("execute_control", session_id, "clarify", "\n".join(lines))

    return _error_response(
        "execute_control",
        session_id,
        "没能识别要操作哪个设备。请说完整名称，例如「打开客厅取暖器」。",
    )


_SCENE_HINTS_ORDERED: tuple[str, ...] = (
    "离家场景",
    "回家场景",
    "睡眠场景",
    "看电视场景",
    "观影场景",
    "离家",
    "回家",
    "睡眠",
    "看电视",
    "观影",
)


def _extract_scene_hint_from_window(window: str) -> str:
    for hint in _SCENE_HINTS_ORDERED:
        if hint in window:
            return hint
    return ""


def _extract_scene_hint_near(text: str, anchor_end: int) -> str:
    """Pick the scene hint closest after a matched time (avoids wrong 离家/回家)."""
    for radius in (45, 30, 20):
        forward = text[anchor_end : min(len(text), anchor_end + radius)]
        for hint in _SCENE_HINTS_ORDERED:
            if hint in forward:
                return hint
        backward = text[max(0, anchor_end - radius) : anchor_end]
        for hint in _SCENE_HINTS_ORDERED:
            if hint in backward:
                return hint
    return _extract_scene_hint_from_window(
        text[max(0, anchor_end - 35) : min(len(text), anchor_end + 35)]
    )


# Activity words in itineraries → built-in scene name token (None = no scene automation).
_SCHEDULE_ACTIVITY_TO_SCENE: tuple[tuple[str, str | None], ...] = (
    ("看电影", "看电视"),
    ("看电视", "看电视"),
    ("观影", "观影"),
    ("出门", "离家"),
    ("外出", "离家"),
    ("睡觉", "睡眠"),
    ("睡眠", "睡眠"),
    ("回家", "回家"),
    ("到家", "回家"),
    ("离家", "离家"),
    ("聚餐", "__create__"),
    ("吃饭", "__create__"),
    ("聚会", "__create__"),
)

# Rule-based presets when scheduling activities without an existing scene.
_ACTIVITY_SCENE_SPECS: dict[str, dict[str, Any]] = {
    "聚餐": {
        "scene_name": "聚餐场景",
        "summary": "暖色灯光与舒适室温，适合在家聚餐",
        "rules": (
            {
                "domain": "light",
                "service": "turn_on",
                "data": {"brightness_pct": 75, "color_temp_kelvin": 3000},
            },
            {
                "domain": "climate",
                "service": "set_temperature",
                "data": {"temperature": 24, "hvac_mode": "heat"},
            },
        ),
    },
    "吃饭": {
        "scene_name": "聚餐场景",
        "summary": "暖色灯光与舒适室温，适合用餐",
        "rules": (
            {
                "domain": "light",
                "service": "turn_on",
                "data": {"brightness_pct": 70, "color_temp_kelvin": 3000},
            },
        ),
    },
    "聚会": {
        "scene_name": "聚会场景",
        "summary": "明亮暖光，适合会客聚会",
        "rules": (
            {
                "domain": "light",
                "service": "turn_on",
                "data": {"brightness_pct": 85, "color_temp_kelvin": 3200},
            },
            {
                "domain": "climate",
                "service": "set_temperature",
                "data": {"temperature": 24, "hvac_mode": "heat"},
            },
        ),
    },
}


def _extract_schedule_scene_hint(
    text: str, anchor_start: int, anchor_end: int
) -> str | None:
    """Map 9点出门 / 9点看电影 to the right scene (not every slot → 回家)."""
    for radius in (40, 28, 18):
        forward = text[anchor_end : min(len(text), anchor_end + radius)]
        backward = text[max(0, anchor_start - radius) : anchor_start]
        for chunk in (forward, backward):
            for keyword, hint in _SCHEDULE_ACTIVITY_TO_SCENE:
                if keyword in chunk:
                    if hint == "__create__":
                        return None
                    return hint
    named = _extract_scene_hint_near(text, anchor_end)
    return named or None


def _extract_schedule_activity_keyword(
    text: str, anchor_start: int, anchor_end: int
) -> str | None:
    """Return 聚餐/聚会等 when the slot should auto-create a scene."""
    for radius in (40, 28, 18):
        forward = text[anchor_end : min(len(text), anchor_end + radius)]
        backward = text[max(0, anchor_start - radius) : anchor_start]
        for chunk in (forward, backward):
            for keyword in _ACTIVITY_SCENE_SPECS:
                if keyword in chunk:
                    return keyword
    return None


def _build_activity_scene_operations(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    activity: str,
) -> tuple[str, str, list[dict[str, Any]]]:
    """Build safe operations for an activity scene from home entity catalog."""
    spec = _ACTIVITY_SCENE_SPECS.get(activity) or _ACTIVITY_SCENE_SPECS["聚餐"]
    scene_name = str(spec["scene_name"])
    summary = str(spec.get("summary") or f"{activity}氛围")
    catalog = _build_entity_capability_catalog(hass)
    controllable = catalog.get("controllable_entities", [])
    by_domain: dict[str, list[dict[str, Any]]] = {}
    for item in controllable:
        by_domain.setdefault(str(item.get("domain") or ""), []).append(item)

    operations: list[dict[str, Any]] = []
    for rule in spec.get("rules", ()):
        domain = str(rule.get("domain") or "")
        candidates = by_domain.get(domain, [])
        if domain == "switch":
            candidates = [c for c in candidates if _is_comfort_switch(c)]
        if not candidates and domain == "light":
            area_id = runtime.get("config", {}).get(CONF_LIGHTS_AREA_ID)
            if area_id:
                for entity_id in _entities_for_area(hass, area_id, {"light"}):
                    state = hass.states.get(entity_id)
                    if state:
                        candidates.append(
                            {
                                "entity_id": entity_id,
                                "domain": "light",
                                "name": state.attributes.get(
                                    "friendly_name", entity_id
                                ),
                            }
                        )
        for item in candidates[:2]:
            operations.append(
                {
                    "domain": domain,
                    "service": str(rule.get("service") or "turn_on"),
                    "target": {"entity_id": item["entity_id"]},
                    "data": deepcopy(rule.get("data") or {}),
                }
            )
    return scene_name, summary, operations


async def _ensure_activity_scene(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    activity: str,
) -> str | None:
    """Create or reuse a dynamic scene for 聚餐/聚会等活动."""
    spec = _ACTIVITY_SCENE_SPECS.get(activity)
    if not spec:
        return None
    scene_name = str(spec["scene_name"])
    existing = _find_scene_entity_id(hass, scene_name)
    if existing:
        return existing

    _scene_name, summary, operations = _build_activity_scene_operations(
        hass, runtime, activity
    )
    if not operations:
        _LOGGER.warning("HomeAI: no devices for auto activity scene %s", activity)
        return None

    entities = _build_scene_entities(hass, runtime, operations)
    if not entities:
        return None

    library = ensure_domain_data(hass)["scene_library"]
    scene_id = _make_scene_id(scene_name, set(library.keys()))
    await _finalize_homeai_scene(hass, scene_id, scene_name, entities)
    library[scene_id] = {
        "scene_id": scene_id,
        "entity_id": f"scene.{scene_id}",
        "name": scene_name,
        "summary": summary,
        "entities": entities,
        "operations": operations,
        "auto_activity": activity,
        "created_at": _now_iso(),
        "updated_at": _now_iso(),
    }
    await _persist_scene_library(hass, library)
    return f"scene.{scene_id}"


def _resolve_schedule_hour_with_context(
    hour: int, period: str, text: str, match: re.Match[str]
) -> int:
    """Resolve 7点/9点/11点 in evening itineraries to 19:00/21:00/23:00."""
    resolved = _resolve_schedule_hour(hour, period)
    if period:
        return resolved
    before = text[max(0, match.start() - 8) : match.start()]
    if re.search(r"(早上|上午|早晨|清晨|明早)", before):
        return resolved
    after = text[match.end() : min(len(text), match.end() + 14)]
    if any(k in after for k in ("出门", "外出")):
        return resolved
    if resolved >= 12:
        return resolved
    evening_idx = max(text.rfind("晚上", 0, match.start()), text.rfind("夜里", 0, match.start()))
    if evening_idx >= 0 and match.start() > evening_idx and resolved <= 11:
        return resolved + 12
    if resolved <= 11 and any(x in text for x in ("晚上", "夜里", "傍晚")):
        if "早上" not in before and "上午" not in before:
            return resolved + 12
    return resolved


def _resolve_schedule_hour(hour: int, period: str) -> int:
    period = period or ""
    if any(x in period for x in ("下午", "傍晚", "晚上", "夜里", "明晚", "今晚")):
        if 1 <= hour <= 11:
            return hour + 12
    if "中午" in period and hour <= 11:
        return 12 if hour < 11 else hour
    return hour


def _parse_schedule_day_offset(day_token: str, period: str) -> int:
    day_token = day_token or ""
    period = period or ""
    if day_token in ("后天",):
        return 2
    if day_token in ("明天", "明日") or any(x in period for x in ("明晚", "明早")):
        return 1
    if day_token in ("今天", "今日", "今晚", "今早"):
        return 0
    if "明" in day_token or "明" in period:
        return 1
    return 1


def _parse_schedule_entries_from_text(
    text: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Parse Chinese phrases like '明天早上7点出门，晚上6点回家'."""
    entries: list[dict[str, Any]] = []
    skipped_notes: list[str] = []
    pattern = re.compile(
        r"(?P<day>明天|后天|今天|今日|明日)?"
        r"(?P<period>明晚|今晚|明早|今早|早上|上午|中午|下午|傍晚|晚上|夜里|早晨|清晨)?"
        r"[^，,；;\d]*?"
        r"(?P<hour>\d{1,2})\s*点"
        r"(?:\s*(?P<minute>\d{1,2})\s*分)?"
    )
    for match in pattern.finditer(text):
        hour = int(match.group("hour"))
        minute = int(match.group("minute") or 0)
        period = match.group("period") or ""
        day_token = match.group("day") or ""
        hour = _resolve_schedule_hour_with_context(hour, period, text, match)
        day_offset = _parse_schedule_day_offset(day_token, period)
        scene_hint = _extract_schedule_scene_hint(text, match.start(), match.end())
        auto_activity = _extract_schedule_activity_keyword(
            text, match.start(), match.end()
        )
        if not scene_hint and not auto_activity:
            continue
        run_at = datetime.now().replace(
            second=0, microsecond=0
        ) + timedelta(days=day_offset)
        run_at = run_at.replace(hour=hour, minute=minute)
        if run_at <= datetime.now():
            run_at += timedelta(days=1)
        entry: dict[str, Any] = {
            "run_at": run_at,
            "label": run_at.strftime("%m月%d日 %H:%M"),
        }
        if auto_activity:
            entry["auto_activity"] = auto_activity
            entry["scene_hint"] = _ACTIVITY_SCENE_SPECS[auto_activity]["scene_name"]
        else:
            entry["scene_hint"] = scene_hint
        entries.append(entry)

    deduped: dict[tuple[datetime, str, str], dict[str, Any]] = {}
    for entry in entries:
        key = (
            entry["run_at"],
            str(entry.get("scene_hint") or ""),
            str(entry.get("auto_activity") or ""),
        )
        deduped[key] = entry
    result = sorted(deduped.values(), key=lambda item: item["run_at"])
    return result, skipped_notes


def _resolve_scheduled_scene_entity(
    hass: HomeAssistant, runtime: dict[str, Any], scene_hint: str
) -> str | None:
    config = runtime.get("config", {})
    if "离家" in scene_hint:
        candidates = [
            config.get(CONF_LEAVING_SCENE),
            _find_scene_entity_id(hass, "离家场景"),
            _find_scene_entity_id(hass, "离家"),
        ]
    elif "回家" in scene_hint:
        candidates = [
            config.get(CONF_HOMECOMING_SCENE),
            _find_scene_entity_id(hass, "回家场景"),
            _find_scene_entity_id(hass, "回家"),
        ]
    else:
        candidates = [_find_scene_entity_id(hass, scene_hint)]

    for entity_id in candidates:
        if entity_id and hass.states.get(entity_id):
            return entity_id
    return None


def _schedule_automation_dict(
    autom_id: str,
    alias: str,
    run_at: datetime,
    scene_entity_id: str,
) -> dict[str, Any]:
    """Build one-shot scene automation as YAML-friendly dict."""
    date_str = run_at.date().isoformat()
    time_str = run_at.strftime("%H:%M:%S")
    entity_automation = f"automation.{autom_id}"
    return {
        "id": autom_id,
        "alias": alias,
        "description": "由 HomeAI 创建的一次性场景定时（执行后自动关闭）",
        "mode": "single",
        "trigger": [{"platform": "time", "at": time_str}],
        "condition": [
            {
                "condition": "template",
                "value_template": (
                    f"{{{{ now().strftime('%Y-%m-%d') == '{date_str}' }}}}"
                ),
            },
        ],
        "action": [
            {
                "service": "scene.turn_on",
                "target": {"entity_id": scene_entity_id},
            },
            {
                "service": "automation.turn_off",
                "target": {"entity_id": entity_automation},
            },
        ],
    }


def _append_schedule_automation_package(path: Path, item: dict[str, Any]) -> None:
    """Append automation to packages/homeai_scheduled.yaml."""
    import yaml
    from homeassistant.util.yaml import load_yaml

    data: dict[str, Any] = {"automation": []}
    if path.exists():
        loaded = load_yaml(path)
        if isinstance(loaded, dict) and isinstance(loaded.get("automation"), list):
            data = loaded
        elif isinstance(loaded, list):
            data = {"automation": loaded}
    automations = data.setdefault("automation", [])
    automations.append(item)
    path.write_text(
        yaml.dump(
            data,
            allow_unicode=True,
            default_flow_style=False,
            sort_keys=False,
        ),
        encoding="utf-8",
    )


async def _create_one_shot_scene_automation(
    hass: HomeAssistant,
    alias: str,
    run_at: datetime,
    scene_entity_id: str,
) -> str:
    """Create a one-shot automation that runs a scene once at run_at (local time)."""
    autom_id = f"homeai_schedule_{uuid.uuid4().hex[:8]}"
    entity_automation = f"automation.{autom_id}"
    autom_config = _schedule_automation_dict(
        autom_id, alias, run_at, scene_entity_id
    )

    if hass.services.has_service("automation", "create"):
        modern = {
            **autom_config,
            "triggers": autom_config["trigger"],
            "conditions": autom_config["condition"],
            "actions": autom_config["action"],
        }
        modern.pop("trigger", None)
        modern.pop("condition", None)
        modern.pop("action", None)
        try:
            await hass.services.async_call(
                "automation",
                "create",
                modern,
                blocking=True,
            )
            return entity_automation
        except Exception as exc:
            _LOGGER.debug("automation.create failed, using YAML: %s", exc)

    pkg_dir = Path(hass.config.path("packages"))
    pkg_dir.mkdir(parents=True, exist_ok=True)
    pkg_path = pkg_dir / "homeai_scheduled.yaml"

    def _write() -> None:
        _append_schedule_automation_package(pkg_path, autom_config)

    await hass.async_add_executor_job(_write)

    try:
        await hass.services.async_call("automation", "reload", blocking=True)
    except Exception as exc:
        _LOGGER.warning("automation.reload after schedule write: %s", exc)

    return entity_automation


async def schedule_scene_activations_from_text(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    text: str,
    session_id: str,
) -> dict[str, Any]:
    """Parse natural language and create one-shot scene automations."""
    entries, skipped_notes = _parse_schedule_entries_from_text(text)

    if not entries:
        if skipped_notes:
            return _response(
                "schedule_scenes",
                session_id,
                "partial",
                "以下时间点未绑定场景，未创建自动化：\n"
                + "\n".join(f"• {n}" for n in skipped_notes),
            )
        return _error_response(
            "schedule_scenes",
            session_id,
            "没能识别定时与场景。请这样说：明天早上7点出门，晚上6点回家，9点启动睡眠场景。",
        )

    created_lines: list[str] = []
    errors: list[str] = []
    created_automations: list[str] = []

    for entry in entries:
        scene_hint = str(entry.get("scene_hint") or "")
        run_at: datetime = entry["run_at"]
        auto_activity = str(entry.get("auto_activity") or "")
        created_scene = False
        if auto_activity:
            scene_entity = await _ensure_activity_scene(hass, runtime, auto_activity)
            created_scene = scene_entity is not None
        else:
            scene_entity = _resolve_scheduled_scene_entity(hass, runtime, scene_hint)
        if not scene_entity:
            if auto_activity:
                errors.append(
                    f"{entry['label']} 未能自动创建「{_ACTIVITY_SCENE_SPECS.get(auto_activity, {}).get('scene_name', auto_activity)}」（家中可能没有可用灯光/空调）"
                )
            else:
                errors.append(f"未找到与「{scene_hint}」对应的场景实体")
            continue

        state = hass.states.get(scene_entity)
        scene_label = (
            state.attributes.get("friendly_name", scene_entity) if state else scene_entity
        )
        alias = f"HomeAI {entry['label']} {scene_label}"
        try:
            automation_id = await _create_one_shot_scene_automation(
                hass, alias, run_at, scene_entity
            )
            created_automations.append(automation_id)
            auto_note = "（已自动创建场景）" if created_scene else ""
            created_lines.append(
                f"• {entry['label']} 启动「{scene_label}」{auto_note}（{scene_entity}）"
                f" — 自动化 {automation_id}"
            )
        except Exception as exc:
            _LOGGER.warning("Failed to create schedule automation: %s", exc)
            errors.append(f"{entry['label']} {scene_label}：{exc}")

    if not created_lines:
        detail = "；".join(errors) if errors else "创建失败"
        return _error_response("schedule_scenes", session_id, f"未能创建定时任务：{detail}")

    message = "已创建以下一次性定时（到点执行场景后会自动关闭该自动化）：\n" + "\n".join(
        created_lines
    )
    if skipped_notes:
        message += "\n\n以下仅记入行程（无场景自动化）：\n" + "\n".join(
            f"• {n}" for n in skipped_notes
        )
    if errors:
        message += "\n\n以下未能创建：\n" + "\n".join(f"• {e}" for e in errors)

    return _response(
        "schedule_scenes",
        session_id,
        "scheduled",
        message,
        automations=created_automations,
        schedules=created_lines,
    )


async def _schedule_scene_activations(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    text = str(payload.get("text") or payload.get("hint") or "").strip()
    return await schedule_scene_activations_from_text(hass, runtime, text, session_id)


async def handle_agent_request(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    intent_handler: IntentHandler,
    *,
    publish_result: bool = True,
) -> dict[str, Any]:
    """Handle one structured agent request."""
    await ensure_scene_library_loaded(hass)

    payload = dict(payload)
    text = str(payload.get("text") or "").strip()
    if text and not str(payload.get("hint") or "").strip():
        payload["hint"] = text

    request_type = str(payload.get("request_type") or payload.get("kind") or "").strip()
    assist_kind_map = {
        "weather": "weather_summary",
        "suggest": "suggest_scene",
        "confirm": "apply_draft",
        "cancel": "cancel_draft",
        "modify": "modify_draft",
        "request": "get_context",
        "activate_scene": "activate_scene",
    }
    if request_type in assist_kind_map:
        request_type = assist_kind_map[request_type]

    raw_assist_kind = str(payload.get("kind") or "").strip()
    if raw_assist_kind == "request" and request_type == "get_context":
        if _assist_request_text_implies_schedule_scenes(text):
            request_type = "schedule_scenes"
        elif text_implies_scene_design(text) or _assist_request_text_implies_scene_suggest(
            text
        ):
            request_type = "suggest_scene"
        elif text_implies_trip_planning(text):
            request_type = "trip_plan"
        elif text_implies_weather_query(text):
            request_type = "weather_forecast"
        elif _assist_request_text_implies_activate_scene(text):
            request_type = "activate_scene"
        elif _assist_request_text_implies_device_control(text):
            request_type = "execute_control"

    session_id = str(payload.get("session_id") or uuid.uuid4().hex)
    runtime["agent_last_request_type"] = request_type

    if request_type == "execute_control":
        response = await _execute_device_control(hass, runtime, payload, session_id)
    elif request_type == "activate_scene":
        scene_name = str(
            payload.get("scene_name") or _extract_scene_activate_name(text) or text
        ).strip()
        payload = {**payload, "scene_name": scene_name}
        response = await _activate_scene_by_name(hass, runtime, payload, session_id)
    elif request_type == "trip_plan":
        response = await _handle_trip_plan_request(hass, runtime, payload, session_id)
    elif request_type == "get_context":
        response = await _build_context_response(hass, runtime, payload, session_id)
    elif request_type in ("weather_summary", "weather_forecast"):
        response = await _build_weather_forecast_response(hass, payload, session_id)
    elif request_type == "weather_advice":
        response = await _build_weather_advice_response(hass, payload, session_id)
    elif request_type == "list_scenes":
        response = await _build_scene_list_response(hass, runtime, payload, session_id)
    elif request_type == "draft_scene":
        response = await _draft_scene(hass, runtime, payload, session_id, merge=False)
    elif request_type == "modify_draft":
        response = await _draft_scene(hass, runtime, payload, session_id, merge=True)
    elif request_type == "apply_draft":
        response = await _apply_scene_draft(hass, runtime, payload, session_id)
    elif request_type == "cancel_draft":
        response = await _cancel_scene_draft(hass, runtime, payload, session_id)
    elif request_type == "suggest_scene":
        response = await _suggest_scene(hass, runtime, payload, session_id)
    elif request_type == "refine_scene_draft":
        response = await _refine_scene_draft(hass, runtime, payload, session_id)
    elif request_type == "activate_scene":
        response = await _activate_scene_by_name(hass, runtime, payload, session_id)
    elif request_type == "schedule_scenes":
        response = await _schedule_scene_activations(hass, runtime, payload, session_id)
    elif request_type == "execute_intent":
        intent = str(payload.get("intent") or "").strip()
        if not intent:
            response = _error_response(request_type, session_id, "缺少 intent，无法执行。")
        else:
            await intent_handler(
                hass,
                runtime,
                {
                    "intent": intent,
                    "person": payload.get("person", "主人"),
                    "source": payload.get("source", "agent"),
                    "timestamp": payload.get("timestamp", _now_iso()),
                },
            )
            response = _response(
                request_type,
                session_id,
                "executed",
                _intent_success_message(intent),
                intent=intent,
            )
    else:
        response = _error_response(request_type, session_id, f"不支持的请求类型：{request_type or 'unknown'}")

    runtime["agent_last_response"] = response.get("message")
    await publish_agent_state(hass, runtime)
    await publish_ai_provider_state(hass, runtime)
    if publish_result:
        await _publish_agent_response(hass, runtime, response)
        msg = response.get("message")
        if msg:
            await _publish_agent_speech(hass, session_id, str(msg))
    return response


def _read_scene_store(path: Path) -> dict[str, Any]:
    """Read persisted scene metadata from disk."""
    if not path.exists():
        return {}

    try:
        content = path.read_text(encoding="utf-8")
        data = json.loads(content)
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        _LOGGER.exception("Failed to read HomeAI scene store from %s", path)
        return {}


def _write_scene_store(path: Path, library: dict[str, Any]) -> None:
    """Persist scene metadata to disk."""
    path.write_text(
        json.dumps(library, ensure_ascii=False, indent=2, sort_keys=True),
        encoding="utf-8",
    )


def _now_iso() -> str:
    """Return a local ISO timestamp."""
    return datetime.now().isoformat()


def _response(
    request_type: str,
    session_id: str,
    status: str,
    message: str,
    **extra: Any,
) -> dict[str, Any]:
    """Build one structured response payload."""
    return {
        "request_type": request_type,
        "session_id": session_id,
        "status": status,
        "message": message,
        "timestamp": _now_iso(),
        **extra,
    }


def _error_response(request_type: str, session_id: str, message: str) -> dict[str, Any]:
    """Build one error response payload."""
    return _response(request_type, session_id, "error", message)


async def _publish_agent_response(
    hass: HomeAssistant, runtime: dict[str, Any], response: dict[str, Any]
) -> None:
    """Publish one response to the configured MQTT topic tree."""
    topic_kind = "proposal" if response.get("proposal_id") else "result"
    topic = f"{runtime['config'][CONF_AGENT_RESULT_TOPIC_PREFIX]}/{topic_kind}"
    await mqtt.async_publish(hass, topic, json.dumps(response, ensure_ascii=False), qos=1)


async def _publish_agent_speech(
    hass: HomeAssistant, session_id: str, text: str
) -> None:
    """Publish short text for Assist intent_script wait_for_trigger on homeai/agent/speech."""
    if not text.strip():
        return
    await mqtt.async_publish(
        hass,
        DEFAULT_AGENT_SPEECH_TOPIC,
        json.dumps({"session_id": session_id, "text": text}, ensure_ascii=False),
        qos=1,
    )


async def _build_context_response(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Return a compact environment context for the agent."""
    context = await _build_context_payload(hass, runtime, payload)
    return _response(
        "get_context",
        session_id,
        "ok",
        "已整理当前环境上下文。",
        context=context,
    )


async def _build_context_payload(
    hass: HomeAssistant, runtime: dict[str, Any], payload: dict[str, Any]
) -> dict[str, Any]:
    """Build the environment context shared by rule and AI flows."""
    scenes = await _list_scene_catalog(hass)
    entity_catalog = _build_entity_capability_catalog(hass)
    runtime["entity_catalog_summary"] = _entity_catalog_summary(entity_catalog)
    return {
        "presence_state": runtime["state"],
        "hour": datetime.now().hour,
        "weather": _weather_snapshot(hass),
        "lights": _entity_snapshot(
            hass,
            _entities_for_area(hass, runtime["config"][CONF_LIGHTS_AREA_ID], {"light"}),
        ),
        "covers": _entity_snapshot(
            hass,
            _entities_for_area(hass, runtime["config"][CONF_COVERS_AREA_ID], {"cover"}),
        ),
        "scenes": scenes,
        "entity_catalog": entity_catalog,
        "safety_policy": {
            "auto_execute_domains": sorted(AUTO_EXECUTE_DOMAINS),
            "scene_state_domains": sorted(SCENE_STATE_DOMAINS),
            "high_risk_domains": sorted(HIGH_RISK_DOMAINS),
            "rule": "Only use entity_id values from entity_catalog.controllable_entities for executable operations.",
        },
        "hint": payload.get("hint", ""),
    }


def _build_entity_capability_catalog(hass: HomeAssistant) -> dict[str, Any]:
    """Build a compact, safety-classified catalog of Home Assistant entities."""
    entity_registry = er.async_get(hass)
    device_registry = dr.async_get(hass)
    area_registry = ar.async_get(hass)
    areas = {
        area.id: {"area_id": area.id, "name": area.name}
        for area in area_registry.async_list_areas()
    }

    catalog: dict[str, Any] = {
        "areas": sorted(areas.values(), key=lambda item: item["name"]),
        "controllable_entities": [],
        "scene_entities": [],
        "context_entities": [],
        "high_risk_entities": [],
    }

    for state in hass.states.async_all():
        entity_id = state.entity_id
        domain = entity_id.split(".", 1)[0]
        registry_entry = entity_registry.async_get(entity_id)
        if registry_entry and registry_entry.disabled_by is not None:
            continue

        device = (
            device_registry.async_get(registry_entry.device_id)
            if registry_entry and registry_entry.device_id
            else None
        )
        area_id = _entity_area_id(registry_entry, device)
        item = {
            "entity_id": entity_id,
            "domain": domain,
            "name": _entity_display_name(state, registry_entry, device),
            "area_id": area_id,
            "area_name": areas.get(area_id, {}).get("name", ""),
            "state": state.state,
            "device_name": _device_name(device),
            "supported_features": state.attributes.get("supported_features", 0),
        }

        risk_reason = _high_risk_reason(item)
        if risk_reason:
            item["risk_reason"] = risk_reason
            _catalog_append(catalog["high_risk_entities"], item)
        elif domain == "scene":
            _catalog_append(catalog["scene_entities"], item)
            _catalog_append(catalog["controllable_entities"], item)
        elif domain == "switch" and _is_comfort_switch(item):
            item["comfort_device"] = True
            _catalog_append(catalog["controllable_entities"], item)
        elif domain in AUTO_EXECUTE_DOMAINS:
            _catalog_append(catalog["controllable_entities"], item)
        elif domain in CONTEXT_ONLY_DOMAINS:
            _catalog_append(catalog["context_entities"], item)

    return catalog


def _entity_catalog_summary(catalog: dict[str, Any]) -> dict[str, int]:
    """Return counts suitable for state attributes."""
    return {
        "areas": len(catalog.get("areas", [])),
        "controllable_entities": len(catalog.get("controllable_entities", [])),
        "scene_entities": len(catalog.get("scene_entities", [])),
        "context_entities": len(catalog.get("context_entities", [])),
        "high_risk_entities": len(catalog.get("high_risk_entities", [])),
    }


def _time_period_zh(hour: int) -> str:
    if 0 <= hour < 6:
        return "凌晨"
    if 6 <= hour < 10:
        return "早上"
    if 10 <= hour < 12:
        return "上午"
    if 12 <= hour < 14:
        return "中午"
    if 14 <= hour < 18:
        return "下午"
    if 18 <= hour < 20:
        return "傍晚"
    if 20 <= hour < 23:
        return "晚上"
    return "深夜"


def _entity_state_brief(hass: HomeAssistant, item: dict[str, Any]) -> str:
    """One-line state description for prompts and user summaries."""
    entity_id = item["entity_id"]
    domain = item.get("domain", entity_id.split(".", 1)[0])
    state = hass.states.get(entity_id)
    if state is None:
        return "不可用"
    st = state.state
    attrs = state.attributes
    if domain == "light":
        if st == "on":
            pct = attrs.get("brightness")
            if pct is not None:
                return f"开 亮度约 {round(int(pct) * 100 / 255)}%"
            return "开"
        return "关"
    if domain == "climate":
        mode = attrs.get("hvac_mode") or st
        temp = attrs.get("current_temperature") or attrs.get("temperature")
        target = attrs.get("temperature")
        parts = [str(mode)]
        if temp is not None:
            parts.append(f"当前{temp}°C")
        if target is not None:
            parts.append(f"目标{target}°C")
        return " ".join(parts)
    if domain == "fan":
        if st == "on":
            pct = attrs.get("percentage")
            return f"开 {pct}%" if pct is not None else "开"
        return "关"
    if domain == "cover":
        pos = attrs.get("current_position")
        return f"{st} {pos}%" if pos is not None else str(st)
    if domain in ("switch", "input_boolean"):
        return "开" if st == "on" else "关"
    if domain == "humidifier":
        hum = attrs.get("current_humidity")
        return f"{st} 湿度{hum}%" if hum is not None else str(st)
    if domain == "water_heater":
        t = attrs.get("temperature") or attrs.get("current_temperature")
        return f"{st} {t}°C" if t is not None else str(st)
    return str(st)


def _collect_indoor_readings(hass: HomeAssistant, catalog: dict[str, Any]) -> list[dict[str, Any]]:
    """Pick temperature/humidity sensors useful for scene planning."""
    readings: list[dict[str, Any]] = []
    for item in catalog.get("context_entities", []):
        entity_id = item["entity_id"]
        state = hass.states.get(entity_id)
        if state is None or state.state in ("unknown", "unavailable"):
            continue
        attrs = state.attributes
        device_class = str(attrs.get("device_class") or "").lower()
        unit = str(attrs.get("unit_of_measurement") or "")
        name = item.get("name") or entity_id
        area = item.get("area_name") or ""
        if device_class == "temperature" or unit in ("°C", "C", "℃"):
            try:
                readings.append(
                    {
                        "name": name,
                        "area_name": area,
                        "entity_id": entity_id,
                        "value": float(state.state),
                        "unit": "°C",
                        "kind": "temperature",
                    }
                )
            except (TypeError, ValueError):
                pass
        elif device_class == "humidity" or unit == "%":
            try:
                readings.append(
                    {
                        "name": name,
                        "area_name": area,
                        "entity_id": entity_id,
                        "value": float(state.state),
                        "unit": "%",
                        "kind": "humidity",
                    }
                )
            except (TypeError, ValueError):
                pass
    readings.sort(key=lambda r: (r.get("area_name", ""), r.get("name", "")))
    return readings[:12]


def build_scene_planning_context(hass: HomeAssistant) -> dict[str, Any]:
    """Rich environment + device inventory for HomeAI conversation scene planning."""
    now = datetime.now()
    hour = now.hour
    catalog = _build_entity_capability_catalog(hass)
    weather = _weather_snapshot(hass)
    indoor = _collect_indoor_readings(hass, catalog)

    inventory: dict[str, list[dict[str, Any]]] = {}
    for item in catalog.get("controllable_entities", []):
        domain = item.get("domain", "")
        if domain == "scene":
            continue
        category = DOMAIN_CATEGORY_ZH.get(domain, domain)
        inventory.setdefault(category, []).append(
            {
                "entity_id": item["entity_id"],
                "name": item.get("name", item["entity_id"]),
                "area_name": item.get("area_name", ""),
                "state_brief": _entity_state_brief(hass, item),
            }
        )

    for items in inventory.values():
        items.sort(key=lambda x: (x.get("area_name", ""), x.get("name", "")))

    return {
        "datetime": now.strftime("%Y-%m-%d %H:%M"),
        "hour": hour,
        "time_period": _time_period_zh(hour),
        "weather": weather,
        "indoor_readings": indoor,
        "device_inventory": inventory,
        "entity_catalog": catalog,
        "inventory_counts": {k: len(v) for k, v in inventory.items()},
    }


def format_scene_planning_block_for_llm(ctx: dict[str, Any]) -> str:
    """Structured prompt block: environment first, then devices by category."""
    lines = [
        "【当前环境】",
        f"本地时间：{ctx.get('datetime', '')}（{ctx.get('time_period', '')}）",
    ]
    weather = ctx.get("weather")
    if weather:
        wparts = [
            str(weather.get("friendly_name") or "天气"),
            f"状况 {weather.get('condition', '')}",
        ]
        if weather.get("temperature") is not None:
            wparts.append(f"室外约 {weather['temperature']}°C")
        if weather.get("humidity") is not None:
            wparts.append(f"湿度 {weather['humidity']}%")
        lines.append("室外：" + "，".join(wparts))
    else:
        lines.append("室外：未检测到 weather 实体")

    indoor = ctx.get("indoor_readings") or []
    if indoor:
        lines.append("室内传感：")
        for r in indoor[:8]:
            area = f"{r['area_name']} " if r.get("area_name") else ""
            lines.append(
                f"  - {area}{r['name']}：{r['value']}{r['unit']} ({r['entity_id']})"
            )
    else:
        lines.append("室内传感：暂无可用温湿度传感器")

    lines.append("")
    lines.append("【家中可控设备（仅可使用下列 entity_id）】")
    inventory = ctx.get("device_inventory") or {}
    if not inventory:
        lines.append("（未找到可控设备，请仅返回空 operations 并在 explanation 说明）")
    else:
        for category, items in sorted(inventory.items()):
            lines.append(f"{category}（{len(items)} 个）：")
            for item in items[:25]:
                area = f"[{item['area_name']}] " if item.get("area_name") else ""
                lines.append(
                    f"  - {area}{item['name']} {item['entity_id']} 当前{item['state_brief']}"
                )
            if len(items) > 25:
                lines.append(f"  … 另有 {len(items) - 25} 个未列出")

    catalog = ctx.get("entity_catalog") or {}
    scenes = catalog.get("scene_entities", [])
    if scenes:
        lines.append("")
        lines.append("【已有场景（可 turn_on 复用）】")
        for s in scenes[:15]:
            lines.append(f"  - {s.get('name', '')} {s.get('entity_id', '')}")

    lines.append("")
    lines.append(
        "规划时必须结合上述时间、天气、室内温湿度与各设备当前状态；"
        "优先使用空调/暖气、风扇、加湿器、灯光、窗帘等真实设备协同，"
        "不要只调灯光。explanation 须用中文说明为何这样设计（引用环境或设备状态）。"
    )
    return "\n".join(lines)


def format_situation_summary_zh(ctx: dict[str, Any]) -> str:
    """Short Chinese summary shown to the user before the scene plan."""
    lines = ["我先根据当前家里的实际情况看了一下：", ""]
    lines.append(f"• 时间：{ctx.get('datetime', '')}（{ctx.get('time_period', '')}）")
    weather = ctx.get("weather")
    if weather:
        wt = weather.get("temperature")
        cond = weather.get("condition", "")
        if wt is not None:
            lines.append(f"• 室外：{cond}，约 {wt}°C")
        else:
            lines.append(f"• 室外：{cond}")
    indoor = ctx.get("indoor_readings") or []
    if indoor:
        sample = indoor[0]
        area = f"{sample['area_name']} " if sample.get("area_name") else ""
        lines.append(
            f"• 室内：{area}{sample['name']} 约 {sample['value']}{sample['unit']}"
        )
    counts = ctx.get("inventory_counts") or {}
    if counts:
        parts = [f"{k} {v} 个" for k, v in sorted(counts.items())]
        lines.append("• 可用设备：" + "、".join(parts))
    return "\n".join(lines)


def _catalog_append(items: list[dict[str, Any]], item: dict[str, Any]) -> None:
    """Append a catalog item while keeping prompt size bounded."""
    if len(items) < MAX_CATALOG_ITEMS_PER_GROUP:
        items.append(item)


def _entity_area_id(registry_entry: Any, device: Any) -> str:
    """Resolve entity area from entity registry or device registry."""
    if registry_entry and registry_entry.area_id:
        return registry_entry.area_id
    if device and device.area_id:
        return device.area_id
    return ""


def _entity_display_name(state: Any, registry_entry: Any, device: Any) -> str:
    """Return the best available user-facing entity name."""
    if state.attributes.get("friendly_name"):
        return str(state.attributes["friendly_name"])
    if registry_entry and registry_entry.name:
        return str(registry_entry.name)
    if registry_entry and registry_entry.original_name:
        return str(registry_entry.original_name)
    if device and _device_name(device):
        return _device_name(device)
    return state.entity_id


def _device_name(device: Any) -> str:
    """Return a compact device display name."""
    if not device:
        return ""
    return str(device.name_by_user or device.name or "")


def _is_comfort_switch(item: dict[str, Any]) -> bool:
    """Allow heater-style switches while keeping generic outlets high-risk."""
    if item.get("domain") != "switch":
        return False
    text = " ".join(
        str(item.get(key, ""))
        for key in ("entity_id", "name", "device_name", "area_name")
    ).lower()
    return any(keyword.lower() in text for keyword in COMFORT_SWITCH_KEYWORDS)


def _high_risk_reason(item: dict[str, Any]) -> str:
    """Classify entities that should not be auto-executed by AI."""
    domain = item["domain"]
    if domain == "switch" and _is_comfort_switch(item):
        return ""
    text = " ".join(
        str(item.get(key, ""))
        for key in ("entity_id", "name", "device_name", "area_name")
    ).lower()
    if domain in HIGH_RISK_DOMAINS:
        return f"domain:{domain}"
    for keyword in HIGH_RISK_KEYWORDS:
        if keyword.lower() in text:
            return f"keyword:{keyword}"
    return ""


async def _build_weather_forecast_response(
    hass: HomeAssistant,
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Return current or multi-day forecast from the weather entity (no LLM)."""
    text = str(payload.get("text") or payload.get("hint") or payload.get("raw_text") or "").strip()
    message = await weather_query_reply(hass, text)
    if not message:
        return _error_response(
            "weather_forecast", session_id, "当前没有找到可用的天气实体或预报数据。"
        )
    bundle = await _weather_forecast_bundle(hass)
    return _response(
        "weather_forecast",
        session_id,
        "ok",
        message,
        weather=bundle.get("current") if bundle else None,
        forecast_days=len((bundle or {}).get("forecast_daily", [])),
    )


async def _build_weather_advice_response(
    hass: HomeAssistant,
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Return travel-oriented advice using forecast data when possible."""
    text = str(payload.get("text") or payload.get("hint") or "").strip()
    if not text:
        text = "根据天气给我出行建议"
    message = await weather_query_reply(hass, text)
    if not message:
        return _error_response("weather_advice", session_id, "当前没有找到可用的天气实体。")
    return _response(
        "weather_advice",
        session_id,
        "ok",
        message,
        hint=payload.get("hint", ""),
    )


async def _build_scene_list_response(
    hass: HomeAssistant,
    _runtime: dict[str, Any],
    _payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Return currently available scenes."""
    scenes = await _list_scene_catalog(hass)
    return _response(
        "list_scenes",
        session_id,
        "ok",
        f"当前共有 {len(scenes)} 个可用场景。",
        scenes=scenes,
    )


async def _draft_scene(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    session_id: str,
    *,
    merge: bool,
) -> dict[str, Any]:
    """Create or update a pending scene draft."""
    operations = _normalize_operations(payload.get("operations"))
    if not operations:
        return _error_response(
            "modify_draft" if merge else "draft_scene",
            session_id,
            "没有可用的操作，无法生成场景草案。",
        )

    pending = runtime.get("pending_proposal") or {}
    scene_name = str(payload.get("scene_name") or pending.get("scene_name") or "新的智能场景").strip()
    merged_operations = list(pending.get("operations", [])) if merge and pending else []
    merged_operations.extend(deepcopy(operations))
    summary = str(
        payload.get("summary")
        or _summarize_operations(merged_operations, scene_name)
    ).strip()

    proposal = {
        "proposal_id": pending.get("proposal_id") if merge and pending else uuid.uuid4().hex,
        "scene_name": scene_name,
        "summary": summary,
        "operations": merged_operations,
        "rejected_operations": payload.get("rejected_operations", []),
        "safety_notes": payload.get("safety_notes", []),
        "created_at": pending.get("created_at", _now_iso()),
        "updated_at": _now_iso(),
        "source": payload.get("source", "agent"),
        "raw_text": payload.get("raw_text", ""),
    }
    runtime["pending_proposal"] = proposal

    return _response(
        "modify_draft" if merge else "draft_scene",
        session_id,
        "proposal_ready",
        f"已准备好“{scene_name}”草案。{summary}。请说“确认”来应用，或继续补充修改。",
        proposal_id=proposal["proposal_id"],
        scene_name=scene_name,
        summary=summary,
        operations=proposal["operations"],
    )


async def _apply_scene_draft(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Persist and apply the pending draft."""
    proposal = runtime.get("pending_proposal")
    proposal_id = str(payload.get("proposal_id") or "").strip()
    if not proposal:
        return _error_response("apply_draft", session_id, "当前没有待确认的场景草案。")
    if proposal_id and proposal_id != proposal.get("proposal_id"):
        return _error_response("apply_draft", session_id, "指定的草案已过期，请重新生成。")

    operations = proposal.get("operations", [])
    entities = _build_scene_entities(hass, runtime, operations)
    direct_operations = _direct_service_operations(operations)
    if not entities and not direct_operations:
        notes = proposal.get("safety_notes", [])
        reason = "草案未解析出可落地的实体状态。"
        if notes:
            reason = f"{reason} {'；'.join(str(note) for note in notes[:3])}"
        return _error_response("apply_draft", session_id, reason)

    library = ensure_domain_data(hass)["scene_library"]
    existing_id = _find_stored_scene_id_by_name(library, proposal["scene_name"])
    scene_id = existing_id or _make_scene_id(
        proposal["scene_name"], set(library.keys())
    )
    scene = {
        "scene_id": scene_id,
        "entity_id": f"scene.{scene_id}",
        "name": proposal["scene_name"],
        "summary": proposal["summary"],
        "entities": entities,
        "operations": proposal["operations"],
        "updated_at": _now_iso(),
    }
    if existing_id and existing_id in library:
        scene["created_at"] = library[existing_id].get("created_at", _now_iso())
    else:
        scene["created_at"] = _now_iso()

    if entities:
        library[scene_id] = scene
        await _persist_scene_library(hass, library)
        await _finalize_homeai_scene(hass, scene_id, scene["name"], entities)
        await hass.services.async_call(
            "scene",
            "turn_on",
            {"entity_id": scene["entity_id"]},
            blocking=False,
        )
    await _execute_direct_operations(hass, direct_operations)
    runtime["pending_proposal"] = None
    runtime["last_scene_applied"] = scene["name"]
    runtime["last_scene_entity_id"] = scene["entity_id"] if entities else ""

    note_lines = [
        f"「{scene['name']}」已写入 HomeAI 场景库并已尝试执行。",
    ]
    if entities:
        note_lines.append(f"场景实体：{scene['entity_id']}")
        note_lines.append(
            "在「设置 → 自动化与场景 → 场景」中可找到并重命名；"
            "删除可说「删除某某场景」或调用服务 homeai.delete_scene。"
            "若需像 scenes.yaml 那样完全手写维护，请把同名场景复制进 scenes.yaml 后重载配置。"
        )
    else:
        note_lines.append(
            "本草案没有可写入为动态 scene 的灯/窗帘等实体，仅执行了脚本或 scene.turn_on 等直接调用。"
        )
    if direct_operations:
        note_lines.append("草案中的 script / 已有 scene 等直接调用已一并执行。")
    await hass.services.async_call(
        "persistent_notification",
        "create",
        {
            "title": "HomeAI：草案已应用",
            "message": "\n".join(note_lines),
            "notification_id": "homeai_last_apply",
        },
        blocking=False,
    )

    return _response(
        "apply_draft",
        session_id,
        "applied",
        f"已应用场景草案“{scene['name']}”。",
        scene_name=scene["name"],
        scene_entity_id=scene["entity_id"] if entities else "",
        scene_id=scene_id,
    )


async def _cancel_scene_draft(
    _hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Cancel the pending proposal."""
    proposal = runtime.get("pending_proposal")
    if not proposal:
        return _error_response("cancel_draft", session_id, "当前没有待确认的场景草案。")

    proposal_id = str(payload.get("proposal_id") or "").strip()
    if proposal_id and proposal_id != proposal.get("proposal_id"):
        return _error_response("cancel_draft", session_id, "指定的草案已失效，无法取消。")

    scene_name = proposal.get("scene_name", "未命名场景")
    runtime["pending_proposal"] = None
    return _response(
        "cancel_draft",
        session_id,
        "cancelled",
        f"已取消“{scene_name}”草案。",
        scene_name=scene_name,
    )


async def _suggest_scene(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Create an AI-assisted scene suggestion with rule-based fallback."""
    ai_response = await _suggest_scene_with_ai(hass, runtime, payload, session_id)
    if ai_response is not None:
        return ai_response
    return await _suggest_scene_with_rules(hass, runtime, payload, session_id)


async def _suggest_scene_with_rules(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Create a simple rule-based scene suggestion."""
    hint = str(payload.get("hint") or payload.get("raw_text") or "").strip()
    hour = datetime.now().hour
    lights = _entity_snapshot(
        hass,
        _entities_for_area(hass, runtime["config"][CONF_LIGHTS_AREA_ID], {"light"}),
    )
    any_light_on = any(item.get("state") == "on" for item in lights)

    if runtime["state"] == STATE_HOME_EMPTY:
        proposal_payload = {
            "scene_name": "离家节能建议",
            "summary": "关闭客厅灯并合上窗帘，减少空房间耗能",
            "operations": [
                {
                    "domain": "light",
                    "service": "turn_off",
                    "target": {"area_id": runtime["config"][CONF_LIGHTS_AREA_ID]},
                },
                {
                    "domain": "cover",
                    "service": "close_cover",
                    "target": {"area_id": runtime["config"][CONF_COVERS_AREA_ID]},
                },
            ],
        }
    elif hour >= 20:
        proposal_payload = {
            "scene_name": "晚间放松建议",
            "summary": "将客厅灯调暗到 35%，并关闭窗帘，适合晚间放松",
            "operations": [
                {
                    "domain": "light",
                    "service": "turn_on",
                    "target": {"area_id": runtime["config"][CONF_LIGHTS_AREA_ID]},
                    "data": {"brightness_pct": 35, "transition": 2},
                },
                {
                    "domain": "cover",
                    "service": "close_cover",
                    "target": {"area_id": runtime["config"][CONF_COVERS_AREA_ID]},
                },
            ],
        }
    elif not any_light_on:
        proposal_payload = {
            "scene_name": "舒适照明建议",
            "summary": "打开客厅主灯到 60%，保持柔和明亮",
            "operations": [
                {
                    "domain": "light",
                    "service": "turn_on",
                    "target": {"area_id": runtime["config"][CONF_LIGHTS_AREA_ID]},
                    "data": {"brightness_pct": 60, "transition": 1},
                }
            ],
        }
    else:
        proposal_payload = {
            "scene_name": "观影优化建议",
            "summary": "将客厅灯调暗到 15%，减少屏幕反光",
            "operations": [
                {
                    "domain": "light",
                    "service": "turn_on",
                    "target": {"area_id": runtime["config"][CONF_LIGHTS_AREA_ID]},
                    "data": {"brightness_pct": 15, "transition": 1},
                }
            ],
        }

    if hint:
        # When AI fails, users still get rule fallback; make their words visible on the draft chip.
        proposal_payload["scene_name"] = "按说明·规则草案"
        proposal_payload["summary"] = (
            f"你的说明：「{hint}」| 规则自动草案：{proposal_payload['summary']}"
        )
    return await _draft_scene(
        hass,
        runtime,
        {
            **proposal_payload,
            "source": payload.get("source", "agent"),
            "raw_text": hint,
        },
        session_id,
        merge=False,
    )


async def _suggest_scene_with_ai(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any] | None:
    """Ask the configured AI provider for one safe scene proposal."""
    config = runtime["config"]
    if config.get(CONF_AI_PROVIDER) == AI_PROVIDER_DISABLED:
        _update_ai_provider_state(
            runtime,
            state="disabled",
            last_error="ai_provider_disabled",
        )
        return None

    context = await _build_context_payload(hass, runtime, payload)
    request_payload = {
        "task": "suggest_scene",
        "context": context,
        "allowed_operations": _allowed_scene_operations(),
        "example_output": _example_scene_output_from_catalog(
            context["entity_catalog"]
        ),
        "output_schema": {
            "scene_name": "string",
            "summary": "string",
            "operations": [
                {
                    "domain": "light|cover|scene|input_boolean|script",
                    "service": "turn_on|turn_off|open_cover|close_cover|set_cover_position",
                    "target": {"entity_id": "must be copied from controllable_entities"},
                    "data": "optional object",
                }
            ],
        },
    }
    result = await async_chat_json(
        hass,
        config,
        system_prompt=_scene_suggestion_system_prompt(),
        user_payload=request_payload,
    )
    fallback_provider = config.get(CONF_AI_FALLBACK_PROVIDER, AI_PROVIDER_DISABLED)
    if (
        not result.ok
        and fallback_provider != AI_PROVIDER_DISABLED
        and fallback_provider != config.get(CONF_AI_PROVIDER)
    ):
        fallback_config = {**config, CONF_AI_PROVIDER: fallback_provider}
        result = await async_chat_json(
            hass,
            fallback_config,
            system_prompt=_scene_suggestion_system_prompt(),
            user_payload=request_payload,
        )
    if not result.ok or result.content is None:
        _LOGGER.warning("HomeAI AI provider failed, using rule fallback: %s", result.error)
        _update_ai_provider_state(
            runtime,
            state="error",
            provider=result.provider,
            model=result.model,
            last_error=result.error,
            last_elapsed_ms=result.elapsed_ms,
        )
        return None

    proposal_payload = _sanitize_ai_scene_proposal(
        hass, result.content, runtime, context["entity_catalog"]
    )
    if proposal_payload is None:
        preview = json.dumps(result.content, ensure_ascii=False)[:800]
        _LOGGER.warning("HomeAI invalid_scene_proposal, raw keys=%s preview=%s", list(result.content), preview)
        _update_ai_provider_state(
            runtime,
            state="error",
            provider=result.provider,
            model=result.model,
            last_error="invalid_scene_proposal",
            last_elapsed_ms=result.elapsed_ms,
        )
        return _error_response(
            "suggest_scene",
            session_id,
            "AI 返回了草案，但没有通过实体目录和安全校验；没有执行规则回退以避免编造设备。",
        )

    _update_ai_provider_state(
        runtime,
        state="ok",
        provider=result.provider,
        model=result.model,
        last_error="",
        last_elapsed_ms=result.elapsed_ms,
        last_success=_now_iso(),
    )
    return await _draft_scene(
        hass,
        runtime,
        {
            **proposal_payload,
            "source": payload.get("source", "agent"),
            "raw_text": str(payload.get("hint") or payload.get("raw_text") or ""),
        },
        session_id,
        merge=False,
    )


async def _refine_scene_draft(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Rewrite the pending draft from natural-language instructions via AI."""
    pending = runtime.get("pending_proposal")
    if not pending:
        return _error_response(
            "refine_scene_draft",
            session_id,
            "当前没有待确认的场景草案，请先用「生成建议」或 draft_scene 创建草案。",
        )
    instruction = str(
        payload.get("instruction") or payload.get("hint") or payload.get("raw_text") or ""
    ).strip()
    if not instruction:
        return _error_response(
            "refine_scene_draft",
            session_id,
            "请提供修改说明（instruction），例如「灯光再暗一点」「不要动窗帘」。",
        )

    config = runtime["config"]
    if config.get(CONF_AI_PROVIDER) == AI_PROVIDER_DISABLED:
        _update_ai_provider_state(runtime, state="disabled", last_error="ai_provider_disabled")
        return _error_response(
            "refine_scene_draft",
            session_id,
            "AI 未启用，无法根据自然语言修改草案；可在集成里启用本地 OpenAI 兼容接口。",
        )

    context = await _build_context_payload(hass, runtime, payload)
    current_draft = {
        "scene_name": pending.get("scene_name", ""),
        "summary": pending.get("summary", ""),
        "operations": pending.get("operations", []),
    }
    request_payload = {
        "task": "refine_scene_draft",
        "user_instruction": instruction,
        "current_draft": current_draft,
        "context": context,
        "allowed_operations": _allowed_scene_operations(),
        "example_output": _example_scene_output_from_catalog(context["entity_catalog"]),
        "output_schema": {
            "scene_name": "string",
            "summary": "string",
            "operations": [
                {
                    "domain": "light|cover|scene|input_boolean|script",
                    "service": "turn_on|turn_off|open_cover|close_cover|set_cover_position",
                    "target": {"entity_id": "must be copied from controllable_entities"},
                    "data": "optional object",
                }
            ],
        },
    }
    result = await async_chat_json(
        hass,
        config,
        system_prompt=_refine_draft_system_prompt(),
        user_payload=request_payload,
    )
    fallback_provider = config.get(CONF_AI_FALLBACK_PROVIDER, AI_PROVIDER_DISABLED)
    if (
        not result.ok
        and fallback_provider != AI_PROVIDER_DISABLED
        and fallback_provider != config.get(CONF_AI_PROVIDER)
    ):
        fallback_config = {**config, CONF_AI_PROVIDER: fallback_provider}
        result = await async_chat_json(
            hass,
            fallback_config,
            system_prompt=_refine_draft_system_prompt(),
            user_payload=request_payload,
        )
    if not result.ok or result.content is None:
        _LOGGER.warning("HomeAI refine draft AI failed: %s", result.error)
        _update_ai_provider_state(
            runtime,
            state="error",
            provider=result.provider,
            model=result.model,
            last_error=result.error or "ai_failed",
            last_elapsed_ms=result.elapsed_ms,
        )
        return _error_response(
            "refine_scene_draft",
            session_id,
            f"AI 调用失败，无法修改草案：{result.error or 'unknown'}",
        )

    proposal_payload = _sanitize_ai_scene_proposal(
        hass, result.content, runtime, context["entity_catalog"]
    )
    if proposal_payload is None:
        preview = json.dumps(result.content, ensure_ascii=False)[:800]
        _LOGGER.warning(
            "HomeAI refine invalid_scene_proposal, raw keys=%s preview=%s",
            list(result.content) if isinstance(result.content, dict) else type(result.content),
            preview,
        )
        _update_ai_provider_state(
            runtime,
            state="error",
            provider=result.provider,
            model=result.model,
            last_error="invalid_scene_proposal",
            last_elapsed_ms=result.elapsed_ms,
        )
        return _error_response(
            "refine_scene_draft",
            session_id,
            "AI 返回了修改稿，但没有通过实体目录和安全校验。",
        )

    _update_ai_provider_state(
        runtime,
        state="ok",
        provider=result.provider,
        model=result.model,
        last_error="",
        last_elapsed_ms=result.elapsed_ms,
        last_success=_now_iso(),
    )

    proposal_id = pending["proposal_id"]
    created_at = pending.get("created_at", _now_iso())
    new_proposal = {
        "proposal_id": proposal_id,
        "scene_name": proposal_payload["scene_name"],
        "summary": proposal_payload["summary"],
        "operations": proposal_payload["operations"],
        "rejected_operations": proposal_payload.get("rejected_operations", []),
        "safety_notes": proposal_payload.get("safety_notes", []),
        "created_at": created_at,
        "updated_at": _now_iso(),
        "source": payload.get("source", "agent"),
        "raw_text": instruction,
    }
    runtime["pending_proposal"] = new_proposal

    return _response(
        "refine_scene_draft",
        session_id,
        "proposal_ready",
        f"已根据你的说明更新草案「{new_proposal['scene_name']}」。{new_proposal['summary']}",
        proposal_id=proposal_id,
        scene_name=new_proposal["scene_name"],
        summary=new_proposal["summary"],
        operations=new_proposal["operations"],
    )


def _update_ai_provider_state(
    runtime: dict[str, Any],
    *,
    state: str,
    provider: str | None = None,
    model: str | None = None,
    last_error: str = "",
    last_elapsed_ms: int = 0,
    last_success: str | None = None,
) -> None:
    """Store provider health for dashboard entities."""
    provider_state = runtime.setdefault("ai_provider_state", {})
    provider_state.update(
        {
            "state": state,
            "provider": provider or runtime["config"].get(CONF_AI_PROVIDER, ""),
            "model": model or runtime["config"].get(CONF_AI_MODEL, ""),
            "last_error": last_error,
            "last_elapsed_ms": last_elapsed_ms,
            "updated_at": _now_iso(),
        }
    )
    if last_success is not None:
        provider_state["last_success"] = last_success


def _scene_suggestion_system_prompt() -> str:
    """Return the guardrailed prompt for scene suggestions."""
    return (
        "You are HomeAI, a Home Assistant scene planner. "
        "Reply with exactly one JSON object and nothing else: no markdown, no code fences, no reasoning fields. "
        "Keys must be scene_name, summary, operations. "
        "operations is a non-empty array unless no safe entity exists. Each item MUST use keys domain, service, target only "
        "(optional data for light.turn_on). "
        "Use only entity_id values copied exactly from context.entity_catalog.controllable_entities. "
        "Never invent entity_id or area_id. Prefer entity_id targets; do not use area_id unless the user explicitly asks. "
        "Allowed domains are light, cover, scene, input_boolean, script, climate, fan, "
        "humidifier, water_heater, and comfort switches (switch domain heaters only). "
        "Allowed services are listed in allowed_operations. "
        "If no matching controllable entity exists, return operations=[] and explain the reason in summary. "
        "Do not use action, tool_calls, services, or Chinese key names. "
        "Do not control high_risk_entities, locks, CNC, outlets, security, cameras. "
        "Keep scene_name and summary short Chinese."
    )


def _refine_draft_system_prompt() -> str:
    """Guardrailed prompt for revising an existing pending draft."""
    return (
        "You are HomeAI revising an existing Home Assistant scene draft. "
        "The user wrote a short instruction in Chinese (user_instruction). "
        "current_draft has scene_name, summary, and operations already applied in Home Assistant. "
        "Produce a FULL replacement operations list that reflects BOTH the previous intent AND the user's change "
        "(for example: dim lights more, remove cover actions, add only lights). Do not append blindly: drop operations the user wants removed. "
        "Reply with exactly one JSON object and nothing else: no markdown, no code fences, no reasoning fields. "
        "Keys must be scene_name, summary, operations. "
        "operations is a non-empty array unless no safe entity exists. Each item MUST use keys domain, service, target only "
        "(optional data for light.turn_on or set_cover_position). "
        "Use only entity_id values copied exactly from context.entity_catalog.controllable_entities. "
        "Never invent entity_id or area_id. Prefer entity_id targets; do not use area_id unless the user explicitly asks. "
        "Allowed domains are light, cover, scene, input_boolean, script, climate, fan, "
        "humidifier, water_heater, and comfort switches (switch domain heaters only). "
        "Allowed services are listed in allowed_operations. "
        "If the user asks for something unsafe or impossible with the catalog, omit it and explain briefly in summary. "
        "Do not use action, tool_calls, services, or Chinese key names. "
        "Do not control high_risk_entities, locks, CNC, outlets, security, cameras. "
        "Keep scene_name and summary short Chinese."
    )


def _allowed_scene_operations() -> list[dict[str, Any]]:
    """Describe the low-risk operations currently supported by scene drafts."""
    return [
        {"domain": domain, "services": sorted(services)}
        for domain, services in sorted(SCENE_PLAN_ALLOWED_SERVICES.items())
    ]


def _example_scene_output_from_catalog(catalog: dict[str, Any]) -> dict[str, Any]:
    """Build an example using a real controllable entity when possible."""
    controllable = catalog.get("controllable_entities", [])
    light = next(
        (item for item in controllable if item.get("domain") == "light"),
        None,
    )
    cover = next(
        (item for item in controllable if item.get("domain") == "cover"),
        None,
    )
    operations: list[dict[str, Any]] = []
    if light:
        operations.append(
            {
                "domain": "light",
                "service": "turn_on",
                "target": {"entity_id": light["entity_id"]},
                "data": {"brightness_pct": 25, "transition": 2},
            }
        )
    if cover:
        operations.append(
            {
                "domain": "cover",
                "service": "close_cover",
                "target": {"entity_id": cover["entity_id"]},
            }
        )
    if not operations and controllable:
        entity = controllable[0]
        operations.append(
            {
                "domain": entity["domain"],
                "service": "turn_on",
                "target": {"entity_id": entity["entity_id"]},
            }
        )
    return {
        "scene_name": "晚间智能建议",
        "summary": "基于真实实体生成一个低风险场景",
        "operations": operations,
    }


def _extract_ai_operations(proposal: dict[str, Any]) -> list[dict[str, Any]]:
    """Collect operations from common LLM output shapes."""
    candidates: list[Any] = []
    for key in ("operations", "actions", "steps", "changes"):
        value = proposal.get(key)
        if isinstance(value, list):
            candidates.extend(value)
    nested = proposal.get("scene")
    if isinstance(nested, dict):
        for key in ("operations", "actions"):
            value = nested.get(key)
            if isinstance(value, list):
                candidates.extend(value)
    if not candidates and isinstance(proposal.get("proposal"), dict):
        inner = proposal["proposal"]
        for key in ("operations", "actions"):
            value = inner.get(key)
            if isinstance(value, list):
                candidates.extend(value)
    if not candidates:
        single = proposal.get("operation")
        if isinstance(single, dict):
            candidates.append(single)
    return [item for item in candidates if isinstance(item, dict)]


def _normalize_ai_domain(domain: str) -> str:
    """Map common model variants to Home Assistant domains."""
    lowered = domain.strip().lower()
    mapping = {
        "lights": "light",
        "lamp": "light",
        "lamps": "light",
        "blinds": "cover",
        "shutter": "cover",
        "shutters": "cover",
        "curtain": "cover",
        "curtains": "cover",
        "rollers": "cover",
        "ac": "climate",
        "aircon": "climate",
        "air_conditioner": "climate",
        "heater": "climate",
        "heating": "climate",
        "humidifier": "humidifier",
        "dehumidifier": "humidifier",
    }
    return mapping.get(lowered, lowered)


def _normalize_ai_service(domain: str, service: str) -> str:
    """Normalize service names from free-form model output."""
    cleaned = service.strip().lower().replace(" ", "_").replace("-", "_")
    synonyms = {
        "turnon": "turn_on",
        "turnoff": "turn_off",
        "switch_on": "turn_on",
        "switch_off": "turn_off",
        "open": "open_cover",
        "close": "close_cover",
        "open_cover": "open_cover",
        "close_cover": "close_cover",
        "set_position": "set_cover_position",
        "setcoverposition": "set_cover_position",
    }
    return synonyms.get(cleaned, cleaned)


def _normalize_ai_target(operation: dict[str, Any]) -> dict[str, Any]:
    """Build a target dict from flexible model fields."""
    target = operation.get("target")
    if isinstance(target, str) and "." in target:
        return {"entity_id": target.strip()}
    if not isinstance(target, dict):
        target = {}
    else:
        target = deepcopy(target)
    area_id = (
        target.get("area_id")
        or target.get("area")
        or operation.get("area_id")
        or operation.get("area")
    )
    entity_id = target.get("entity_id") or operation.get("entity_id")
    if isinstance(area_id, str) and area_id.strip():
        target["area_id"] = area_id.strip()
    if isinstance(entity_id, str) and entity_id.strip():
        target["entity_id"] = entity_id.strip()
    return {k: v for k, v in target.items() if k in {"area_id", "entity_id"} and v}


def _resolve_ai_operation_entity_ids(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    operation: dict[str, Any],
    domain: str,
    controllable: dict[str, dict[str, Any]],
) -> list[str]:
    """Resolve AI target into real, safe entity IDs."""
    target = _normalize_ai_target(operation)
    entity_ids = target.get("entity_id")
    if isinstance(entity_ids, str):
        requested = [entity_ids]
    elif isinstance(entity_ids, list):
        requested = [entity_id for entity_id in entity_ids if isinstance(entity_id, str)]
    else:
        requested = []

    resolved: list[str] = []
    for entity_id in requested:
        if entity_id in controllable:
            resolved.append(entity_id)

    area_id = str(target.get("area_id") or "").strip()
    if area_id and not resolved:
        for entity_id in _entities_for_area(hass, area_id, {domain}):
            if entity_id in controllable:
                resolved.append(entity_id)

    # Last resort keeps old rule-based flows working while AI is still learning.
    if not resolved and not requested and not area_id:
        fallback_area = ""
        if domain == "light":
            fallback_area = runtime["config"][CONF_LIGHTS_AREA_ID]
        elif domain == "cover":
            fallback_area = runtime["config"][CONF_COVERS_AREA_ID]
        if fallback_area:
            for entity_id in _entities_for_area(hass, fallback_area, {domain}):
                if entity_id in controllable:
                    resolved.append(entity_id)

    return sorted(set(resolved))


def _rejected_operation(
    operation: dict[str, Any], reason: str, *, entity_id: str = ""
) -> dict[str, Any]:
    """Return a compact rejected operation diagnostic."""
    return {
        "reason": reason,
        "entity_id": entity_id,
        "operation": {
            key: value
            for key, value in operation.items()
            if key in {"domain", "service", "action", "target", "entity_id", "area_id", "area"}
        },
    }


def _sanitize_ai_scene_proposal(
    hass: HomeAssistant,
    proposal: dict[str, Any],
    runtime: dict[str, Any],
    catalog: dict[str, Any],
) -> dict[str, Any] | None:
    """Validate an AI proposal before it can become a HomeAI draft."""
    scene_name = str(proposal.get("scene_name") or proposal.get("name") or "AI 场景建议").strip()
    summary = str(
        proposal.get("summary") or proposal.get("description") or proposal.get("detail") or ""
    ).strip()
    raw_operations = _extract_ai_operations(proposal)
    if not raw_operations:
        raw_operations = _normalize_operations(proposal.get("operations"))
    operations: list[dict[str, Any]] = []

    allowed = {domain: set(services) for domain, services in SCENE_PLAN_ALLOWED_SERVICES.items()}
    controllable = {
        item["entity_id"]: item
        for item in catalog.get("controllable_entities", [])
    }
    high_risk = {
        item["entity_id"]: item
        for item in catalog.get("high_risk_entities", [])
    }
    rejected_operations: list[dict[str, Any]] = []
    safety_notes: list[str] = []
    for operation in raw_operations:
        domain = _normalize_ai_domain(str(operation.get("domain") or ""))
        service_raw = str(
            operation.get("service")
            or operation.get("action")
            or operation.get("call")
            or operation.get("intent")
            or ""
        )
        service = _normalize_ai_service(domain, service_raw)
        if service not in allowed.get(domain, set()):
            rejected_operations.append(
                _rejected_operation(operation, f"unsupported_service:{domain}.{service}")
            )
            continue

        target_entity_ids = _resolve_ai_operation_entity_ids(
            hass, runtime, operation, domain, controllable
        )
        if not target_entity_ids:
            rejected_operations.append(
                _rejected_operation(operation, "no_matching_safe_entity")
            )
            continue

        data = operation.get("data") or operation.get("params") or operation.get("service_data")
        clean_data = (
            _sanitize_operation_data(domain, service, data)
            if isinstance(data, dict)
            else {}
        )
        for entity_id in target_entity_ids:
            if entity_id in high_risk:
                rejected_operations.append(
                    _rejected_operation(
                        operation,
                        f"high_risk:{high_risk[entity_id].get('risk_reason', '')}",
                        entity_id=entity_id,
                    )
                )
                continue
            entity_state = hass.states.get(entity_id)
            if entity_state is None:
                rejected_operations.append(
                    _rejected_operation(operation, "entity_not_found", entity_id=entity_id)
                )
                continue
            actual_domain = entity_id.split(".", 1)[0]
            if actual_domain != domain:
                rejected_operations.append(
                    _rejected_operation(
                        operation,
                        f"domain_mismatch:{actual_domain}!={domain}",
                        entity_id=entity_id,
                    )
                )
                continue
            clean_operation: dict[str, Any] = {
                "domain": domain,
                "service": service,
                "target": {"entity_id": entity_id},
            }
            if clean_data:
                clean_operation["data"] = clean_data
            operations.append(clean_operation)

    if not operations:
        if rejected_operations:
            safety_notes.append("AI 草案没有通过安全校验的可执行实体。")
        runtime["last_rejected_operations"] = rejected_operations
        runtime["last_safety_notes"] = safety_notes
        return None
    return {
        "scene_name": scene_name[:60],
        "summary": summary[:160] or _summarize_operations(operations, scene_name),
        "operations": operations,
        "rejected_operations": rejected_operations,
        "safety_notes": safety_notes,
    }


def build_homeassistant_service_data(
    domain: str, service: str, data: dict[str, Any] | None
) -> dict[str, Any]:
    """Map friendly AI fields to Home Assistant service parameters."""
    if not isinstance(data, dict) or not data:
        return {}
    clean = dict(data)
    if domain == "light" and service == "turn_on":
        if "brightness_pct" in clean:
            pct = _coerce_int(clean.pop("brightness_pct"))
            if pct is not None:
                clean["brightness"] = max(1, min(255, round(pct * 255 / 100)))
        if "color_temp_kelvin" in clean:
            clean["color_temp_kelvin"] = max(
                2000, min(6500, int(clean["color_temp_kelvin"]))
            )
    if domain == "cover" and service == "set_cover_position":
        pos = _coerce_int(clean.get("position"))
        if pos is not None:
            clean["position"] = max(0, min(100, pos))
    if domain == "fan" and service == "set_percentage":
        pct = _coerce_int(clean.get("percentage"))
        if pct is not None:
            clean["percentage"] = max(0, min(100, pct))
    return clean


async def _register_scene_display_name(
    hass: HomeAssistant, entity_id: str, name: str
) -> None:
    """Set friendly name so scenes appear correctly in the HA UI."""
    registry = er.async_get(hass)
    entry = registry.async_get(entity_id)
    if entry is None:
        return
    registry.async_update_entity(entry.entity_id, name=name)


async def _finalize_homeai_scene(
    hass: HomeAssistant,
    scene_id: str,
    scene_name: str,
    entities: dict[str, Any],
) -> str:
    """Create or update a dynamic scene and register a display name."""
    entity_id = f"scene.{scene_id}"
    await _create_or_update_scene(hass, scene_id, entities)
    await _register_scene_display_name(hass, entity_id, scene_name)
    return entity_id


async def delete_homeai_scene(hass: HomeAssistant, scene_name: str) -> str:
    """Delete a HomeAI-managed dynamic scene by display name or scene_id."""
    library = ensure_domain_data(hass)["scene_library"]
    wanted = _normalize_text(scene_name)
    target_id: str | None = None
    target_entity: str | None = None

    for scene_id, scene in library.items():
        if (
            _normalize_text(scene.get("name", "")) == wanted
            or _normalize_text(scene_id) == wanted
            or _normalize_text(scene.get("entity_id", "")) == wanted
        ):
            target_id = scene_id
            target_entity = scene.get("entity_id") or f"scene.{scene_id}"
            break

    if target_entity is None:
        target_entity = _find_scene_entity_id(hass, scene_name)
        if target_entity:
            target_id = target_entity.split(".", 1)[-1]

    if not target_entity or hass.states.get(target_entity) is None:
        raise ValueError(f"没有找到名为「{scene_name}」的 HomeAI 场景。")

    await hass.services.async_call(
        "scene",
        "delete",
        {"entity_id": target_entity},
        blocking=True,
    )
    if target_id and target_id in library:
        del library[target_id]
        await _persist_scene_library(hass, library)
    return target_entity


def _sanitize_operation_data(
    domain: str, service: str, data: dict[str, Any]
) -> dict[str, Any]:
    """Keep only scene-safe operation data fields."""
    clean: dict[str, Any] = {}
    if domain == "light" and service == "turn_on":
        brightness_pct = _coerce_int(data.get("brightness_pct"))
        transition = _coerce_int(data.get("transition"))
        color_temp = _coerce_int(data.get("color_temp_kelvin"))
        if brightness_pct is not None:
            clean["brightness_pct"] = max(1, min(100, brightness_pct))
        if transition is not None:
            clean["transition"] = max(0, min(30, transition))
        if color_temp is not None:
            clean["color_temp_kelvin"] = max(2000, min(6500, color_temp))
    if domain == "cover" and service == "set_cover_position":
        position = _coerce_int(data.get("position"))
        if position is not None:
            clean["position"] = max(0, min(100, position))
    if domain == "climate":
        temp = data.get("temperature")
        if temp is not None:
            try:
                clean["temperature"] = max(10.0, min(35.0, float(temp)))
            except (TypeError, ValueError):
                pass
        hvac_mode = data.get("hvac_mode")
        if isinstance(hvac_mode, str) and hvac_mode.strip():
            clean["hvac_mode"] = hvac_mode.strip().lower()
    if domain == "fan" and service == "set_percentage":
        pct = _coerce_int(data.get("percentage"))
        if pct is not None:
            clean["percentage"] = max(0, min(100, pct))
    if domain == "humidifier" and service == "set_humidity":
        hum = _coerce_int(data.get("humidity"))
        if hum is not None:
            clean["humidity"] = max(20, min(80, hum))
    if domain == "water_heater" and service == "set_temperature":
        temp = data.get("temperature")
        if temp is not None:
            try:
                clean["temperature"] = max(30.0, min(70.0, float(temp)))
            except (TypeError, ValueError):
                pass
    return clean


def _coerce_int(value: Any) -> int | None:
    """Safely coerce provider output to int."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


async def _handle_trip_plan_request(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Combine schedule creation, weather, and optional LLM itinerary."""
    text = str(payload.get("text") or payload.get("hint") or "").strip()
    sections: list[str] = []

    if _assist_request_text_implies_schedule_scenes(text):
        schedule_result = await schedule_scene_activations_from_text(
            hass, runtime, text, session_id
        )
        msg = str(schedule_result.get("message") or "").strip()
        if msg and schedule_result.get("status") != "error":
            sections.append(msg)

    weather_line = await weather_query_reply(hass, text)
    if not weather_line:
        bundle = await _weather_forecast_bundle(hass)
        if bundle:
            day = _get_forecast_day(bundle, 1)
            if day:
                weather_line = (
                    f"明天（{_day_label(1)}）{_describe_forecast_day(day, 1)}，"
                    f"可作为出行参考。"
                )
    if weather_line:
        sections.append(weather_line)

    config = runtime.get("config", {})
    provider = config.get(CONF_AI_PROVIDER, AI_PROVIDER_DISABLED)
    if provider != AI_PROVIDER_DISABLED:
        context = await _build_context_payload(hass, runtime, payload)
        system = (
            "你是智能家居出行助手。根据用户描述的明日行程，用中文给出简洁时间表建议"
            "（含出门、回家、聚餐、观影等），并说明可配合的家场景（离家/回家/观影等）。"
            "不要输出 markdown 代码块。若已创建定时场景，在回复中确认时间。"
        )
        user_msg = (
            f"用户行程：{text}\n\n"
            f"环境摘要：{json.dumps(context, ensure_ascii=False)[:2000]}"
        )
        ai_result = await async_chat_json(
            hass,
            config,
            system_prompt=system,
            messages=[{"role": "user", "content": user_msg}],
        )
        if ai_result.ok and ai_result.content:
            reply = ai_result.content
            if isinstance(reply, dict):
                reply = reply.get("reply") or reply.get("message") or str(reply)
            sections.append(str(reply).strip())

    if not sections:
        return _error_response(
            "trip_plan",
            session_id,
            "未能生成行程建议。请说明具体时间，例如：明天7点离家、明晚6点回家。",
        )

    return _response("trip_plan", session_id, "ok", "\n\n".join(sections))


async def _activate_scene_by_name(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    payload: dict[str, Any],
    session_id: str,
) -> dict[str, Any]:
    """Activate one existing scene by entity_id or friendly name."""
    scene_name = str(payload.get("scene_name") or "").strip()
    if not scene_name:
        return _error_response("activate_scene", session_id, "缺少场景名称，无法切换。")

    entity_id = _find_scene_entity_id(hass, scene_name)
    if not entity_id:
        return _error_response("activate_scene", session_id, f"没有找到名为“{scene_name}”的场景。")

    await hass.services.async_call(
        "scene",
        "turn_on",
        {"entity_id": entity_id},
        blocking=False,
    )
    runtime["last_scene_applied"] = scene_name
    return _response(
        "activate_scene",
        session_id,
        "executed",
        f"已切换到“{scene_name}”。",
        scene_name=scene_name,
        scene_entity_id=entity_id,
    )


async def _persist_scene_library(hass: HomeAssistant, library: dict[str, Any]) -> None:
    """Write the scene library to disk."""
    store_path = Path(hass.config.config_dir) / SCENE_STORE_FILE
    await hass.async_add_executor_job(_write_scene_store, store_path, library)


async def _create_or_update_scene(
    hass: HomeAssistant, scene_id: str, entities: dict[str, Any]
) -> None:
    """Create or update a dynamic scene in HA."""
    await hass.services.async_call(
        "scene",
        "create",
        {"scene_id": scene_id, "entities": entities},
        blocking=True,
    )


def _normalize_operations(raw_operations: Any) -> list[dict[str, Any]]:
    """Normalize incoming operations into a list of dicts."""
    if raw_operations is None:
        return []
    if isinstance(raw_operations, dict):
        return [deepcopy(raw_operations)]
    if isinstance(raw_operations, list):
        return [deepcopy(item) for item in raw_operations if isinstance(item, dict)]
    return []


def _summarize_operations(operations: list[dict[str, Any]], scene_name: str) -> str:
    """Generate a human-friendly operation summary."""
    parts: list[str] = []
    for operation in operations:
        domain = operation.get("domain")
        service = operation.get("service")
        data = operation.get("data", {})
        if domain == "light" and service == "turn_on":
            brightness_pct = data.get("brightness_pct")
            if brightness_pct is not None:
                parts.append(f"灯光调到 {brightness_pct}%")
            else:
                parts.append("打开灯光")
        elif domain == "light" and service == "turn_off":
            parts.append("关闭灯光")
        elif domain == "cover" and service == "close_cover":
            parts.append("关闭窗帘")
        elif domain == "cover" and service == "open_cover":
            parts.append("打开窗帘")
        elif domain == "scene" and service == "turn_on":
            target = operation.get("target", {}) or {}
            parts.append(f"激活场景 {target.get('entity_id', '')}".strip())
        elif domain == "input_boolean":
            parts.append("打开开关" if service == "turn_on" else "关闭开关")
        elif domain == "script" and service == "turn_on":
            target = operation.get("target", {}) or {}
            parts.append(f"运行脚本 {target.get('entity_id', '')}".strip())
        elif domain == "climate" and service == "set_temperature":
            temp = data.get("temperature")
            parts.append(f"空调设温 {temp}°C" if temp is not None else "调节空调温度")
        elif domain == "climate" and service == "set_hvac_mode":
            parts.append(f"空调模式 {data.get('hvac_mode', '')}")
        elif domain == "climate":
            parts.append("开启空调" if service == "turn_on" else "关闭空调")
        elif domain == "fan":
            parts.append(
                f"风扇 {data.get('percentage', '')}%"
                if service == "set_percentage"
                else ("开风扇" if service == "turn_on" else "关风扇")
            )
        elif domain == "switch":
            parts.append("打开取暖/开关" if service == "turn_on" else "关闭取暖/开关")

    if not parts:
        return f"{scene_name} 草案已准备好"
    return "，".join(parts)


def _build_scene_entities(
    hass: HomeAssistant, runtime: dict[str, Any], operations: list[dict[str, Any]]
) -> dict[str, Any]:
    """Convert operations into scene.create compatible entity states."""
    entities: dict[str, Any] = {}
    for operation in operations:
        domain = str(operation.get("domain") or "").strip()
        if domain not in SCENE_STATE_DOMAINS:
            continue
        service = str(operation.get("service") or "").strip()
        data = deepcopy(operation.get("data", {}))
        for entity_id in _resolve_target_entities(hass, runtime, operation):
            entity_state = entities.setdefault(entity_id, {})
            _apply_operation_to_entity_state(entity_state, domain, service, data)
    return {entity_id: state for entity_id, state in entities.items() if state}


def _direct_service_operations(operations: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return operations that should execute directly after confirmation."""
    direct_domains = {"scene", "script"}
    return [
        operation
        for operation in operations
        if str(operation.get("domain") or "").strip() in direct_domains
    ]


async def _execute_direct_operations(
    hass: HomeAssistant, operations: list[dict[str, Any]]
) -> None:
    """Execute already-confirmed low-risk direct service operations."""
    for operation in operations:
        domain = str(operation.get("domain") or "").strip()
        service = str(operation.get("service") or "").strip()
        target = operation.get("target", {}) or {}
        entity_id = target.get("entity_id")
        if not domain or not service or not entity_id:
            continue
        await hass.services.async_call(
            domain,
            service,
            {"entity_id": entity_id},
            blocking=False,
        )


def _resolve_target_entities(
    hass: HomeAssistant, runtime: dict[str, Any], operation: dict[str, Any]
) -> list[str]:
    """Resolve operation target into entity IDs."""
    target = operation.get("target", {}) or {}
    domain = str(operation.get("domain") or "").strip()
    entity_ids = target.get("entity_id")
    if isinstance(entity_ids, str) and entity_ids:
        state = hass.states.get(entity_ids)
        state_domain = entity_ids.split(".", 1)[0]
        return [entity_ids] if state is not None and state_domain == domain else []
    if isinstance(entity_ids, list):
        return [
            entity_id
            for entity_id in entity_ids
            if isinstance(entity_id, str)
            and (state := hass.states.get(entity_id)) is not None
            and entity_id.split(".", 1)[0] == domain
        ]

    area_id = str(target.get("area_id") or "").strip()
    if not area_id:
        if domain == "light":
            area_id = runtime["config"][CONF_LIGHTS_AREA_ID]
        elif domain == "cover":
            area_id = runtime["config"][CONF_COVERS_AREA_ID]
    if area_id:
        return _entities_for_area(hass, area_id, {domain})
    return []


def _apply_operation_to_entity_state(
    entity_state: dict[str, Any],
    domain: str,
    service: str,
    data: dict[str, Any],
) -> None:
    """Update a scene state dict with one operation."""
    if domain == "light":
        if service == "turn_off":
            entity_state.clear()
            entity_state["state"] = "off"
            return

        if service == "turn_on":
            entity_state["state"] = "on"
            brightness = data.get("brightness")
            brightness_pct = data.get("brightness_pct")
            if brightness is not None:
                entity_state["brightness"] = int(brightness)
            elif brightness_pct is not None:
                entity_state["brightness"] = max(
                    1, min(255, round(float(brightness_pct) * 255 / 100))
                )
            if data.get("color_temp_kelvin") is not None:
                entity_state["color_temp_kelvin"] = int(data["color_temp_kelvin"])
            if data.get("transition") is not None:
                entity_state["transition"] = int(data["transition"])
            return

    if domain == "cover":
        if service == "close_cover":
            entity_state.clear()
            entity_state["state"] = "closed"
            entity_state["current_position"] = 0
            return
        if service == "open_cover":
            entity_state.clear()
            entity_state["state"] = "open"
            entity_state["current_position"] = 100
            return
        if service == "set_cover_position" and data.get("position") is not None:
            position = int(data["position"])
            entity_state["state"] = "open" if position > 0 else "closed"
            entity_state["current_position"] = position

    if domain == "input_boolean":
        if service == "turn_on":
            entity_state.clear()
            entity_state["state"] = "on"
            return
        if service == "turn_off":
            entity_state.clear()
            entity_state["state"] = "off"
            return

    if domain == "switch":
        if service == "turn_on":
            entity_state.clear()
            entity_state["state"] = "on"
            return
        if service == "turn_off":
            entity_state.clear()
            entity_state["state"] = "off"
            return

    if domain == "climate":
        if service == "turn_off":
            entity_state.clear()
            entity_state["state"] = "off"
            return
        if service == "turn_on":
            entity_state["state"] = "heat"
        if service == "set_hvac_mode" and data.get("hvac_mode"):
            entity_state["hvac_mode"] = str(data["hvac_mode"])
            entity_state.setdefault("state", str(data["hvac_mode"]))
        if service == "set_temperature" and data.get("temperature") is not None:
            entity_state["temperature"] = float(data["temperature"])
        if data.get("hvac_mode"):
            entity_state["hvac_mode"] = str(data["hvac_mode"])
            entity_state.setdefault("state", str(data["hvac_mode"]))
        return

    if domain == "fan":
        if service == "turn_off":
            entity_state.clear()
            entity_state["state"] = "off"
            return
        entity_state["state"] = "on"
        if service == "set_percentage" and data.get("percentage") is not None:
            entity_state["percentage"] = int(data["percentage"])
        return


def _entities_for_area(
    hass: HomeAssistant, area_id: str, domains: set[str]
) -> list[str]:
    """Return entity IDs from an area, including device-inherited assignments."""
    if not area_id:
        return []

    entity_registry = er.async_get(hass)
    device_registry = dr.async_get(hass)
    entity_ids: set[str] = set()

    for entry in er.async_entries_for_area(entity_registry, area_id):
        if entry.disabled_by is not None:
            continue
        domain = entry.entity_id.split(".", 1)[0]
        if domain in domains:
            entity_ids.add(entry.entity_id)

    for entry in entity_registry.entities.values():
        if entry.disabled_by is not None or not entry.device_id:
            continue
        domain = entry.entity_id.split(".", 1)[0]
        if domain not in domains:
            continue
        device = device_registry.async_get(entry.device_id)
        if device and device.area_id == area_id:
            entity_ids.add(entry.entity_id)

    return sorted(entity_id for entity_id in entity_ids if hass.states.get(entity_id) is not None)


def _entity_snapshot(hass: HomeAssistant, entity_ids: Iterable[str]) -> list[dict[str, Any]]:
    """Return a compact snapshot for the given entities."""
    snapshot: list[dict[str, Any]] = []
    for entity_id in entity_ids:
        state = hass.states.get(entity_id)
        if state is None:
            continue
        snapshot.append(
            {
                "entity_id": entity_id,
                "state": state.state,
                "friendly_name": state.attributes.get("friendly_name", entity_id),
                "brightness": state.attributes.get("brightness"),
                "current_position": state.attributes.get("current_position"),
            }
        )
    return snapshot


CONDITION_ZH: dict[str, str] = {
    "clear-night": "晴（夜）",
    "cloudy": "多云",
    "fog": "雾",
    "hail": "冰雹",
    "lightning": "雷暴",
    "lightning-rainy": "雷阵雨",
    "partlycloudy": "局部多云",
    "pouring": "大雨",
    "rainy": "雨",
    "snowy": "雪",
    "snowy-rainy": "雨夹雪",
    "sunny": "晴",
    "windy": "大风",
    "exceptional": "极端天气",
}


def _get_weather_state(hass: HomeAssistant) -> Any | None:
    state = hass.states.get("weather.wo_de_jia")
    if state is None:
        weather_states = list(hass.states.async_all("weather"))
        if not weather_states:
            return None
        state = weather_states[0]
    return state


def _weather_snapshot_from_state(state: Any) -> dict[str, Any]:
    return {
        "entity_id": state.entity_id,
        "friendly_name": state.attributes.get("friendly_name", state.entity_id),
        "condition": state.state,
        "temperature": state.attributes.get("temperature"),
        "humidity": state.attributes.get("humidity"),
        "apparent_temperature": state.attributes.get("apparent_temperature"),
        "wind_speed": state.attributes.get("wind_speed"),
        "precipitation": state.attributes.get("precipitation"),
    }


def _weather_snapshot(hass: HomeAssistant) -> dict[str, Any] | None:
    """Return a compact snapshot for the preferred weather entity (current only)."""
    state = _get_weather_state(hass)
    if state is None:
        return None
    return _weather_snapshot_from_state(state)


def _condition_zh(condition: str | None) -> str:
    if not condition:
        return "未知"
    key = str(condition).strip().lower()
    return CONDITION_ZH.get(key, key)


def _normalize_forecast_entry(entry: Any) -> dict[str, Any]:
    if hasattr(entry, "as_dict"):
        entry = entry.as_dict()
    if not isinstance(entry, dict):
        return {}
    dt = entry.get("datetime")
    if hasattr(dt, "isoformat"):
        dt = dt.isoformat()
    return {
        "datetime": dt,
        "condition": entry.get("condition"),
        "temperature": entry.get("temperature"),
        "templow": entry.get("templow"),
        "precipitation": entry.get("precipitation"),
        "precipitation_probability": entry.get("precipitation_probability"),
        "wind_speed": entry.get("wind_speed"),
        "humidity": entry.get("humidity"),
    }


def _extract_forecast_list_from_response(
    response: Any, entity_id: str
) -> list[dict[str, Any]]:
    """Parse weather.get_forecasts return_response shapes across HA versions."""
    if not isinstance(response, dict):
        return []
    if entity_id in response and isinstance(response[entity_id], dict):
        raw = response[entity_id].get("forecast") or []
        return [_normalize_forecast_entry(item) for item in raw if item is not None]
    for key, value in response.items():
        if not isinstance(value, dict):
            continue
        if key == entity_id or key.startswith("weather."):
            raw = value.get("forecast") or []
            parsed = [_normalize_forecast_entry(item) for item in raw if item is not None]
            if parsed:
                return parsed
    return []


def _weather_entity_candidates(hass: HomeAssistant) -> list[str]:
    """Prefer primary weather entity, then any weather.* with forecast support."""
    preferred = _get_weather_state(hass)
    candidates: list[str] = []
    if preferred is not None:
        candidates.append(preferred.entity_id)
        linked = preferred.attributes.get("forecast_entity_id")
        if isinstance(linked, str) and linked.startswith("weather."):
            candidates.append(linked)
    for state in hass.states.async_all("weather"):
        if state.entity_id not in candidates:
            candidates.append(state.entity_id)
    return candidates


async def _load_forecast_daily(hass: HomeAssistant, entity_id: str) -> list[dict[str, Any]]:
    """Load daily forecast via HA service/API, falling back to state attributes."""
    try:
        await hass.services.async_call(
            "homeassistant",
            "update_entity",
            {"entity_id": entity_id},
            blocking=True,
        )
    except Exception as exc:
        _LOGGER.debug("update_entity before forecast failed for %s: %s", entity_id, exc)

    for forecast_type in ("daily", "hourly"):
        for payload in (
            {"type": forecast_type, "entity_id": entity_id},
            {"type": forecast_type},
        ):
            try:
                response = await hass.services.async_call(
                    "weather",
                    "get_forecasts",
                    payload,
                    blocking=True,
                    return_response=True,
                )
                parsed = _extract_forecast_list_from_response(response, entity_id)
                if parsed:
                    if forecast_type == "hourly" and len(parsed) > 24:
                        return parsed
                    if forecast_type == "daily":
                        return parsed
            except Exception as exc:
                _LOGGER.debug(
                    "weather.get_forecasts(%s, %s) failed: %s",
                    forecast_type,
                    payload,
                    exc,
                )

        try:
            from homeassistant.components.weather import async_get_forecasts

            result = await async_get_forecasts(hass, forecast_type, [entity_id])
            if result and entity_id in result:
                parsed = [
                    _normalize_forecast_entry(item)
                    for item in (result[entity_id].forecast or [])
                ]
                if parsed:
                    return parsed
        except TypeError:
            try:
                from homeassistant.components.weather import async_get_forecasts

                result = await async_get_forecasts(hass, [entity_id], forecast_type)
                if result and entity_id in result:
                    parsed = [
                        _normalize_forecast_entry(item)
                        for item in (result[entity_id].forecast or [])
                    ]
                    if parsed:
                        return parsed
            except Exception as exc:
                _LOGGER.debug("async_get_forecasts legacy failed: %s", exc)
        except Exception as exc:
            _LOGGER.debug("async_get_forecasts failed: %s", exc)

    state = hass.states.get(entity_id)
    if state is None:
        return []
    raw = state.attributes.get("forecast") or []
    return [
        _normalize_forecast_entry(item)
        for item in raw
        if isinstance(item, dict) or hasattr(item, "condition")
    ]


async def _weather_forecast_bundle(hass: HomeAssistant) -> dict[str, Any] | None:
    state = _get_weather_state(hass)
    if state is None:
        return None
    best_forecast: list[dict[str, Any]] = []
    best_entity = state.entity_id
    for entity_id in _weather_entity_candidates(hass):
        forecast_daily = await _load_forecast_daily(hass, entity_id)
        if len(forecast_daily) > len(best_forecast):
            best_forecast = forecast_daily
            best_entity = entity_id
    current_state = hass.states.get(best_entity) or state
    return {
        "entity_id": best_entity,
        "current": _weather_snapshot_from_state(current_state),
        "forecast_daily": best_forecast,
    }


def text_implies_scene_design(text: str) -> bool:
    """Scene planning phrases must not be treated as weather queries."""
    t = (text or "").strip()
    if len(t) < 4:
        return False
    if re.search(r"(创建|新建|设计|生成|规划|建立|做一?个).{0,24}场景", t):
        return True
    if "场景" in t and any(
        x in t for x in ("设计", "创建", "新建", "搭配", "营造", "看电影", "观影", "睡眠")
    ):
        return True
    if "帮我" in t and "场景" in t and not re.search(r"\d{1,2}\s*点", t):
        if not any(x in t for x in ("打开", "开启", "启动", "执行", "运行")):
            return True
    return False


def text_implies_weather_query(text: str) -> bool:
    t = (text or "").strip().lower()
    if len(t) < 2:
        return False
    if text_implies_scene_design(text):
        return False
    strong = (
        "天气",
        "气温",
        "下雨",
        "降雨",
        "下雪",
        "预报",
        "weather",
        "室外",
        "外面",
    )
    if any(k in t for k in strong):
        return True
    if text_implies_trip_planning(text):
        return False
    if any(k in t for k in ("明天", "后天", "今日", "今天")) and any(
        k in t for k in ("天气", "气温", "预报", "下雨", "带伞", "适合出门")
    ):
        return True
    if "适合" in t and any(k in t for k in ("出行", "出门", "天气")):
        return True
    if "怎么样" in t and "天气" in t:
        return True
    return False


def _parse_weather_day_offset(text: str) -> int | None:
    t = text or ""
    if any(x in t for x in ("后天",)):
        return 2
    if any(x in t for x in ("明天", "明日")):
        return 1
    if any(x in t for x in ("今天", "今日", "现在", "当前", "目前")):
        return 0
    return None


def _day_label(offset: int) -> str:
    return ("今天", "明天", "后天")[offset] if offset < 3 else f"第{offset + 1}天"


def _parse_forecast_item_date(item: dict[str, Any]) -> datetime | None:
    raw = item.get("datetime")
    if raw is None:
        return None
    if isinstance(raw, datetime):
        return raw
    if isinstance(raw, str):
        try:
            return datetime.fromisoformat(raw.replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _get_forecast_day(bundle: dict[str, Any], day_offset: int) -> dict[str, Any] | None:
    forecast = bundle.get("forecast_daily") or []
    if not forecast:
        return None
    target_date = (datetime.now() + timedelta(days=day_offset)).date()
    for item in forecast:
        parsed_dt = _parse_forecast_item_date(item)
        if parsed_dt is not None and parsed_dt.date() == target_date:
            return item
    if day_offset < len(forecast):
        return forecast[day_offset]
    return None


def _describe_forecast_day(day: dict[str, Any], day_offset: int) -> str:
    label = _day_label(day_offset)
    condition = _condition_zh(str(day.get("condition") or ""))
    hi = day.get("temperature")
    lo = day.get("templow")
    precip = day.get("precipitation")
    precip_prob = day.get("precipitation_probability")
    wind = day.get("wind_speed")

    parts = [f"{label}{condition}"]
    if hi is not None and lo is not None:
        parts.append(f"约 {lo}～{hi}°C")
    elif hi is not None:
        parts.append(f"高温约 {hi}°C")
    elif lo is not None:
        parts.append(f"低温约 {lo}°C")
    if precip_prob is not None:
        parts.append(f"降水概率 {precip_prob}%")
    elif precip not in (None, 0, 0.0):
        parts.append(f"降水量 {precip}")
    if wind is not None:
        parts.append(f"风速 {wind}")
    return "，".join(parts) + "。"


def _travel_advice_from_forecast(day: dict[str, Any], day_offset: int) -> str:
    label = _day_label(day_offset)
    condition = str(day.get("condition") or "").lower()
    hi = day.get("temperature")
    lo = day.get("templow")
    precip_prob = day.get("precipitation_probability") or 0

    if any(x in condition for x in ("rain", "pouring", "lightning", "snow", "hail")):
        return f"{label}可能有雨雪或强对流，不太适合长途出行；如必须出门请带伞、注意路况。"
    if precip_prob and float(precip_prob) >= 60:
        return f"{label}降水概率较高（约 {precip_prob}%），建议错峰出行并备好雨具。"
    temp = hi if hi is not None else lo
    if temp is not None and float(temp) >= 33:
        return f"{label}偏热，可以出行但请注意防晒、补水，避免正午暴晒。"
    if temp is not None and float(temp) <= 3:
        return f"{label}偏冷，出行请注意保暖，路面可能结冰。"
    if "wind" in condition:
        return f"{label}风较大，户外活动请注意安全。"
    return f"{label}天气整体较平稳，适合出行；出发前仍建议看一眼实时天气。"


async def try_delete_scene_reply(hass: HomeAssistant, text: str) -> str | None:
    """Delete a HomeAI scene when user says 删除某某场景."""
    t = (text or "").strip()
    if "删除" not in t or "场景" not in t:
        return None
    name = re.sub(r"^.*删除", "", t)
    name = name.replace("场景", "").replace("一下", "").strip(" ，,的")
    if not name:
        return "请说明要删除哪个场景，例如：删除观影场景。"
    try:
        entity_id = await delete_homeai_scene(hass, name)
    except ValueError as exc:
        return str(exc)
    except Exception as exc:
        return f"删除失败：{exc}"
    return f"已删除场景「{name}」（{entity_id}）。"


async def weather_query_reply(hass: HomeAssistant, text: str) -> str | None:
    """Fast local weather answer using entity forecast (no LLM)."""
    if not text_implies_weather_query(text):
        return None

    bundle = await _weather_forecast_bundle(hass)
    if not bundle:
        return None

    day_offset = _parse_weather_day_offset(text)
    wants_travel = any(k in text for k in ("出行", "出门", "适合", "建议", "要不要", "能不能", "可以吗"))
    name = bundle["current"].get("friendly_name", "天气")

    if day_offset is not None:
        day = _get_forecast_day(bundle, day_offset)
        if day is None:
            days = len(bundle.get("forecast_daily") or [])
            current = bundle.get("current") or {}
            fallback = _describe_weather(current) if current else ""
            hint = (
                f"已连接 {name}（{bundle.get('entity_id', '')}），"
                f"但暂时没有「{_day_label(day_offset)}」的逐日预报（当前读取到 {days} 条）。"
                "请在仪表盘打开天气卡片等待加载完成，或对天气实体执行「更新实体」后重试。"
            )
            if fallback and day_offset == 0:
                return f"{fallback} {hint}"
            return hint
        reply = f"{name}：{_describe_forecast_day(day, day_offset)}"
        if wants_travel:
            reply += " " + _travel_advice_from_forecast(day, day_offset)
        return reply

    if wants_travel:
        day = _get_forecast_day(bundle, 1) or _get_forecast_day(bundle, 0)
        if day:
            offset = 1 if _get_forecast_day(bundle, 1) else 0
            return (
                f"{name}：{_describe_forecast_day(day, offset)} "
                + _travel_advice_from_forecast(day, offset)
            )

    current = bundle["current"]
    reply = _describe_weather(current)
    forecast = bundle.get("forecast_daily") or []
    if len(forecast) > 1 and any(k in text for k in ("一周", "几天", "未来", "预报")):
        lines = [reply, "未来几天预报："]
        for idx in range(1, min(len(forecast), 7)):
            lines.append(_describe_forecast_day(forecast[idx], idx))
        return " ".join(lines)
    return reply


def _describe_weather(weather: dict[str, Any]) -> str:
    """Convert one weather snapshot into a short Chinese summary."""
    condition = _condition_zh(str(weather.get("condition") or "unknown"))
    temperature = weather.get("temperature")
    humidity = weather.get("humidity")
    wind_speed = weather.get("wind_speed")

    parts = [f"{weather.get('friendly_name', '当前天气')}现在{condition}"]
    if temperature is not None:
        parts.append(f"约 {temperature}°C")
    if humidity is not None:
        parts.append(f"湿度 {humidity}%")
    if wind_speed is not None:
        parts.append(f"风速 {wind_speed}")
    return "，".join(parts) + "。"


async def _list_scene_catalog(hass: HomeAssistant) -> list[dict[str, Any]]:
    """Return current scene entities with friendly names."""
    catalog: list[dict[str, Any]] = []
    for state in hass.states.async_all("scene"):
        catalog.append(
            {
                "entity_id": state.entity_id,
                "name": state.attributes.get("friendly_name", state.entity_id),
            }
        )
    catalog.sort(key=lambda item: item["name"])
    return catalog


def _find_scene_entity_id(hass: HomeAssistant, scene_name: str) -> str | None:
    """Resolve a scene by entity_id or friendly name (exact or single partial match)."""
    wanted = _normalize_text(scene_name)
    exact: list[str] = []
    partial: list[str] = []
    for state in hass.states.async_all("scene"):
        if state.entity_id == scene_name:
            return state.entity_id
        friendly_name = str(state.attributes.get("friendly_name", ""))
        norm_name = _normalize_text(friendly_name)
        norm_entity = _normalize_text(state.entity_id)
        if norm_name == wanted or norm_entity == wanted:
            exact.append(state.entity_id)
        elif wanted and (wanted in norm_name or norm_name in wanted):
            partial.append(state.entity_id)
    if len(exact) == 1:
        return exact[0]
    if len(exact) > 1:
        return exact[0]
    if len(partial) == 1:
        return partial[0]
    return None


def _normalize_text(value: str) -> str:
    """Normalize text for forgiving comparisons."""
    return re.sub(r"[\s_]+", "", value).lower()


_SCENE_SLUG_PARTS: tuple[tuple[str, str], ...] = (
    ("看电影", "kan_dian_shi"),
    ("看电视", "kan_dian_shi"),
    ("观影", "guan_ying"),
    ("回家", "hui_jia"),
    ("离家", "li_jia"),
    ("睡眠", "shui_mian"),
    ("睡觉", "shui_mian"),
    ("阅读", "yue_du"),
    ("聚会", "ju_hui"),
    ("浪漫", "lang_man"),
    ("工作", "gong_zuo"),
    ("放松", "fang_song"),
    ("起床", "qi_chuang"),
)


def _scene_name_to_slug(scene_name: str) -> str:
    """Map Chinese scene titles to readable ASCII slugs."""
    name = (scene_name or "").strip()
    parts: list[str] = []
    remaining = name
    for cn, slug in sorted(_SCENE_SLUG_PARTS, key=lambda item: -len(item[0])):
        if cn in remaining:
            parts.append(slug)
            remaining = remaining.replace(cn, "", 1)
    if parts:
        return "_".join(parts)
    digest = hashlib.md5(name.encode("utf-8")).hexdigest()[:8]
    return f"scene_{digest}"


def _make_scene_id(
    scene_name: str, existing_ids: set[str] | None = None
) -> str:
    """Create a HA-safe dynamic scene ID with a readable prefix."""
    existing = {str(x).strip() for x in (existing_ids or set()) if str(x).strip()}
    base = re.sub(r"[^a-z0-9]+", "_", (scene_name or "").lower()).strip("_")
    if not base or not re.search(r"[a-z]", base):
        base = _scene_name_to_slug(scene_name)
    base = re.sub(r"[^a-z0-9_]+", "_", base).strip("_") or "homeai"
    if len(base) > 48:
        base = base[:48]
    candidate = base
    suffix = 2
    while candidate in existing:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _find_stored_scene_id_by_name(library: dict[str, Any], scene_name: str) -> str | None:
    """Find a stored scene by display name."""
    wanted = _normalize_text(scene_name)
    for scene_id, scene in library.items():
        if _normalize_text(scene.get("name", "")) == wanted:
            return scene_id
    return None


def _intent_success_message(intent: str) -> str:
    """Convert known intents into friendly spoken feedback."""
    mapping = {
        "watch_tv": "已为你切换到观影模式。",
        "sleep_mode": "已切换到睡眠模式。",
        "lights_on": "灯已经打开。",
        "lights_off": "灯已经关闭。",
        "curtain_open": "窗帘已经打开。",
        "curtain_close": "窗帘已经关闭。",
        "owner_arrived": "欢迎回家。",
        "home_empty": "已切换到离家状态。",
    }
    return mapping.get(intent, f"已执行指令 {intent}。")
