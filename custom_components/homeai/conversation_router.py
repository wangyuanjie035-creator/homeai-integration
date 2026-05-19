"""Fast rule-based routing for HomeAI conversation (no LLM on simple/ambiguous paths)."""

from __future__ import annotations

import re
from typing import Any

from homeassistant.core import HomeAssistant

from .agent_runtime import (
    COMFORT_SWITCH_KEYWORDS,
    text_implies_scene_design,
    text_implies_trip_planning,
    text_implies_weather_query,
)
from .conversation_state import (
    INTENT_AMBIGUOUS,
    INTENT_CHITCHAT,
    INTENT_COMPLEX,
    INTENT_QUERY,
    INTENT_SIMPLE,
)

_CONTROL_DOMAINS = frozenset(
    {
        "light",
        "cover",
        "climate",
        "fan",
        "humidifier",
        "water_heater",
        "switch",
        "scene",
        "script",
        "input_boolean",
    }
)

_COMPLEX_PATTERNS = (
    re.compile(r"(创建|新建|设计|生成|规划|建立|做一?个|编一?个).{0,16}场景"),
    re.compile(r"场景.{0,12}(创建|新建|设计|生成|规划)"),
    re.compile(r"(规划|安排|制定).{0,12}(行程|计划|方案)"),
    re.compile(r"(行程|出行计划|旅行计划)"),
    re.compile(r"(自动化|定时).{0,8}(脚本|规则)"),
    re.compile(r"(氛围|环境).{0,6}(搭配|设计|营造)"),
)

_TURN_ON_WORDS = ("打开", "开启", "启动", "开", "turn on", "turn_on")
_TURN_OFF_WORDS = ("关闭", "关掉", "关上", "关", "turn off", "turn_off")
_CONTROL_HINTS = _TURN_ON_WORDS + _TURN_OFF_WORDS + (
    "调亮",
    "调暗",
    "亮度",
    "度",
    "场景",
    "模式",
)


def is_complex_intent(text: str) -> bool:
    t = (text or "").strip()
    if len(t) < 4:
        return False
    if any(p.search(t) for p in _COMPLEX_PATTERNS):
        return True
    if any(x in t for x in ("智能场景", "做个场景", "配个场景", "搭配场景")):
        return True
    if "帮我" in t and "场景" in t and not re.search(r"\d{1,2}\s*点", t):
        if not any(x in t for x in ("打开", "开启", "启动", "执行", "运行")):
            return True
    return False


def is_chitchat(text: str) -> bool:
    t = (text or "").strip().lower()
    if len(t) > 40:
        return False
    return any(
        x in t
        for x in (
            "你好",
            "您好",
            "早上好",
            "晚上好",
            "谢谢",
            "感谢",
            "再见",
            "你是谁",
            "你能做什么",
            "帮助",
            "hello",
            "hi",
        )
    )


def is_status_query(text: str) -> bool:
    t = text or ""
    if text_implies_scene_design(t):
        return False
    if text_implies_weather_query(t):
        return True
    return any(
        x in t
        for x in (
            "状态",
            "怎么样",
            "多少",
            "开着",
            "关着",
            "有哪些",
            "列出",
            "什么场景",
            "几个场景",
        )
    ) and any(x in t for x in ("灯", "场景", "设备", "空调", "窗帘", "温度", "湿度"))


def has_control_verb(text: str) -> bool:
    t = (text or "").lower()
    return any(x in t for x in _CONTROL_HINTS)


def _normalize_match_text(value: str) -> str:
    return re.sub(r"[\s_\-]+", "", (value or "").lower())


_PHRASE_SYNONYMS: dict[str, tuple[str, ...]] = {
    "取暖器": ("取暖", "暖气", "加热", "暖风机", "电暖", "电热", "地暖", "heater", "radiator"),
    "暖气": ("取暖", "暖气", "加热", "地暖", "heater"),
    "空调": ("空调", "climate", "制冷", "制热"),
    "灯": ("灯", "light", "照明", "筒灯", "射灯"),
    "窗帘": ("窗帘", "帘", "curtain", "百叶"),
    "风扇": ("风扇", "电扇", "fan"),
    "加湿器": ("加湿", "humidifier"),
    "热水器": ("热水器", "water_heater", "热水"),
}

_HEATING_DOMAINS = frozenset({"climate", "switch", "water_heater", "fan"})


def _combined_entity_text(entity: dict[str, Any]) -> str:
    return _normalize_match_text(
        " ".join(
            str(entity.get(key) or "")
            for key in ("name", "device_name", "area_name", "entity_id")
        )
    )


def _keywords_for_phrase(phrase: str) -> set[str]:
    norm = _normalize_match_text(phrase)
    keys: set[str] = set()
    if len(norm) >= 1:
        keys.add(norm)
    for label, syns in _PHRASE_SYNONYMS.items():
        label_norm = _normalize_match_text(label)
        if label in phrase or norm == label_norm or label_norm in norm:
            keys.add(label_norm)
            keys.update(_normalize_match_text(s) for s in syns)
    for kw in COMFORT_SWITCH_KEYWORDS:
        kn = _normalize_match_text(kw)
        if kn and (kn in norm or norm in kn):
            keys.add(kn)
    return {k for k in keys if len(k) >= 2}


def _extract_target_phrase(text: str) -> str | None:
    """Pull device phrase after 开/关 verbs, e.g. 开取暖器 -> 取暖器."""
    t = (text or "").strip()
    if not t:
        return None
    verbs = sorted(_TURN_ON_WORDS + _TURN_OFF_WORDS, key=len, reverse=True)
    for verb in verbs:
        if verb not in t:
            continue
        idx = t.find(verb)
        rest = t[idx + len(verb) :].strip()
        rest = re.sub(r"^(?:一下|下|了|啦|吧|呢|啊)+", "", rest).strip()
        rest = re.sub(r"[。.!！?？]+$", "", rest).strip()
        if len(rest) >= 1:
            return rest
    return None


def _entity_matches_phrase(entity: dict[str, Any], phrase: str) -> bool:
    combined = _combined_entity_text(entity)
    norm_phrase = _normalize_match_text(phrase)
    if not norm_phrase or not combined:
        return False
    if norm_phrase in combined or combined in norm_phrase:
        return True
    for kw in _keywords_for_phrase(phrase):
        if kw in combined:
            return True
    if len(norm_phrase) >= 2:
        hits = sum(1 for ch in norm_phrase if ch in combined)
        if hits >= max(2, int(len(norm_phrase) * 0.55)):
            return True
    return False


def _entity_matches_text(entity: dict[str, Any], text: str) -> bool:
    norm_text = _normalize_match_text(text)
    for key in ("name", "area_name", "device_name", "entity_id"):
        part = _normalize_match_text(str(entity.get(key) or ""))
        if len(part) >= 2 and part in norm_text:
            return True
    phrase = _extract_target_phrase(text)
    if phrase and _entity_matches_phrase(entity, phrase):
        return True
    return False


def _is_heating_entity(entity: dict[str, Any]) -> bool:
    domain = entity.get("domain")
    if domain in ("climate", "water_heater"):
        return True
    if domain == "switch":
        return bool(entity.get("comfort_device")) or any(
            _normalize_match_text(kw) in _combined_entity_text(entity)
            for kw in COMFORT_SWITCH_KEYWORDS
        )
    if domain == "fan":
        text = _combined_entity_text(entity)
        return any(x in text for x in ("暖", "heat", "heater"))
    return False


def _match_entities_for_text(
    text: str, pool: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Match controllable entities by name-in-text or extracted device phrase."""
    t = text or ""
    phrase = _extract_target_phrase(t)
    matched: list[dict[str, Any]] = []
    if phrase:
        matched = [e for e in pool if _entity_matches_phrase(e, phrase)]
    if not matched:
        matched = [e for e in pool if _entity_matches_text(e, t)]
    if matched or not phrase:
        return matched

    phrase_norm = _normalize_match_text(phrase)
    if any(x in phrase for x in ("取暖", "暖气", "取暖器", "暖风机", "加热", "地暖")):
        heaters = [e for e in pool if _is_heating_entity(e)]
        if len(heaters) == 1:
            return heaters
        if heaters:
            return heaters
    if "灯" in phrase or phrase_norm == "灯":
        lights = [e for e in pool if e.get("domain") == "light"]
        if len(lights) == 1:
            return lights
        return lights
    if any(x in phrase for x in ("窗帘", "帘")):
        covers = [e for e in pool if e.get("domain") == "cover"]
        if len(covers) == 1:
            return covers
        return covers
    if any(x in phrase for x in ("空调", "冷气", "冷气")):
        climates = [e for e in pool if e.get("domain") == "climate"]
        if len(climates) == 1:
            return climates
        return climates
    return matched


def _filter_controllable(entities: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [e for e in entities if e.get("domain") in _CONTROL_DOMAINS]


def _resolve_service(
    domain: str, text: str, *, default_on: bool | None = None
) -> str | None:
    t = text or ""
    if domain == "scene":
        return "turn_on"
    if domain == "script":
        return "turn_on"
    if any(x in t for x in _TURN_OFF_WORDS):
        if domain == "cover":
            return "close_cover"
        return "turn_off"
    if any(x in t for x in _TURN_ON_WORDS):
        if domain == "cover":
            return "open_cover"
        return "turn_on"
    if default_on is True:
        if domain == "cover":
            return "open_cover"
        return "turn_on"
    if default_on is False:
        if domain == "cover":
            return "close_cover"
        return "turn_off"
    return None


def _parse_brightness(text: str) -> dict[str, Any] | None:
    m = re.search(r"(\d{1,3})\s*%", text)
    if m:
        return {"brightness_pct": max(1, min(100, int(m.group(1))))}
    m = re.search(r"(\d{1,3})\s*度", text)
    if m and "温度" not in text and "气温" not in text:
        val = int(m.group(1))
        if val <= 100:
            return {"brightness_pct": val}
    return None


def _parse_climate_temp(text: str) -> dict[str, Any] | None:
    m = re.search(r"(\d{1,2})\s*度", text)
    if m and any(x in text for x in ("空调", "暖气", "制冷", "制热", "温度")):
        return {"temperature": float(m.group(1))}
    return None


def _parse_scene_by_name_action(
    text: str, pool: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Match 开启/启动 + arbitrary scene friendly name."""
    t = (text or "").strip()
    m = re.match(
        r"^(?:请|帮我|麻烦)?(?:启动|开启|执行|运行|打开)(?:一下|下)?\s*(.+?)(?:场景)?[。.!！?？]*$",
        t,
    )
    if not m:
        return None
    wanted = m.group(1).strip()
    if wanted in ("灯", "窗帘", "空调", "取暖器", "暖气") or len(wanted) < 2:
        return None
    norm_wanted = _normalize_match_text(wanted)
    scenes = [e for e in pool if e.get("domain") == "scene"]
    matched: list[dict[str, Any]] = []
    for entity in scenes:
        norm_name = _normalize_match_text(str(entity.get("name") or ""))
        if norm_wanted == norm_name or norm_wanted in norm_name or norm_name in norm_wanted:
            matched.append(entity)
    if len(matched) != 1:
        return None
    entity = matched[0]
    name = entity.get("name") or entity["entity_id"]
    return {
        "entity_id": entity["entity_id"],
        "service": "turn_on",
        "data": {},
        "reply": f"好的，已启动「{name}」。",
    }


def _parse_generic_light_action(
    text: str, pool: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """When only one light exists, map 开灯/关灯 directly."""
    lights = [e for e in pool if e.get("domain") == "light"]
    if len(lights) != 1:
        return None
    t = (text or "").strip()
    entity = lights[0]
    name = entity.get("name") or entity["entity_id"]
    turn_off = any(
        x in t
        for x in ("关灯", "关掉灯", "把灯关掉", "关一下灯", "熄灯")
    ) or (("关" in t or "关掉" in t) and "灯" in t and "开" not in t)
    turn_on = any(
        x in t for x in ("开灯", "打开灯", "把灯打开", "灯打开", "点亮")
    ) or (("开" in t or "打开" in t) and "灯" in t and not turn_off)
    if not turn_on and not turn_off:
        return None
    if turn_off:
        return {
            "entity_id": entity["entity_id"],
            "service": "turn_off",
            "data": {},
            "reply": f"好的，已关闭「{name}」。",
        }
    data: dict[str, Any] = {}
    bright = _parse_brightness(t)
    if bright:
        data.update(bright)
    return {
        "entity_id": entity["entity_id"],
        "service": "turn_on",
        "data": data,
        "reply": f"好的，已打开「{name}」。",
    }


def parse_simple_action(
    text: str, entities: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Return entity_id, service, data, reply when intent is unambiguous."""
    t = (text or "").strip()
    if not t or not has_control_verb(t):
        return None

    pool = _filter_controllable(entities)
    generic_light = _parse_generic_light_action(t, pool)
    if generic_light:
        return generic_light
    scene_by_name = _parse_scene_by_name_action(t, pool)
    if scene_by_name:
        return scene_by_name
    scene_hints = (
        ("回家场景", "回家"),
        ("离家场景", "离家"),
        ("看电视场景", "看电视"),
        ("睡眠场景", "睡眠"),
        ("观影", "看电视"),
    )
    for phrase, token in scene_hints:
        if token in t or phrase in t:
            for entity in pool:
                if entity.get("domain") != "scene":
                    continue
                name = str(entity.get("name") or "")
                if token in name or token in phrase:
                    return {
                        "entity_id": entity["entity_id"],
                        "service": "turn_on",
                        "data": {},
                        "reply": f"好的，已启动「{name}」。",
                    }

    matched = _match_entities_for_text(t, pool)
    if len(matched) != 1:
        return None

    entity = matched[0]
    domain = str(entity.get("domain") or "")
    service = _resolve_service(domain, t)
    if not service:
        return None

    data: dict[str, Any] = {}
    if domain == "light" and service == "turn_on":
        bright = _parse_brightness(t)
        if bright:
            data.update(bright)
    if domain == "climate" and service in ("turn_on", "set_temperature"):
        temp = _parse_climate_temp(t)
        if temp:
            service = "set_temperature"
            data.update(temp)

    name = entity.get("name") or entity["entity_id"]
    if service == "turn_on":
        reply = f"好的，已打开「{name}」。"
    elif service == "turn_off":
        reply = f"好的，已关闭「{name}」。"
    elif service == "open_cover":
        reply = f"好的，已打开「{name}」。"
    elif service == "close_cover":
        reply = f"好的，已关闭「{name}」。"
    elif service == "set_temperature":
        reply = f"好的，已将「{name}」设为 {data.get('temperature')}°C。"
    else:
        reply = f"好的，已操作「{name}」。"

    return {
        "entity_id": entity["entity_id"],
        "service": service,
        "data": data,
        "reply": reply,
    }


def is_ambiguous_control(text: str, entities: list[dict[str, Any]]) -> bool:
    t = text or ""
    if not has_control_verb(t):
        return False
    if parse_simple_action(t, entities):
        return False
    pool = _filter_controllable(entities)
    if any(x in t for x in ("开灯", "关灯", "把灯", "太亮", "太暗", "太冷", "太热")):
        lights = [e for e in pool if e.get("domain") == "light"]
        return len(lights) > 1
    matched = _match_entities_for_text(t, pool)
    if len(matched) > 1:
        return True
    if phrase := _extract_target_phrase(t):
        if any(x in phrase for x in ("取暖", "暖气", "取暖器", "灯", "窗帘")):
            return len(matched) == 0
    return False


def classify_intent_fast(text: str, catalog: dict[str, Any]) -> str:
    """Rule-based intent; only complex (and optional LLM fallback) needs the model."""
    t = (text or "").strip()
    entities = catalog.get("controllable_entities", [])

    if is_complex_intent(t) or text_implies_trip_planning(t):
        return INTENT_COMPLEX
    if text_implies_weather_query(t) or is_status_query(t):
        return INTENT_QUERY
    if parse_simple_action(t, entities):
        return INTENT_SIMPLE
    if is_ambiguous_control(t, entities):
        return INTENT_AMBIGUOUS
    if is_chitchat(t):
        return INTENT_CHITCHAT
    if _parse_generic_light_action(t, _filter_controllable(entities)):
        return INTENT_SIMPLE
    if has_control_verb(t):
        return INTENT_AMBIGUOUS
    return INTENT_CHITCHAT


def build_fast_clarification(
    text: str, entities: list[dict[str, Any]]
) -> tuple[str, list[str], str]:
    """Build question + option labels from real entities (instant)."""
    pool = _filter_controllable(entities)
    t = text or ""

    if any(x in t for x in ("灯", "亮", "暗")):
        targets = [e for e in pool if e.get("domain") == "light"][:6]
        if targets:
            options = [
                f"{e.get('area_name') or ''}{e.get('name', e['entity_id'])}".strip()
                for e in targets
            ]
            question = "请问要操作哪一盏灯？可以说序号或完整名称，例如「打开客厅灯」。"
            return question, options, "控制灯光"

    if any(x in t for x in ("窗帘", "窗", "帘")):
        targets = [e for e in pool if e.get("domain") == "cover"][:6]
        if targets:
            options = [e.get("name", e["entity_id"]) for e in targets]
            return "请问要操作哪个窗帘？", options, "控制窗帘"

    if any(x in t for x in ("取暖", "暖气", "取暖器", "暖风机", "加热", "地暖")):
        targets = [e for e in pool if _is_heating_entity(e)][:6]
        if targets:
            options = [e.get("name", e["entity_id"]) for e in targets]
            return "家里有多台取暖相关设备，请问要开哪一个？可以说完整名称。", options, "控制取暖设备"

    if any(x in t for x in ("冷", "热", "暖", "空调")):
        targets = [
            e
            for e in pool
            if e.get("domain") in ("climate", "switch", "fan", "water_heater")
            and (e.get("domain") != "switch" or e.get("comfort_device"))
        ][:6]
        if targets:
            options = [e.get("name", e["entity_id"]) for e in targets]
            return "请问要调节哪个设备？", options, "调节温度/设备"

    targets = pool[:6]
    options = [e.get("name", e["entity_id"]) for e in targets] if targets else []
    question = "指令还不够具体。请说明要操作的设备，例如「打开客厅灯」或「启动回家场景」。"
    return question, options, t


def parse_confirmation_fast(text: str) -> dict[str, Any]:
    """Rule-based confirm / cancel / modify (no LLM)."""
    t = (text or "").strip()
    if not t:
        return {"confirmed": None, "response": "请说「确认」执行，或说「取消」。"}

    cancel_words = ("取消", "不要", "算了", "不用", "先不", "放弃", "重来")
    if any(x in t for x in cancel_words):
        return {"confirmed": False, "cancel": True}

    confirm_words = (
        "确认",
        "可以",
        "好的",
        "好",
        "行",
        "同意",
        "执行",
        "创建",
        "没问题",
        "嗯",
        "是的",
        "对",
        "就这样",
        "播报",
    )
    if t in confirm_words or any(t == w or t.startswith(w) for w in confirm_words):
        return {"confirmed": True, "cancel": False}

    if len(t) >= 2:
        return {"confirmed": False, "cancel": False, "modifications": t}

    return {"confirmed": None, "response": "请说「确认」执行，或说明要修改的地方。"}


def fast_chitchat_reply(text: str) -> str:
    t = (text or "").strip().lower()
    if any(x in t for x in ("谢谢", "感谢")):
        return "不客气，有需要随时叫我。"
    if any(x in t for x in ("再见", "拜拜")):
        return "再见，祝生活愉快。"
    if any(x in t for x in ("你是谁", "你叫什么", "你能做什么", "帮助")):
        return (
            "我是 HomeAI 智能家居助手。可以秒级控制灯光、场景、窗帘等设备；"
            "复杂需求如创建场景、规划方案会稍等片刻再回复。直接说指令即可。"
        )
    return (
        "你好，我是 HomeAI。可以说「打开客厅灯」「启动回家场景」「明天天气怎么样」，"
        "或「帮我设计一个观影场景」。"
    )


async def fast_query_reply(hass: HomeAssistant, text: str) -> str | None:
    """Non-LLM answers for status / weather queries."""
    from .agent_runtime import weather_query_reply

    weather = await weather_query_reply(hass, text)
    if weather:
        return weather

    t = text or ""
    if not is_status_query(t):
        return None

    if "场景" in t:
        scenes = []
        for state in hass.states.async_all("scene"):
            name = state.attributes.get("friendly_name", state.entity_id)
            scenes.append(f"• {name}")
        if scenes:
            return "当前可用场景：\n" + "\n".join(scenes[:20])
        return "当前没有可用的场景实体。"

    if "灯" in t:
        lines = []
        for state in hass.states.async_all("light"):
            name = state.attributes.get("friendly_name", state.entity_id)
            st = "开" if state.state == "on" else "关"
            lines.append(f"• {name}：{st}")
        if lines:
            return "当前灯光状态：\n" + "\n".join(lines[:25])
        return "未找到灯光设备。"

    return None


def resolve_clarification_choice(
    text: str, options: list[str], entities: list[dict[str, Any]]
) -> dict[str, Any] | None:
    """Map user follow-up (序号 or名称) to a simple action."""
    t = (text or "").strip()
    if t.isdigit():
        idx = int(t) - 1
        if 0 <= idx < len(options):
            label = options[idx]
            for entity in _filter_controllable(entities):
                name = str(entity.get("name") or "")
                area = str(entity.get("area_name") or "")
                if label in name or label in f"{area}{name}" or name in label:
                    verb = "打开" if "关" not in t else "打开"
                    return parse_simple_action(f"{verb}{label}", entities)
            return parse_simple_action(f"打开{label}", entities)

    combined = t
    if not has_control_verb(t) and options:
        combined = f"打开{options[0].split()[-1] if options else t} {t}"
    return parse_simple_action(combined, entities) or parse_simple_action(t, entities)
