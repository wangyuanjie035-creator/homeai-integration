"""
HomeAI Vision custom integration.

This integration keeps the heavy AI dependencies out of Home Assistant's
startup path. Voice intents and camera events are normalized into MQTT
messages, then routed to local HA scenes or service calls.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path
from typing import Any

from homeassistant.components import mqtt
from homeassistant.components.conversation import async_set_agent, async_unset_agent
from homeassistant.config_entries import ConfigEntry
from homeassistant.core import HomeAssistant, ServiceCall

from .agent_runtime import (
    ensure_domain_data,
    ensure_scene_library_loaded,
    handle_agent_request,
    publish_agent_state,
    publish_ai_provider_state,
    restore_stored_scenes,
)
try:
    from .conversation_agent import HomeAIConversationAgent
except ImportError:
    HomeAIConversationAgent = None  # type: ignore[assignment]
from .const import (
    AI_PROVIDER_DISABLED,
    CONF_AGENT_REQUEST_TOPIC_PREFIX,
    CONF_AGENT_RESULT_TOPIC_PREFIX,
    CONF_AGENT_STATUS_TOPIC,
    CONF_AI_API_KEY,
    CONF_AI_BASE_URL,
    CONF_AI_FALLBACK_PROVIDER,
    CONF_AI_MODEL,
    CONF_AI_PROVIDER,
    CONF_AI_TIMEOUT_SEC,
    CONF_COVERS_AREA_ID,
    CONF_ENTRY_ZONE,
    CONF_FACE_THRESHOLD,
    CONF_FRIGATE_EVENT_TOPIC,
    CONF_FRIGATE_URL,
    CONF_HOMECOMING_SCENE,
    CONF_INTENT_TOPIC_PREFIX,
    CONF_LEAVING_SCENE,
    CONF_LIGHTS_AREA_ID,
    CONF_NOTIFY_SERVICE,
    CONF_PRESENCE_TOPIC,
    CONF_SLEEP_SCENE,
    CONF_VISION_HOME_EMPTY_TIMEOUT_SEC,
    CONF_VISION_NO_PERSON_TRIGGERS_LEAVE,
    CONF_VISION_REQUIRE_KNOWN_PERSON,
    CONF_VISION_TOPIC_PREFIX,
    CONF_WATCH_TV_SCENE,
    DEFAULT_AGENT_REQUEST_TOPIC_PREFIX,
    DEFAULT_AGENT_RESULT_TOPIC_PREFIX,
    DEFAULT_AGENT_STATUS_TOPIC,
    DEFAULT_AI_API_KEY,
    DEFAULT_AI_BASE_URL,
    DEFAULT_AI_FALLBACK_PROVIDER,
    DEFAULT_AI_MODEL,
    DEFAULT_AI_PROVIDER,
    DEFAULT_AI_TIMEOUT_SEC,
    DEFAULT_COVERS_AREA_ID,
    DEFAULT_ENTRY_ZONE,
    DEFAULT_FACE_THRESHOLD,
    DEFAULT_FRIGATE_EVENT_TOPIC,
    DEFAULT_FRIGATE_URL,
    DEFAULT_HOMECOMING_SCENE,
    DEFAULT_INTENT_TOPIC_PREFIX,
    DEFAULT_LEAVING_SCENE,
    DEFAULT_LIGHTS_AREA_ID,
    DEFAULT_PRESENCE_TOPIC,
    DEFAULT_SLEEP_SCENE,
    DEFAULT_VISION_HOME_EMPTY_TIMEOUT_SEC,
    DEFAULT_VISION_NO_PERSON_TRIGGERS_LEAVE,
    DEFAULT_VISION_REQUIRE_KNOWN_PERSON,
    DEFAULT_VISION_TOPIC_PREFIX,
    DEFAULT_WATCH_TV_SCENE,
    DOMAIN,
    SERVICE_APPLY_SCENE_DRAFT,
    SERVICE_CANCEL_SCENE_DRAFT,
    SERVICE_DRAFT_SCENE,
    SERVICE_GET_AGENT_CONTEXT,
    SERVICE_IDENTIFY,
    SERVICE_LIST_SCENES,
    SERVICE_DELETE_SCENE,
    SERVICE_REFINE_SCENE_DRAFT,
    SERVICE_SET_HOME,
    SERVICE_SUGGEST_SCENE,
    STATE_HOME_EMPTY,
    STATE_OWNER_HOME,
)

_LOGGER = logging.getLogger(__name__)


async def async_setup(hass: HomeAssistant, config: dict[str, Any]) -> bool:
    """Set up the HomeAI domain."""
    ensure_domain_data(hass)
    return True


async def async_migrate_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Add new config keys without breaking existing installations."""
    if entry.version > 3:
        return False
    new_data = dict(entry.data)
    if entry.version == 1:
        new_data.setdefault(
            CONF_VISION_NO_PERSON_TRIGGERS_LEAVE,
            DEFAULT_VISION_NO_PERSON_TRIGGERS_LEAVE,
        )
    if entry.version < 3:
        new_data.setdefault(CONF_AI_PROVIDER, DEFAULT_AI_PROVIDER)
        new_data.setdefault(CONF_AI_BASE_URL, DEFAULT_AI_BASE_URL)
        new_data.setdefault(CONF_AI_API_KEY, DEFAULT_AI_API_KEY)
        new_data.setdefault(CONF_AI_MODEL, DEFAULT_AI_MODEL)
        new_data.setdefault(CONF_AI_TIMEOUT_SEC, DEFAULT_AI_TIMEOUT_SEC)
        new_data.setdefault(CONF_AI_FALLBACK_PROVIDER, DEFAULT_AI_FALLBACK_PROVIDER)
        hass.config_entries.async_update_entry(entry, data=new_data, version=3)
    return True


async def async_setup_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Set up HomeAI from a config entry."""
    domain_data = ensure_domain_data(hass)
    await ensure_scene_library_loaded(hass)
    await restore_stored_scenes(hass)

    entry_config = _entry_config(entry)
    runtime = {
        "entry_id": entry.entry_id,
        "config": entry_config,
        "home_members": set(),
        "last_intent": None,
        "last_person": None,
        "last_vision_event": None,
        "last_vision_camera": None,
        "last_vision_timestamp": None,
        "pending_proposal": None,
        "agent_last_request_type": None,
        "agent_last_response": None,
        "last_scene_applied": None,
        "last_scene_entity_id": None,
        "ai_provider_state": {
            "state": (
                "disabled"
                if entry_config[CONF_AI_PROVIDER] == AI_PROVIDER_DISABLED
                else "idle"
            ),
            "provider": "",
            "model": "",
            "last_error": "",
            "last_elapsed_ms": 0,
            "last_success": None,
            "updated_at": None,
        },
        "state": STATE_HOME_EMPTY,
        "unsubscribers": [],
    }
    domain_data["entries"][entry.entry_id] = runtime

    await _register_services(hass)

    runtime["unsubscribers"].append(await _subscribe_intents(hass, runtime))
    runtime["unsubscribers"].append(await _subscribe_agent_requests(hass, runtime))
    runtime["unsubscribers"].append(await _subscribe_vision(hass, runtime))
    runtime["unsubscribers"].append(await _subscribe_frigate(hass, runtime))

    if HomeAIConversationAgent is not None:
        try:
            conversation_agent = HomeAIConversationAgent(hass)
            _LOGGER.info("Registering HomeAI conversation agent...")
            async_set_agent(hass, entry, conversation_agent)
            runtime["conversation_agent"] = conversation_agent
            _LOGGER.info("HomeAI conversation agent registered successfully")
        except TypeError:
            try:
                async_set_agent(hass, conversation_agent)
                runtime["conversation_agent"] = conversation_agent
                _LOGGER.info("HomeAI conversation agent registered (2-arg API)")
            except Exception as exc2:
                _LOGGER.warning("HomeAI agent registration failed: %s", exc2)
        except Exception as exc:
            _LOGGER.warning("HomeAI agent registration failed: %s", exc)
    else:
        _LOGGER.warning("HomeAI conversation_agent module failed to import")

    await _publish_presence_state(hass, runtime)
    await publish_agent_state(hass, runtime)
    await publish_ai_provider_state(hass, runtime)
    _LOGGER.info("HomeAI Vision started for entry %s", entry.entry_id)
    return True


async def async_unload_entry(hass: HomeAssistant, entry: ConfigEntry) -> bool:
    """Unload a config entry."""
    domain_data = hass.data.get(DOMAIN, {})
    runtime = domain_data.get("entries", {}).pop(entry.entry_id, None)
    if runtime:
        for unsubscribe in runtime["unsubscribers"]:
            unsubscribe()
        conversation_agent = runtime.pop("conversation_agent", None)
        if conversation_agent is not None:
            try:
                async_unset_agent(hass, entry)
            except TypeError:
                try:
                    async_unset_agent(hass)
                except Exception:
                    pass

    if not domain_data.get("entries"):
        await _unregister_services(hass)

    return True


def _entry_config(entry: ConfigEntry) -> dict[str, Any]:
    """Build the normalized runtime config."""
    merged = dict(entry.data)
    if entry.options:
        merged.update(entry.options)
    return {
        CONF_FRIGATE_URL: merged.get(CONF_FRIGATE_URL, DEFAULT_FRIGATE_URL),
        CONF_FRIGATE_EVENT_TOPIC: merged.get(
            CONF_FRIGATE_EVENT_TOPIC, DEFAULT_FRIGATE_EVENT_TOPIC
        ),
        CONF_ENTRY_ZONE: merged.get(CONF_ENTRY_ZONE, DEFAULT_ENTRY_ZONE),
        CONF_INTENT_TOPIC_PREFIX: merged.get(
            CONF_INTENT_TOPIC_PREFIX, DEFAULT_INTENT_TOPIC_PREFIX
        ),
        CONF_PRESENCE_TOPIC: merged.get(CONF_PRESENCE_TOPIC, DEFAULT_PRESENCE_TOPIC),
        CONF_VISION_TOPIC_PREFIX: merged.get(
            CONF_VISION_TOPIC_PREFIX, DEFAULT_VISION_TOPIC_PREFIX
        ).strip(),
        CONF_VISION_HOME_EMPTY_TIMEOUT_SEC: int(
            merged.get(
                CONF_VISION_HOME_EMPTY_TIMEOUT_SEC,
                DEFAULT_VISION_HOME_EMPTY_TIMEOUT_SEC,
            )
        ),
        CONF_VISION_NO_PERSON_TRIGGERS_LEAVE: bool(
            merged.get(
                CONF_VISION_NO_PERSON_TRIGGERS_LEAVE,
                DEFAULT_VISION_NO_PERSON_TRIGGERS_LEAVE,
            )
        ),
        CONF_VISION_REQUIRE_KNOWN_PERSON: bool(
            merged.get(
                CONF_VISION_REQUIRE_KNOWN_PERSON,
                DEFAULT_VISION_REQUIRE_KNOWN_PERSON,
            )
        ),
        CONF_NOTIFY_SERVICE: merged.get(CONF_NOTIFY_SERVICE, "").strip(),
        CONF_HOMECOMING_SCENE: merged.get(
            CONF_HOMECOMING_SCENE, DEFAULT_HOMECOMING_SCENE
        ).strip(),
        CONF_LEAVING_SCENE: merged.get(
            CONF_LEAVING_SCENE, DEFAULT_LEAVING_SCENE
        ).strip(),
        CONF_WATCH_TV_SCENE: merged.get(
            CONF_WATCH_TV_SCENE, DEFAULT_WATCH_TV_SCENE
        ).strip(),
        CONF_SLEEP_SCENE: merged.get(CONF_SLEEP_SCENE, DEFAULT_SLEEP_SCENE).strip(),
        CONF_LIGHTS_AREA_ID: merged.get(
            CONF_LIGHTS_AREA_ID, DEFAULT_LIGHTS_AREA_ID
        ).strip(),
        CONF_COVERS_AREA_ID: merged.get(
            CONF_COVERS_AREA_ID, DEFAULT_COVERS_AREA_ID
        ).strip(),
        CONF_FACE_THRESHOLD: float(
            merged.get(CONF_FACE_THRESHOLD, DEFAULT_FACE_THRESHOLD)
        ),
        CONF_AGENT_REQUEST_TOPIC_PREFIX: merged.get(
            CONF_AGENT_REQUEST_TOPIC_PREFIX, DEFAULT_AGENT_REQUEST_TOPIC_PREFIX
        ).strip(),
        CONF_AGENT_RESULT_TOPIC_PREFIX: merged.get(
            CONF_AGENT_RESULT_TOPIC_PREFIX, DEFAULT_AGENT_RESULT_TOPIC_PREFIX
        ).strip(),
        CONF_AGENT_STATUS_TOPIC: merged.get(
            CONF_AGENT_STATUS_TOPIC, DEFAULT_AGENT_STATUS_TOPIC
        ).strip(),
        CONF_AI_PROVIDER: merged.get(CONF_AI_PROVIDER, DEFAULT_AI_PROVIDER).strip(),
        CONF_AI_BASE_URL: merged.get(CONF_AI_BASE_URL, DEFAULT_AI_BASE_URL).strip(),
        CONF_AI_API_KEY: merged.get(CONF_AI_API_KEY, DEFAULT_AI_API_KEY).strip(),
        CONF_AI_MODEL: merged.get(CONF_AI_MODEL, DEFAULT_AI_MODEL).strip(),
        CONF_AI_TIMEOUT_SEC: int(
            merged.get(CONF_AI_TIMEOUT_SEC, DEFAULT_AI_TIMEOUT_SEC)
        ),
        CONF_AI_FALLBACK_PROVIDER: merged.get(
            CONF_AI_FALLBACK_PROVIDER, DEFAULT_AI_FALLBACK_PROVIDER
        ).strip(),
    }


async def _register_services(hass: HomeAssistant) -> None:
    """Register integration services once per domain."""
    domain_data = hass.data[DOMAIN]
    if domain_data["services_registered"]:
        return

    async def handle_identify(call: ServiceCall) -> None:
        runtime = _select_runtime(hass, call.data.get("entry_id"))
        if runtime is None:
            _LOGGER.warning("HomeAI identify skipped: no active config entry")
            return

        camera_entity = call.data.get("camera_entity", "camera.doorbell")
        image_data = await _capture_snapshot(hass, camera_entity)
        if image_data is None:
            _LOGGER.warning("Snapshot capture failed for %s", camera_entity)
            return

        result = await hass.async_add_executor_job(
            _identify_person,
            image_data,
            hass.config.config_dir,
            runtime["config"][CONF_FACE_THRESHOLD],
        )
        if not result:
            return

        if result["is_known"]:
            await _publish_intent(
                hass,
                runtime,
                {
                    "intent": "owner_arrived",
                    "person": result["name"],
                    "confidence": result["confidence"],
                    "source": "manual",
                    "timestamp": datetime.now().isoformat(),
                },
            )

    async def handle_set_home(call: ServiceCall) -> None:
        runtime = _select_runtime(hass, call.data.get("entry_id"))
        if runtime is None:
            _LOGGER.warning("HomeAI set_home skipped: no active config entry")
            return

        person = call.data.get("person", "主人")
        state = call.data.get("state", "home")

        if state == "home":
            runtime["home_members"].add(person)
            runtime["state"] = STATE_OWNER_HOME
            await _publish_intent(
                hass,
                runtime,
                {
                    "intent": "owner_arrived",
                    "person": person,
                    "confidence": 1.0,
                    "source": "manual",
                    "timestamp": datetime.now().isoformat(),
                },
            )
        else:
            runtime["home_members"].discard(person)
            if not runtime["home_members"]:
                runtime["state"] = STATE_HOME_EMPTY
                await _publish_intent(
                    hass,
                    runtime,
                    {
                        "intent": "home_empty",
                        "person": person,
                        "confidence": 1.0,
                        "source": "manual",
                        "timestamp": datetime.now().isoformat(),
                    },
                )
            else:
                await _publish_presence_state(hass, runtime)

    async def handle_draft_scene(call: ServiceCall) -> None:
        runtime = _select_runtime(hass, call.data.get("entry_id"))
        if runtime is None:
            _LOGGER.warning("HomeAI draft_scene skipped: no active config entry")
            return
        await handle_agent_request(
            hass,
            runtime,
            {
                "request_type": "draft_scene",
                "scene_name": call.data.get("scene_name", ""),
                "summary": call.data.get("summary", ""),
                "operations": call.data.get("operations", []),
                "source": "service",
            },
            _handle_intent,
        )

    async def handle_apply_scene_draft(call: ServiceCall) -> None:
        runtime = _select_runtime(hass, call.data.get("entry_id"))
        if runtime is None:
            _LOGGER.warning("HomeAI apply_scene_draft skipped: no active config entry")
            return
        await handle_agent_request(
            hass,
            runtime,
            {
                "request_type": "apply_draft",
                "proposal_id": call.data.get("proposal_id", ""),
                "source": "service",
            },
            _handle_intent,
        )

    async def handle_cancel_scene_draft(call: ServiceCall) -> None:
        runtime = _select_runtime(hass, call.data.get("entry_id"))
        if runtime is None:
            _LOGGER.warning("HomeAI cancel_scene_draft skipped: no active config entry")
            return
        await handle_agent_request(
            hass,
            runtime,
            {
                "request_type": "cancel_draft",
                "proposal_id": call.data.get("proposal_id", ""),
                "source": "service",
            },
            _handle_intent,
        )

    async def handle_suggest_scene(call: ServiceCall) -> None:
        runtime = _select_runtime(hass, call.data.get("entry_id"))
        if runtime is None:
            _LOGGER.warning("HomeAI suggest_scene skipped: no active config entry")
            return
        await handle_agent_request(
            hass,
            runtime,
            {
                "request_type": "suggest_scene",
                "hint": call.data.get("hint", ""),
                "source": "service",
            },
            _handle_intent,
        )

    async def handle_refine_scene_draft(call: ServiceCall) -> None:
        runtime = _select_runtime(hass, call.data.get("entry_id"))
        if runtime is None:
            _LOGGER.warning("HomeAI refine_scene_draft skipped: no active config entry")
            return
        await handle_agent_request(
            hass,
            runtime,
            {
                "request_type": "refine_scene_draft",
                "instruction": call.data.get("instruction", ""),
                "hint": call.data.get("hint", ""),
                "source": "service",
            },
            _handle_intent,
        )

    async def handle_list_scenes(call: ServiceCall) -> None:
        runtime = _select_runtime(hass, call.data.get("entry_id"))
        if runtime is None:
            _LOGGER.warning("HomeAI list_scenes skipped: no active config entry")
            return
        await handle_agent_request(
            hass,
            runtime,
            {"request_type": "list_scenes", "source": "service"},
            _handle_intent,
        )

    async def handle_delete_scene(call: ServiceCall) -> None:
        runtime = _select_runtime(hass, call.data.get("entry_id"))
        if runtime is None:
            _LOGGER.warning("HomeAI delete_scene skipped: no active config entry")
            return
        scene_name = str(call.data.get("scene_name") or "").strip()
        if not scene_name:
            _LOGGER.warning("HomeAI delete_scene skipped: missing scene_name")
            return
        from .agent_runtime import delete_homeai_scene

        try:
            entity_id = await delete_homeai_scene(hass, scene_name)
        except ValueError as exc:
            await hass.services.async_call(
                "persistent_notification",
                "create",
                {
                    "title": "HomeAI：删除场景失败",
                    "message": str(exc),
                    "notification_id": "homeai_delete_scene",
                },
                blocking=False,
            )
            return
        await hass.services.async_call(
            "persistent_notification",
            "create",
            {
                "title": "HomeAI：场景已删除",
                "message": f"已删除 {entity_id}。",
                "notification_id": "homeai_delete_scene",
            },
            blocking=False,
        )

    async def handle_get_agent_context(call: ServiceCall) -> None:
        runtime = _select_runtime(hass, call.data.get("entry_id"))
        if runtime is None:
            _LOGGER.warning("HomeAI get_agent_context skipped: no active config entry")
            return
        await handle_agent_request(
            hass,
            runtime,
            {
                "request_type": "get_context",
                "hint": call.data.get("hint", ""),
                "source": "service",
            },
            _handle_intent,
        )

    hass.services.async_register(DOMAIN, SERVICE_IDENTIFY, handle_identify)
    hass.services.async_register(DOMAIN, SERVICE_SET_HOME, handle_set_home)
    hass.services.async_register(DOMAIN, SERVICE_DRAFT_SCENE, handle_draft_scene)
    hass.services.async_register(
        DOMAIN, SERVICE_APPLY_SCENE_DRAFT, handle_apply_scene_draft
    )
    hass.services.async_register(
        DOMAIN, SERVICE_CANCEL_SCENE_DRAFT, handle_cancel_scene_draft
    )
    hass.services.async_register(DOMAIN, SERVICE_SUGGEST_SCENE, handle_suggest_scene)
    hass.services.async_register(
        DOMAIN, SERVICE_REFINE_SCENE_DRAFT, handle_refine_scene_draft
    )
    hass.services.async_register(DOMAIN, SERVICE_LIST_SCENES, handle_list_scenes)
    hass.services.async_register(DOMAIN, SERVICE_DELETE_SCENE, handle_delete_scene)
    hass.services.async_register(
        DOMAIN, SERVICE_GET_AGENT_CONTEXT, handle_get_agent_context
    )
    domain_data["services_registered"] = True


async def _unregister_services(hass: HomeAssistant) -> None:
    """Remove services when the last config entry is unloaded."""
    if hass.services.has_service(DOMAIN, SERVICE_IDENTIFY):
        hass.services.async_remove(DOMAIN, SERVICE_IDENTIFY)
    if hass.services.has_service(DOMAIN, SERVICE_SET_HOME):
        hass.services.async_remove(DOMAIN, SERVICE_SET_HOME)
    if hass.services.has_service(DOMAIN, SERVICE_DRAFT_SCENE):
        hass.services.async_remove(DOMAIN, SERVICE_DRAFT_SCENE)
    if hass.services.has_service(DOMAIN, SERVICE_APPLY_SCENE_DRAFT):
        hass.services.async_remove(DOMAIN, SERVICE_APPLY_SCENE_DRAFT)
    if hass.services.has_service(DOMAIN, SERVICE_CANCEL_SCENE_DRAFT):
        hass.services.async_remove(DOMAIN, SERVICE_CANCEL_SCENE_DRAFT)
    if hass.services.has_service(DOMAIN, SERVICE_SUGGEST_SCENE):
        hass.services.async_remove(DOMAIN, SERVICE_SUGGEST_SCENE)
    if hass.services.has_service(DOMAIN, SERVICE_REFINE_SCENE_DRAFT):
        hass.services.async_remove(DOMAIN, SERVICE_REFINE_SCENE_DRAFT)
    if hass.services.has_service(DOMAIN, SERVICE_LIST_SCENES):
        hass.services.async_remove(DOMAIN, SERVICE_LIST_SCENES)
    if hass.services.has_service(DOMAIN, SERVICE_DELETE_SCENE):
        hass.services.async_remove(DOMAIN, SERVICE_DELETE_SCENE)
    if hass.services.has_service(DOMAIN, SERVICE_GET_AGENT_CONTEXT):
        hass.services.async_remove(DOMAIN, SERVICE_GET_AGENT_CONTEXT)
    hass.data[DOMAIN]["services_registered"] = False


def _select_runtime(hass: HomeAssistant, entry_id: str | None) -> dict[str, Any] | None:
    """Return the selected runtime or the first active entry."""
    entries = hass.data.get(DOMAIN, {}).get("entries", {})
    if entry_id:
        return entries.get(entry_id)
    return next(iter(entries.values()), None)


async def _subscribe_intents(hass: HomeAssistant, runtime: dict[str, Any]):
    """Subscribe to normalized HomeAI intents."""
    topic = f"{runtime['config'][CONF_INTENT_TOPIC_PREFIX]}/#"

    async def on_intent_message(msg) -> None:
        try:
            payload = json.loads(msg.payload)
            await _handle_intent(hass, runtime, payload)
        except json.JSONDecodeError:
            _LOGGER.warning("Invalid HomeAI intent payload: %s", msg.payload)
        except Exception:
            _LOGGER.exception("Unhandled HomeAI intent error")

    unsubscribe = await mqtt.async_subscribe(hass, topic, on_intent_message)
    _LOGGER.info("Subscribed to HomeAI intent topic %s", topic)
    return unsubscribe


async def _subscribe_agent_requests(hass: HomeAssistant, runtime: dict[str, Any]):
    """Subscribe to structured agent requests."""
    topic = f"{runtime['config'][CONF_AGENT_REQUEST_TOPIC_PREFIX]}/#"

    async def on_agent_message(msg) -> None:
        try:
            payload = json.loads(msg.payload)
            await handle_agent_request(hass, runtime, payload, _handle_intent)
        except json.JSONDecodeError:
            _LOGGER.warning("Invalid HomeAI agent payload: %s", msg.payload)
        except Exception:
            _LOGGER.exception("Unhandled HomeAI agent error")

    unsubscribe = await mqtt.async_subscribe(hass, topic, on_agent_message)
    _LOGGER.info("Subscribed to HomeAI agent topic %s", topic)
    return unsubscribe


async def _subscribe_frigate(hass: HomeAssistant, runtime: dict[str, Any]):
    """Subscribe to Frigate person events."""
    topic = runtime["config"][CONF_FRIGATE_EVENT_TOPIC]

    async def on_frigate_event(msg) -> None:
        try:
            event = json.loads(msg.payload)
        except json.JSONDecodeError:
            _LOGGER.warning("Invalid Frigate event payload: %s", msg.payload)
            return

        after = event.get("after", {})
        entered = set(after.get("entered_zones", []))
        if after.get("label") != "person":
            return
        if event.get("type") not in ("new", "update"):
            return
        if runtime["config"][CONF_ENTRY_ZONE] not in entered:
            return

        event_id = after.get("id")
        if not event_id:
            return

        hass.async_create_task(_recognize_from_frigate(hass, runtime, event_id))

    unsubscribe = await mqtt.async_subscribe(hass, topic, on_frigate_event)
    _LOGGER.info("Subscribed to Frigate topic %s", topic)
    return unsubscribe


async def _subscribe_vision(hass: HomeAssistant, runtime: dict[str, Any]):
    """Subscribe to local USB camera vision events."""
    topic = f"{runtime['config'][CONF_VISION_TOPIC_PREFIX]}/#"

    async def on_vision_message(msg) -> None:
        try:
            payload = json.loads(msg.payload)
            await _handle_vision_event(hass, runtime, msg.topic, payload)
        except json.JSONDecodeError:
            _LOGGER.warning("Invalid HomeAI vision payload: %s", msg.payload)
        except Exception:
            _LOGGER.exception("Unhandled HomeAI vision error")

    unsubscribe = await mqtt.async_subscribe(hass, topic, on_vision_message)
    _LOGGER.info("Subscribed to HomeAI vision topic %s", topic)
    return unsubscribe


async def _handle_intent(
    hass: HomeAssistant, runtime: dict[str, Any], payload: dict[str, Any]
) -> None:
    """Route one normalized HomeAI intent into HA actions."""
    intent = payload.get("intent")
    person = payload.get("person", "未知")

    _LOGGER.info("HomeAI _handle_intent received: %s from %s", intent, payload.get("source", "?"))
    runtime["last_intent"] = intent
    runtime["last_person"] = person

    if intent == "owner_arrived":
        runtime["home_members"].add(person)
        runtime["state"] = STATE_OWNER_HOME
        runtime["last_scene_applied"] = runtime["config"][CONF_HOMECOMING_SCENE]
        await _activate_scene(hass, runtime["config"][CONF_HOMECOMING_SCENE])
        await _send_notification(
            hass,
            runtime["config"][CONF_NOTIFY_SERVICE],
            "欢迎回家",
            f"{person} 于 {datetime.now().strftime('%H:%M')} 到家",
        )
    elif intent == "home_empty":
        runtime["home_members"].clear()
        runtime["state"] = STATE_HOME_EMPTY
        runtime["last_scene_applied"] = runtime["config"][CONF_LEAVING_SCENE]
        await _activate_scene(hass, runtime["config"][CONF_LEAVING_SCENE])
    elif intent == "watch_tv":
        runtime["last_scene_applied"] = runtime["config"][CONF_WATCH_TV_SCENE]
        await _activate_scene(hass, runtime["config"][CONF_WATCH_TV_SCENE])
    elif intent == "sleep_mode":
        runtime["last_scene_applied"] = runtime["config"][CONF_SLEEP_SCENE]
        await _activate_scene(hass, runtime["config"][CONF_SLEEP_SCENE])
    elif intent == "lights_on":
        runtime["last_scene_applied"] = "lights_on"
        await _call_area_service(
            hass, "light", "turn_on", runtime["config"][CONF_LIGHTS_AREA_ID]
        )
    elif intent == "lights_off":
        runtime["last_scene_applied"] = "lights_off"
        await _call_area_service(
            hass, "light", "turn_off", runtime["config"][CONF_LIGHTS_AREA_ID]
        )
    elif intent == "curtain_open":
        runtime["last_scene_applied"] = "curtain_open"
        await _call_area_service(
            hass, "cover", "open_cover", runtime["config"][CONF_COVERS_AREA_ID]
        )
    elif intent == "curtain_close":
        runtime["last_scene_applied"] = "curtain_close"
        await _call_area_service(
            hass, "cover", "close_cover", runtime["config"][CONF_COVERS_AREA_ID]
        )
    elif intent == "stranger_detected":
        await _send_notification(
            hass,
            runtime["config"][CONF_NOTIFY_SERVICE],
            "门口异常提醒",
            "识别到陌生人，请查看门口摄像头。",
        )
    else:
        _LOGGER.info("Received unmapped HomeAI intent: %s", intent)

    await _publish_presence_state(hass, runtime)
    await publish_agent_state(hass, runtime)


async def _handle_vision_event(
    hass: HomeAssistant,
    runtime: dict[str, Any],
    topic: str,
    payload: dict[str, Any],
) -> None:
    """Handle one USB-camera vision event from MQTT."""
    event = topic.rsplit("/", 1)[-1]
    camera_name = payload.get("camera", "usb_front_door")

    runtime["last_vision_event"] = event
    runtime["last_vision_camera"] = camera_name
    runtime["last_vision_timestamp"] = payload.get("timestamp", datetime.now().isoformat())

    if event == "heartbeat":
        return

    if event == "person_detected":
        await _handle_vision_person_detected(hass, runtime, payload)
        return
    elif event == "no_person":
        await _handle_vision_no_person(hass, runtime, payload)
        return
    elif event == "stranger_detected":
        await _publish_intent(
            hass,
            runtime,
            {
                "intent": "stranger_detected",
                "person": payload.get("person", "stranger"),
                "confidence": payload.get("confidence", 0.0),
                "source": "vision",
                "timestamp": payload.get("timestamp", datetime.now().isoformat()),
            },
        )
        return
    elif event == "error":
        _LOGGER.warning("Vision runtime reported error: %s", payload.get("error"))

    await _publish_presence_state(hass, runtime)


async def _handle_vision_person_detected(
    hass: HomeAssistant, runtime: dict[str, Any], payload: dict[str, Any]
) -> None:
    """Promote a vision person event into an arrival intent when it is safe."""
    require_known_person = runtime["config"][CONF_VISION_REQUIRE_KNOWN_PERSON]
    known_person = bool(payload.get("known_person"))
    person_name = str(payload.get("person", "")).strip()
    confidence = float(payload.get("confidence", 0.0))

    if require_known_person and not known_person and not person_name:
        _LOGGER.info("Vision person_detected observed, waiting for stronger identity signal")
        return

    person = person_name or "主人"
    if person.lower() in {"stranger", "unknown"}:
        _LOGGER.info("Vision event identified as stranger, not promoting to arrival")
        return

    await _publish_intent(
        hass,
        runtime,
        {
            "intent": "owner_arrived",
            "person": person,
            "confidence": confidence,
            "source": "vision",
            "timestamp": payload.get("timestamp", datetime.now().isoformat()),
        },
    )


async def _handle_vision_no_person(
    hass: HomeAssistant, runtime: dict[str, Any], payload: dict[str, Any]
) -> None:
    """Promote a no-person event into home_empty only after a safe timeout."""
    if not runtime["config"][CONF_VISION_NO_PERSON_TRIGGERS_LEAVE]:
        _LOGGER.debug(
            "Vision no_person ignored (camera does not trigger leave; "
            "use voice, button, or geofence). Enable %s in integration options to restore old behavior.",
            CONF_VISION_NO_PERSON_TRIGGERS_LEAVE,
        )
        await _publish_presence_state(hass, runtime)
        return

    timeout_sec = runtime["config"][CONF_VISION_HOME_EMPTY_TIMEOUT_SEC]
    idle_for_sec = int(payload.get("idle_for_sec", payload.get("duration_no_person_sec", 0)))
    clear_home = bool(payload.get("clear_home", False))

    if not clear_home and idle_for_sec < timeout_sec:
        _LOGGER.info(
            "Vision no_person observed for %ss, waiting for %ss timeout",
            idle_for_sec,
            timeout_sec,
        )
        return

    await _publish_intent(
        hass,
        runtime,
        {
            "intent": "home_empty",
            "person": payload.get("person", "主人"),
            "confidence": float(payload.get("confidence", 1.0)),
            "source": "vision",
            "timestamp": payload.get("timestamp", datetime.now().isoformat()),
        },
    )


async def _recognize_from_frigate(
    hass: HomeAssistant, runtime: dict[str, Any], event_id: str
) -> None:
    """Fetch a Frigate snapshot and run local face recognition."""
    import aiohttp

    frigate_url = runtime["config"][CONF_FRIGATE_URL]
    url = f"{frigate_url}/api/events/{event_id}/snapshot.jpg"

    try:
        async with aiohttp.ClientSession() as session:
            async with session.get(url, timeout=aiohttp.ClientTimeout(total=5)) as resp:
                if resp.status != 200:
                    _LOGGER.warning("Frigate snapshot request failed: %s", resp.status)
                    return
                image_data = await resp.read()

        result = await hass.async_add_executor_job(
            _identify_person,
            image_data,
            hass.config.config_dir,
            runtime["config"][CONF_FACE_THRESHOLD],
        )
        if not result:
            return

        await _publish_intent(
            hass,
            runtime,
            {
                "intent": "owner_arrived" if result["is_known"] else "stranger_detected",
                "person": result["name"],
                "confidence": result["confidence"],
                "source": "vision",
                "timestamp": datetime.now().isoformat(),
            },
        )
    except Exception:
        _LOGGER.exception("Frigate snapshot recognition failed")


def _identify_person(
    image_data: bytes, config_dir: str, face_threshold: float
) -> dict[str, Any] | None:
    """Run local face recognition without blocking the event loop."""
    try:
        import pickle

        import cv2
        import numpy as np
    except ImportError as err:
        _LOGGER.warning("Recognition dependency missing: %s", err)
        return None

    try:
        faces_db = Path(config_dir) / "homeai_faces.pkl"
        arr = np.frombuffer(image_data, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            return None

        try:
            import insightface

            app = insightface.app.FaceAnalysis(
                name="buffalo_sc",
                providers=["CPUExecutionProvider"],
            )
            app.prepare(ctx_id=-1, det_size=(320, 320))
            faces = app.get(img)
        except ImportError:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            cascade = cv2.CascadeClassifier(
                cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
            )
            detected = cascade.detectMultiScale(gray, 1.1, 4, minSize=(60, 60))
            if len(detected) > 0:
                return {"name": "stranger", "confidence": 0.0, "is_known": False}
            return None

        if not faces:
            return None

        known: dict[str, Any] = {}
        if faces_db.exists():
            with faces_db.open("rb") as db_file:
                known = pickle.load(db_file)

        face = max(
            faces, key=lambda item: (item.bbox[2] - item.bbox[0]) * (item.bbox[3] - item.bbox[1])
        )
        embedding = face.normed_embedding

        if not known:
            return {"name": "stranger", "confidence": 0.0, "is_known": False}

        similarities = {name: float(np.dot(embedding, saved)) for name, saved in known.items()}
        best_name = max(similarities, key=similarities.get)
        best_similarity = similarities[best_name]
        is_known = best_similarity >= face_threshold
        return {
            "name": best_name if is_known else "stranger",
            "confidence": round(best_similarity, 3),
            "is_known": is_known,
        }
    except Exception:
        _LOGGER.exception("Face recognition failed")
        return None


async def _capture_snapshot(hass: HomeAssistant, camera_entity: str) -> bytes | None:
    """Capture one image from a Home Assistant camera entity."""
    try:
        from homeassistant.components.camera import async_get_image

        image = await async_get_image(hass, camera_entity)
        return image.content
    except Exception:
        _LOGGER.exception("Camera snapshot failed for %s", camera_entity)
        return None


async def _publish_intent(
    hass: HomeAssistant, runtime: dict[str, Any], payload: dict[str, Any]
) -> None:
    """Publish a normalized intent event to MQTT."""
    topic_prefix = runtime["config"][CONF_INTENT_TOPIC_PREFIX]
    topic = f"{topic_prefix}/{payload['intent']}"
    await mqtt.async_publish(
        hass,
        topic,
        json.dumps(payload, ensure_ascii=False),
        qos=1,
    )


async def _publish_presence_state(
    hass: HomeAssistant, runtime: dict[str, Any]
) -> None:
    """Publish current presence state for dashboards and MQTT sensors."""
    payload = {
        "state": runtime["state"],
        "home_members": sorted(runtime["home_members"]),
        "last_intent": runtime["last_intent"],
        "last_person": runtime["last_person"],
        "last_vision_event": runtime["last_vision_event"],
        "last_vision_camera": runtime["last_vision_camera"],
        "last_vision_timestamp": runtime["last_vision_timestamp"],
        "last_update": datetime.now().isoformat(),
    }

    hass.states.async_set(
        "sensor.homeai_presence",
        runtime["state"],
        payload,
    )
    await mqtt.async_publish(
        hass,
        runtime["config"][CONF_PRESENCE_TOPIC],
        json.dumps(payload, ensure_ascii=False),
        qos=1,
    )


async def _activate_scene(hass: HomeAssistant, entity_id: str) -> None:
    """Turn on a scene when it is configured."""
    if not entity_id:
        return
    await hass.services.async_call(
        "scene",
        "turn_on",
        {"entity_id": entity_id},
        blocking=False,
    )


async def _call_area_service(
    hass: HomeAssistant, domain: str, service: str, area_id: str
) -> None:
    """Call a service against a configured area, falling back to all domain entities."""
    from .agent_runtime import _entities_for_area

    entity_ids = _entities_for_area(hass, area_id, {domain}) if area_id else []
    if not entity_ids:
        entity_ids = [
            state.entity_id
            for state in hass.states.async_all(domain)
            if state.state not in ("unavailable", "unknown")
        ]
    if not entity_ids:
        _LOGGER.warning("HomeAI %s.%s skipped: no %s entities found", domain, service, domain)
        return
    await hass.services.async_call(
        domain,
        service,
        {"entity_id": entity_ids},
        blocking=False,
    )


async def _send_notification(
    hass: HomeAssistant, service_name: str, title: str, message: str
) -> None:
    """Send an optional notification using a full HA service name."""
    if not service_name:
        return
    if "." not in service_name:
        _LOGGER.warning("Invalid notify service format: %s", service_name)
        return

    domain, service = service_name.split(".", 1)
    await hass.services.async_call(
        domain,
        service,
        {"title": title, "message": message},
        blocking=False,
    )
