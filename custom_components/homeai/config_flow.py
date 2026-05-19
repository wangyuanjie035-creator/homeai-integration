"""Config flow for HomeAI Vision."""

from __future__ import annotations

import voluptuous as vol
from homeassistant import config_entries
from homeassistant.core import callback

from .const import (
    AI_PROVIDER_OPTIONS,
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
)

STEP_USER_DATA_SCHEMA = vol.Schema(
    {
        vol.Required(CONF_FRIGATE_URL, default=DEFAULT_FRIGATE_URL): str,
        vol.Required(
            CONF_FRIGATE_EVENT_TOPIC, default=DEFAULT_FRIGATE_EVENT_TOPIC
        ): str,
        vol.Required(CONF_ENTRY_ZONE, default=DEFAULT_ENTRY_ZONE): str,
        vol.Required(
            CONF_INTENT_TOPIC_PREFIX, default=DEFAULT_INTENT_TOPIC_PREFIX
        ): str,
        vol.Required(CONF_PRESENCE_TOPIC, default=DEFAULT_PRESENCE_TOPIC): str,
        vol.Required(CONF_VISION_TOPIC_PREFIX, default=DEFAULT_VISION_TOPIC_PREFIX): str,
        vol.Required(
            CONF_VISION_HOME_EMPTY_TIMEOUT_SEC,
            default=DEFAULT_VISION_HOME_EMPTY_TIMEOUT_SEC,
        ): vol.Coerce(int),
        vol.Required(
            CONF_VISION_NO_PERSON_TRIGGERS_LEAVE,
            default=DEFAULT_VISION_NO_PERSON_TRIGGERS_LEAVE,
        ): bool,
        vol.Required(
            CONF_VISION_REQUIRE_KNOWN_PERSON,
            default=DEFAULT_VISION_REQUIRE_KNOWN_PERSON,
        ): bool,
        vol.Optional(CONF_NOTIFY_SERVICE, default=""): str,
        vol.Required(CONF_HOMECOMING_SCENE, default=DEFAULT_HOMECOMING_SCENE): str,
        vol.Required(CONF_LEAVING_SCENE, default=DEFAULT_LEAVING_SCENE): str,
        vol.Required(CONF_WATCH_TV_SCENE, default=DEFAULT_WATCH_TV_SCENE): str,
        vol.Required(CONF_SLEEP_SCENE, default=DEFAULT_SLEEP_SCENE): str,
        vol.Required(CONF_LIGHTS_AREA_ID, default=DEFAULT_LIGHTS_AREA_ID): str,
        vol.Required(CONF_COVERS_AREA_ID, default=DEFAULT_COVERS_AREA_ID): str,
        vol.Required(CONF_FACE_THRESHOLD, default=DEFAULT_FACE_THRESHOLD): vol.Coerce(
            float
        ),
        vol.Required(CONF_AI_PROVIDER, default=DEFAULT_AI_PROVIDER): vol.In(
            AI_PROVIDER_OPTIONS
        ),
        vol.Optional(CONF_AI_BASE_URL, default=DEFAULT_AI_BASE_URL): str,
        vol.Optional(CONF_AI_API_KEY, default=DEFAULT_AI_API_KEY): str,
        vol.Optional(CONF_AI_MODEL, default=DEFAULT_AI_MODEL): str,
        vol.Required(
            CONF_AI_TIMEOUT_SEC, default=DEFAULT_AI_TIMEOUT_SEC
        ): vol.Coerce(int),
        vol.Required(
            CONF_AI_FALLBACK_PROVIDER, default=DEFAULT_AI_FALLBACK_PROVIDER
        ): vol.In(AI_PROVIDER_OPTIONS),
    }
)


class HomeAIConfigFlow(config_entries.ConfigFlow, domain=DOMAIN):
    """Handle the HomeAI config flow."""

    VERSION = 3

    async def async_step_user(self, user_input=None):
        """Handle the initial step."""
        if user_input is not None:
            await self.async_set_unique_id(DOMAIN)
            self._abort_if_unique_id_configured()
            return self.async_create_entry(title="HomeAI Vision", data=user_input)

        return self.async_show_form(
            step_id="user",
            data_schema=STEP_USER_DATA_SCHEMA,
        )

    @staticmethod
    @callback
    def async_get_options_flow(
        config_entry: config_entries.ConfigEntry,
    ) -> config_entries.OptionsFlow:
        """Options for features that may change after initial setup."""
        return HomeAIOptionsFlow(config_entry)


class HomeAIOptionsFlow(config_entries.OptionsFlow):
    """Options flow for runtime-tunable HomeAI behavior."""

    def __init__(self, config_entry: config_entries.ConfigEntry) -> None:
        """Initialize options flow."""
        # `OptionsFlow` exposes `config_entry` as a read-only property in newer
        # Home Assistant versions; store our reference separately.
        self._config_entry = config_entry

    async def async_step_init(self, user_input: dict | None = None):
        """Manage runtime options without recreating the integration."""
        if user_input is not None:
            return self.async_create_entry(title="", data=user_input)

        merged = dict(self._config_entry.data)
        if self._config_entry.options:
            merged.update(self._config_entry.options)
        current_leave = bool(
            merged.get(
                CONF_VISION_NO_PERSON_TRIGGERS_LEAVE,
                DEFAULT_VISION_NO_PERSON_TRIGGERS_LEAVE,
            )
        )
        current_provider = str(merged.get(CONF_AI_PROVIDER, DEFAULT_AI_PROVIDER))
        current_base_url = str(merged.get(CONF_AI_BASE_URL, DEFAULT_AI_BASE_URL))
        current_api_key = str(merged.get(CONF_AI_API_KEY, DEFAULT_AI_API_KEY))
        current_model = str(merged.get(CONF_AI_MODEL, DEFAULT_AI_MODEL))
        current_timeout = int(merged.get(CONF_AI_TIMEOUT_SEC, DEFAULT_AI_TIMEOUT_SEC))
        current_fallback = str(
            merged.get(CONF_AI_FALLBACK_PROVIDER, DEFAULT_AI_FALLBACK_PROVIDER)
        )

        schema = vol.Schema(
            {
                vol.Required(
                    CONF_VISION_NO_PERSON_TRIGGERS_LEAVE,
                    default=current_leave,
                ): bool,
                vol.Required(CONF_AI_PROVIDER, default=current_provider): vol.In(
                    AI_PROVIDER_OPTIONS
                ),
                vol.Optional(CONF_AI_BASE_URL, default=current_base_url): str,
                vol.Optional(CONF_AI_API_KEY, default=current_api_key): str,
                vol.Optional(CONF_AI_MODEL, default=current_model): str,
                vol.Required(
                    CONF_AI_TIMEOUT_SEC,
                    default=current_timeout,
                ): vol.Coerce(int),
                vol.Required(
                    CONF_AI_FALLBACK_PROVIDER,
                    default=current_fallback,
                ): vol.In(AI_PROVIDER_OPTIONS),
            }
        )
        return self.async_show_form(step_id="init", data_schema=schema)
