"""Constants for the HomeAI Vision integration."""

DOMAIN = "homeai"

CONF_FRIGATE_URL = "frigate_url"
CONF_FRIGATE_EVENT_TOPIC = "frigate_event_topic"
CONF_ENTRY_ZONE = "entry_zone"
CONF_INTENT_TOPIC_PREFIX = "intent_topic_prefix"
CONF_PRESENCE_TOPIC = "presence_topic"
CONF_VISION_TOPIC_PREFIX = "vision_topic_prefix"
CONF_VISION_HOME_EMPTY_TIMEOUT_SEC = "vision_home_empty_timeout_sec"
CONF_VISION_NO_PERSON_TRIGGERS_LEAVE = "vision_no_person_triggers_leave"
CONF_VISION_REQUIRE_KNOWN_PERSON = "vision_require_known_person"
CONF_NOTIFY_SERVICE = "notify_service"
CONF_HOMECOMING_SCENE = "homecoming_scene"
CONF_LEAVING_SCENE = "leaving_scene"
CONF_WATCH_TV_SCENE = "watch_tv_scene"
CONF_SLEEP_SCENE = "sleep_scene"
CONF_LIGHTS_AREA_ID = "lights_area_id"
CONF_COVERS_AREA_ID = "covers_area_id"
CONF_FACE_THRESHOLD = "face_threshold"
CONF_AGENT_REQUEST_TOPIC_PREFIX = "agent_request_topic_prefix"
CONF_AGENT_RESULT_TOPIC_PREFIX = "agent_result_topic_prefix"
CONF_AGENT_STATUS_TOPIC = "agent_status_topic"
CONF_AI_PROVIDER = "ai_provider"
CONF_AI_BASE_URL = "ai_base_url"
CONF_AI_API_KEY = "ai_api_key"
CONF_AI_MODEL = "ai_model"
CONF_AI_TIMEOUT_SEC = "ai_timeout_sec"
CONF_AI_FALLBACK_PROVIDER = "ai_fallback_provider"

DEFAULT_FRIGATE_URL = "http://localhost:5000"
DEFAULT_FRIGATE_EVENT_TOPIC = "frigate/doorbell/events"
DEFAULT_ENTRY_ZONE = "entry_zone"
DEFAULT_INTENT_TOPIC_PREFIX = "homeai/intent"
DEFAULT_PRESENCE_TOPIC = "homeai/sensor/home_presence"
DEFAULT_VISION_TOPIC_PREFIX = "homeai/vision"
DEFAULT_VISION_HOME_EMPTY_TIMEOUT_SEC = 300
DEFAULT_VISION_NO_PERSON_TRIGGERS_LEAVE = False
DEFAULT_VISION_REQUIRE_KNOWN_PERSON = True
DEFAULT_HOMECOMING_SCENE = "scene.scene_homecoming"
DEFAULT_LEAVING_SCENE = "scene.scene_leaving"
DEFAULT_WATCH_TV_SCENE = "scene.scene_watch_tv"
DEFAULT_SLEEP_SCENE = "scene.scene_sleep"
DEFAULT_LIGHTS_AREA_ID = "living_room"
DEFAULT_COVERS_AREA_ID = "living_room"
DEFAULT_FACE_THRESHOLD = 0.45
DEFAULT_AGENT_REQUEST_TOPIC_PREFIX = "homeai/agent/request"
DEFAULT_AGENT_RESULT_TOPIC_PREFIX = "homeai/agent/result"
DEFAULT_AGENT_STATUS_TOPIC = "homeai/sensor/agent_state"
# Assist / intent_script 的 wait_for_trigger 监听此固定主题（与 request 前缀无关）
DEFAULT_AGENT_SPEECH_TOPIC = "homeai/agent/speech"
DEFAULT_AI_PROVIDER = "disabled"
DEFAULT_AI_BASE_URL = "http://192.168.1.100:11434/v1"
DEFAULT_AI_API_KEY = ""
DEFAULT_AI_MODEL = "qwen2.5:7b-instruct"
DEFAULT_AI_TIMEOUT_SEC = 20
DEFAULT_AI_FALLBACK_PROVIDER = "disabled"

AI_PROVIDER_DISABLED = "disabled"
AI_PROVIDER_OPENAI_COMPATIBLE = "local_openai_compatible"
AI_PROVIDER_GEMINI = "gemini"
AI_PROVIDER_OPTIONS = [
    AI_PROVIDER_DISABLED,
    AI_PROVIDER_OPENAI_COMPATIBLE,
    AI_PROVIDER_GEMINI,
]

SERVICE_IDENTIFY = "identify"
SERVICE_SET_HOME = "set_home"
SERVICE_DRAFT_SCENE = "draft_scene"
SERVICE_APPLY_SCENE_DRAFT = "apply_scene_draft"
SERVICE_CANCEL_SCENE_DRAFT = "cancel_scene_draft"
SERVICE_SUGGEST_SCENE = "suggest_scene"
SERVICE_REFINE_SCENE_DRAFT = "refine_scene_draft"
SERVICE_LIST_SCENES = "list_scenes"
SERVICE_DELETE_SCENE = "delete_scene"
SERVICE_GET_AGENT_CONTEXT = "get_agent_context"

STATE_OWNER_HOME = "owner_home"
STATE_HOME_EMPTY = "home_empty"

SCENE_STORE_FILE = "homeai_agent_scenes.json"

SERVICE_CHAT = "chat"
CONVERSATION_SESSION_TTL = 600
