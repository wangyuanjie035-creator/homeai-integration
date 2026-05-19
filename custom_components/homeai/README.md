# HomeAI

`homeai` is a custom Home Assistant integration that turns HomeAI runtime events
into Home Assistant-native behavior.

It is designed to sit between Home Assistant and one or more external runtimes,
including `homeai_usb_camera_runtime` and conversational agent services.

## What It Does

- subscribes to MQTT topics for intent, presence, agent, and vision events
- maps those events into Home Assistant scenes and service calls
- exposes HomeAI services such as manual identification and scene drafting
- provides a config flow and options flow for runtime behavior
- publishes presence and agent state back into MQTT for dashboards and
  automations

## Typical Architecture

- `homeai_usb_camera_runtime` publishes vision events
- Home Assistant Assist or another agent source publishes intent requests
- `homeai` routes these signals into scenes, lights, covers, notifications, and
  dynamic scene workflows

## Main Features

- vision arrival and home-empty routing
- MQTT intent normalization
- local face recognition bridge for Home Assistant camera snapshots
- dynamic scene draft / apply / refine workflow
- conversation-agent hooks for a HomeAI assistant flow
- optional AI provider configuration for external planners

## Installation

1. Copy the `homeai` folder into `custom_components/homeai/`.
2. Restart Home Assistant.
3. Add the integration from **Settings -> Devices & Services**.
4. Configure MQTT topics, scenes, and optional AI settings.

## Services

The integration exposes services including:

- `homeai.identify`
- `homeai.set_home`
- `homeai.draft_scene`
- `homeai.apply_scene_draft`
- `homeai.cancel_scene_draft`
- `homeai.suggest_scene`
- `homeai.refine_scene_draft`
- `homeai.list_scenes`
- `homeai.delete_scene`
- `homeai.get_agent_context`

## Recommended Pairing

Use this integration together with:

- a local runtime app such as `homeai_usb_camera_runtime`
- MQTT configured in Home Assistant
- optional scene entities and notification services

## Release Notes

This folder now includes public-release support files such as `CHANGELOG.md`.
Before publishing on GitHub or through HACS-style community distribution,
replace placeholder repository metadata with your real public repository URLs.
