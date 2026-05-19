# Next Steps For This Repository

This repository is intended to be published as the standalone `homeai` custom
integration repository.

## Before First Public Push

Replace these placeholders:

- `custom_components/homeai/manifest.json` -> `documentation`
- `custom_components/homeai/manifest.json` -> `issue_tracker`
- `custom_components/homeai/manifest.json` -> `codeowners`

Already prefilled:

- documentation -> `https://github.com/wangyuanjie035-creator/homeai-integration`
- issue tracker -> `https://github.com/wangyuanjie035-creator/homeai-integration/issues`
- code owner -> `@wangyuanjie035-creator`

## Distribution Decision

Decide whether this repository will be:

1. manual-install only
2. community-distributed with HACS-style metadata
3. a temporary community repo before future official submission

If you do not plan to use HACS/community distribution, you may remove
`hacs.json`.

## Recommended Verification

Before publishing this repository:

1. restart Home Assistant with this exact `custom_components/homeai` copy
2. confirm config flow loads correctly
3. test one MQTT-driven arrival flow
4. test one service call such as `homeai.set_home`
5. verify no unexpected startup warnings appear

## Suggested GitHub Repository Name

Examples:

- `homeai-integration`
- `ha-homeai`

Keep README links, issue tracker links, and manifest URLs aligned with the
final repository name.
